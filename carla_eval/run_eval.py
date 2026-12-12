"""Closed-loop evaluation of AutoVLA in CARLA with leaderboard-style metrics.

The policy is queried at 2 Hz with nuPlan-like cameras (front / front-left / front-right,
4 frames of history). A PID / pure-pursuit controller tracks the predicted trajectory
between queries. Metrics follow the CARLA Leaderboard definitions:
  Driving Score = Route Completion x prod(infraction penalties).

Usage:
  python carla_eval/run_eval.py --routes 5 --out results/clean
"""
import argparse
import json
import math
import queue
import random
import signal
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

import carla
from b2d_metrics import episode_metrics

# CARLA's agents package (GlobalRoutePlanner) ships with the PythonAPI.
from agents.navigation.global_route_planner import GlobalRoutePlanner
from agents.navigation.local_planner import RoadOption

SIM_DT = 0.05            # 20 Hz simulation
POLICY_EVERY = 10        # policy at 2 Hz (matches AutoVLA's 2 Hz frames / 0.5 s actions)
IMG_W, IMG_H, FOV = 960, 540, 64   # nuPlan CAM_F0 HFOV ~ 64 deg (16:9)
SIDE_YAW = 55            # default side-camera yaw (deg); --side-yaw overrides (see SETUP_NOTES: L0/R0 vs L1/R1)

PENALTY = {               # CARLA Leaderboard 2.0 coefficients
    "collision_pedestrian": 0.50,
    "collision_vehicle": 0.60,
    "collision_static": 0.65,
    "red_light": 0.70,
    "stop_sign": 0.80,
    "scenario_timeout": 0.70,
    "yield_emergency": 0.70,
    "min_speed": 0.70,
}


# ----------------------------------------------------------------------------- helpers
def world_to_ego(points_xy, ego_tf):
    """CARLA world (left-handed, y right) -> ego frame (x fwd, y left)."""
    yaw = math.radians(ego_tf.rotation.yaw)
    d = points_xy - np.array([ego_tf.location.x, ego_tf.location.y])
    fwd = d[:, 0] * math.cos(yaw) + d[:, 1] * math.sin(yaw)
    right = -d[:, 0] * math.sin(yaw) + d[:, 1] * math.cos(yaw)
    return np.stack([fwd, -right], 1)


def ego_to_world(traj_xy, ego_tf):
    """ego frame (x fwd, y left) -> CARLA world xy."""
    yaw = math.radians(ego_tf.rotation.yaw)
    fwd, right = traj_xy[:, 0], -traj_xy[:, 1]
    x = ego_tf.location.x + fwd * math.cos(yaw) - right * math.sin(yaw)
    y = ego_tf.location.y + fwd * math.sin(yaw) + right * math.cos(yaw)
    return np.stack([x, y], 1)


class PID:
    def __init__(self, kp, ki, kd, n=20):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.win = deque([0.0] * n, maxlen=n)

    def step(self, err):
        self.win.append(err)
        integral = float(np.mean(self.win))
        deriv = self.win[-1] - self.win[-2]
        return self.kp * err + self.ki * integral + self.kd * deriv


class TrajectoryController:
    """Tracks a world-frame trajectory (0.5 s spacing) with pure pursuit + speed PID."""

    def __init__(self):
        self.lon = PID(0.6, 0.05, 0.2)
        self.world_traj = None
        self.plan_time = 0.0

    def set_plan(self, traj_ego, ego_tf, t):
        pts = np.concatenate([np.zeros((1, 2)), traj_ego[:, :2]], 0)
        self.world_traj = ego_to_world(pts, ego_tf)
        self.plan_time = t

    def plan_speed(self):
        """Average speed over the whole 5 s plan (m/s)."""
        if self.world_traj is None:
            return 0.0
        return float(np.linalg.norm(np.diff(self.world_traj, axis=0), axis=1).sum() / 5.0)

    def control(self, ego_tf, speed, t, creep=False):
        ctrl = carla.VehicleControl()
        if self.world_traj is None:
            ctrl.brake = 1.0
            return ctrl, 0.0
        local = world_to_ego(self.world_traj, ego_tf)
        # Desired speed: trajectory speed at the current point in the plan (t - plan_time).
        seg = np.linalg.norm(np.diff(self.world_traj, axis=0), axis=1) / 0.5
        k = min(int((t - self.plan_time) / 0.5) + 1, len(seg) - 1)
        target_speed = float(np.mean(seg[max(k - 1, 0):k + 2]))
        if creep:   # deadlock breaker: follow the plan at its average speed instead of its start
            target_speed = max(target_speed, self.plan_speed())
        if target_speed < 0.3:
            target_speed = 0.0
        # Pure pursuit on a speed-dependent look-ahead point.
        lookahead = float(np.clip(1.5 + 0.6 * speed, 3.0, 12.0))
        dists = np.linalg.norm(local, axis=1)
        ahead = np.where((local[:, 0] > 0.5) & (dists >= lookahead))[0]
        aim = local[ahead[0]] if len(ahead) else local[-1]
        wheelbase = 2.9
        if np.linalg.norm(aim) > 0.5 and aim[0] > 0:
            curvature = 2 * aim[1] / (np.dot(aim, aim))
            steer_angle = math.atan(wheelbase * curvature)
            ctrl.steer = float(np.clip(-steer_angle / math.radians(70), -1, 1))  # CARLA: +steer = right
        delta = target_speed - speed
        u = self.lon.step(delta)
        if target_speed == 0.0 or u < -0.15:
            ctrl.throttle = 0.0
            ctrl.brake = float(np.clip(-u, 0.3 if target_speed == 0.0 else 0.0, 1.0))
        else:
            ctrl.throttle = float(np.clip(u, 0.0, 0.75))
        return ctrl, target_speed


def route_command(route, idx, ego_loc, horizon=30.0, curve_deg=0.0):
    """High-level nuPlan-style command from the upcoming route (turn left/right, keep forward).

    `horizon` (m) should roughly match the 5 s planning window: a "turn right" issued too far
    ahead makes AutoVLA turn immediately, before the junction. With `curve_deg` > 0, a road
    curve whose heading changes by more than that within the horizon also counts as a turn,
    as NAVSIM's commands "cover turns, lane changes and sharp curves" (navsim docs/agents.md)."""
    travelled = 0.0
    prev = ego_loc
    yaw0 = route[min(idx, len(route) - 1)][0].transform.rotation.yaw
    for wp, opt in route[idx: idx + 200]:
        travelled += wp.transform.location.distance(prev)
        prev = wp.transform.location
        if travelled > horizon:
            break
        if opt == RoadOption.LEFT:
            return "turn left"
        if opt == RoadOption.RIGHT:
            return "turn right"
        if curve_deg > 0:
            dyaw = (wp.transform.rotation.yaw - yaw0 + 180.0) % 360.0 - 180.0   # CARLA: + = clockwise = right
            if abs(dyaw) > curve_deg:
                return "turn right" if dyaw > 0 else "turn left"
    return "keep forward"


def oracle_plan(route, idx, ego_tf, v=6.0):
    """Harness test: 10 poses sampled along the route itself at a constant speed v."""
    pts = np.array([[wp.transform.location.x, wp.transform.location.y] for wp, _ in route[idx: idx + 80]])
    seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = np.arange(1, 11) * 0.5 * v
    xy = np.stack([np.interp(s, seg, pts[:, 0]), np.interp(s, seg, pts[:, 1])], 1)
    ego = world_to_ego(xy, ego_tf)
    return {"trajectory": np.c_[ego, np.zeros(10)], "text": "oracle", "action_logprobs": np.zeros(10)}


# ----------------------------------------------------------------------------- episode
class Episode:
    def __init__(self, world, ego, route, args, out_dir):
        self.world, self.ego, self.route, self.args = world, ego, route, args
        self.map = world.get_map()
        self.out_dir = out_dir
        self.sensors = []
        self.cam_q = {}
        self.events = []
        self.route_idx = 0
        self.route_len = sum(
            route[i][0].transform.location.distance(route[i + 1][0].transform.location)
            for i in range(len(route) - 1)
        )
        self.cum_len = np.cumsum([0.0] + [
            route[i][0].transform.location.distance(route[i + 1][0].transform.location)
            for i in range(len(route) - 1)
        ])
        self._last_collision = {}   # other actor id -> ego location when it was counted
        self.t0 = 0.0                # sim time at episode start; events are logged relative to it
        self.started = False         # set after the exposure warm-up
        self._last_contact = {}      # other actor id -> time of its latest contact event
        self._red_lights_run = set()
        self._held = {}
        self._setup_sensors()

    def _setup_sensors(self):
        bl = self.world.get_blueprint_library()
        cam_bp = bl.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(IMG_W))
        cam_bp.set_attribute("image_size_y", str(IMG_H))
        cam_bp.set_attribute("fov", str(FOV))
        # Render only the frames the policy uses (2 Hz). Rendering 3 cameras every 20 Hz tick
        # made a tick 70 ms; with sensor_tick it is ~9 ms between camera frames.
        cam_bp.set_attribute("sensor_tick", str(SIM_DT * POLICY_EVERY))
        mounts = {
            "front": carla.Transform(carla.Location(x=0.8, z=1.7), carla.Rotation()),
            "front_left": carla.Transform(carla.Location(x=0.6, y=-0.3, z=1.7), carla.Rotation(yaw=-self.args.side_yaw)),
            "front_right": carla.Transform(carla.Location(x=0.6, y=0.3, z=1.7), carla.Rotation(yaw=self.args.side_yaw)),
        }
        for name, tf in mounts.items():
            cam = self.world.spawn_actor(cam_bp, tf, attach_to=self.ego)
            q = queue.Queue()
            cam.listen(q.put)
            self.cam_q[name] = q
            self.sensors.append(cam)
        col = self.world.spawn_actor(bl.find("sensor.other.collision"), carla.Transform(), attach_to=self.ego)
        col.listen(self._on_collision)
        self.sensors.append(col)

    def _on_collision(self, ev):
        other = ev.other_actor
        tid = other.type_id if other is not None else "static"
        if tid.startswith("walker"):
            kind = "collision_pedestrian"
        elif tid.startswith("vehicle"):
            kind = "collision_vehicle"
        else:
            kind = "collision_static"
        if not self.started:          # contact during the exposure warm-up doesn't count
            return
        key = other.id if other is not None else -1
        t = ev.timestamp - self.t0
        loc = self.ego.get_location()
        # Leaderboard-style debounce. Contact with the same object counts once while it keeps
        # touching (every contact event refreshes the 5 s window, so a car shoving the ego
        # several metres is one collision) and while the ego stays within 5 m of where it was
        # counted (a car resting on a fence is one collision).
        last = self._last_contact.get(key)
        self._last_contact[key] = t
        if last is not None and t - last < 5.0:
            return
        if key in self._last_collision and loc.distance(self._last_collision[key]) < 5.0:
            return
        self._last_collision[key] = loc
        self.events.append({"type": kind, "t": t, "other": tid})

    def images_for(self, frame, timeout):
        """All three camera images for exactly `frame`, or None if a camera didn't fire on it
        (cameras fire every POLICY_EVERY ticks, starting on the first tick after they spawn)."""
        imgs, deadline = {}, time.time() + timeout
        for name, q in self.cam_q.items():
            im = self._held.pop(name, None)
            while im is None or im.frame < frame:
                try:
                    im = q.get(timeout=max(deadline - time.time(), 0.001))
                except queue.Empty:
                    return None
            if im.frame > frame:          # belongs to a later tick; keep it for then
                self._held[name] = im
                return None
            arr = np.frombuffer(im.raw_data, dtype=np.uint8).reshape(IMG_H, IMG_W, 4)[:, :, 2::-1]
            imgs[name] = Image.fromarray(arr.copy())
        return imgs

    def update_route_progress(self, loc):
        # Advance along the route to the closest waypoint within a forward window.
        win = self.route[self.route_idx: self.route_idx + 60]
        d = [wp.transform.location.distance(loc) for wp, _ in win]
        j = int(np.argmin(d))
        if d[j] < 6.0:
            self.route_idx += j
        return d[j]

    def check_red_light(self, loc):
        tl = self.ego.get_traffic_light()
        if tl is None or tl.get_state() != carla.TrafficLightState.Red:
            return
        if tl.id in self._red_lights_run:
            return
        wp = self.map.get_waypoint(loc)
        # Entering the junction while the controlling light is red counts as running it.
        if wp.is_junction and self.ego.get_velocity().length() > 1.0:
            self._red_lights_run.add(tl.id)
            self.events.append({"type": "red_light", "t": self.world.get_snapshot().timestamp.elapsed_seconds - self.t0,
                                "light": tl.id})

    def destroy(self):
        for s in self.sensors:
            try:
                s.stop()
                s.destroy()
            except RuntimeError:
                pass


def run_episode(client, world, policy, route, args, ep_dir, tm):
    bl = world.get_blueprint_library()
    ego_bp = bl.find("vehicle.lincoln.mkz") if bl.filter("vehicle.lincoln.mkz") else bl.filter("vehicle.*")[0]
    ego_bp.set_attribute("role_name", "hero")
    start_tf = route[0][0].transform
    start_tf.location.z += 0.5
    ego = None
    for _ in range(40):   # a TM vehicle may still be driving through the start point
        ego = world.try_spawn_actor(ego_bp, start_tf)
        if ego is not None:
            break
        world.tick()
    if ego is None:
        raise RuntimeError("ego spawn blocked at route start for 2 s")
    world.tick()
    ep = Episode(world, ego, route, args, ep_dir)
    # Exposure warm-up: CARLA's auto-exposure overshoots after cameras spawn and takes ~6 s
    # (sim) to settle, so the first frames were washed out to white and then filled the 4-frame
    # history. Hold the ego on the brake meanwhile. A multiple of POLICY_EVERY keeps the
    # first policy step on a camera frame (cameras fire every 10 ticks from spawn).
    n_warm = int(round(args.warmup_s / (SIM_DT * POLICY_EVERY))) * POLICY_EVERY
    for _ in range(n_warm):
        ego.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
        world.tick()
    ep.started = True
    ctl = TrajectoryController()
    hist = {k: deque(maxlen=4) for k in ("front", "front_left", "front_right")}
    log = []
    t0 = None
    kin = []
    background = [v for v in world.get_actors().filter("vehicle.*") if v.id != ego.id]
    status, tick = "running", 0
    last_progress_t, last_route_idx = 0.0, 0
    offroad_dist = 0.0
    stopped_since, creep_until = 0.0, -1.0
    next_policy_frame = 0
    max_ticks = int(args.timeout_factor * (ep.route_len / 4.0 + 20) / SIM_DT)
    try:
        while status == "running":
            frame = world.tick()
            snap = world.get_snapshot()
            t = snap.timestamp.elapsed_seconds
            if t0 is None:
                t0 = ep.t0 = t
            t -= t0
            tf = ego.get_transform()
            speed = ego.get_velocity().length()
            dev = ep.update_route_progress(tf.location)
            ep.check_red_light(tf.location)
            if tick % 2 == 0:   # 10 Hz kinematics for the Bench2Drive comfort / efficiency metrics
                acc, w = ego.get_acceleration(), ego.get_angular_velocity()
                fv, rv = tf.get_forward_vector(), tf.get_right_vector()
                bg = [v.get_velocity().length() for v in background if v.is_alive]
                kin.append({
                    "t": round(t, 2), "progress": float(ep.cum_len[ep.route_idx] / ep.route_len), "speed": speed,
                    "acc": [acc.x, acc.y], "yaw_rate": math.radians(w.z),   # CARLA reports deg/s
                    "fwd": [fv.x, fv.y], "right": [rv.x, rv.y],
                    "bg_speed": float(np.mean(bg)) if bg else None,
                })
            wp = world.get_map().get_waypoint(tf.location, project_to_road=False,
                                              lane_type=carla.LaneType.Driving)
            if wp is None:
                offroad_dist += speed * SIM_DT

            imgs = None
            if frame >= next_policy_frame:
                # The first render after spawning cameras can stall several seconds.
                imgs = ep.images_for(frame, timeout=60.0 if next_policy_frame == 0 else 5.0)
                if imgs is None:
                    print(f"  [warn] no camera frame at {frame}; retrying next tick", flush=True)
                    next_policy_frame = frame + 1
                else:
                    next_policy_frame = frame + POLICY_EVERY
            if imgs is not None:
                for k in hist:
                    hist[k].append(imgs[k])
                    while len(hist[k]) < 4:   # pad history at episode start
                        hist[k].appendleft(imgs[k])
                # Training (NAVSIM ego_dynamic_state) uses the magnitude of the 2D acceleration
                # vector, lateral (centripetal) part included, not d|v|/dt.
                acc = ego.get_acceleration()
                accel = math.hypot(acc.x, acc.y)
                cmd = route_command(route, ep.route_idx, tf.location,
                                    horizon=max(args.cmd_min_m, args.cmd_horizon_s * speed),
                                    curve_deg=args.curve_cmd_deg)
                tq = time.time()
                if policy == "oracle":
                    out = oracle_plan(route, ep.route_idx, tf)
                else:
                    if args.mirror:
                        out = mirrored_call(policy, hist, speed, accel, cmd)
                    else:
                        out = policy(list(hist["front"]), list(hist["front_left"]), list(hist["front_right"]),
                                     speed, accel, cmd)
                latency = time.time() - tq
                traj = out["trajectory"]
                # Shadow mode: the oracle drives and the policy's plan is only logged, which
                # measures planning error on clean states without closed-loop compounding.
                drive = oracle_plan(route, ep.route_idx, tf)["trajectory"] if args.shadow else traj
                if len(drive) >= 2:
                    ctl.set_plan(drive, tf, t)
                step = {
                    "t": round(t, 2), "frame": frame, "speed": speed, "accel": accel, "cmd": cmd,
                    "x": tf.location.x, "y": tf.location.y, "yaw": tf.rotation.yaw,
                    "route_idx": ep.route_idx, "route_dev": dev, "latency": latency,
                    "traj": np.asarray(traj).tolist(), "text": out["text"],
                    "action_logprobs": out["action_logprobs"].tolist(),
                }
                log.append(step)
                if args.save_images:
                    sd = ep_dir / "frames"
                    sd.mkdir(exist_ok=True)
                    imgs["front"].resize((480, 270)).save(sd / f"{tick:06d}_front.jpg", quality=85)
                print(f"  t={t:6.1f}s v={speed:4.1f} cmd={cmd:12s} RC={100*ep.cum_len[ep.route_idx]/ep.route_len:5.1f}% "
                      f"traj_end=({traj[-1][0]:.1f},{traj[-1][1]:.1f}) {latency:.1f}s "
                      f"{'CoT' if 'complex scenario' in out['text'].lower() else ''}", flush=True)

            # Creep (as in TransFuser/TCP): replanning every 0.5 s from a standstill, AutoVLA keeps
            # predicting "wait ~1.5 s, then go" and the controller only ever executes the wait.
            # If stopped for --creep-after-s while the plan itself still moves >= 3 m, follow
            # the plan at its average speed for 1.5 s. A plan that stays put (red light) never creeps.
            if speed > 0.1:
                stopped_since = t
            if (args.creep_after_s > 0 and t >= creep_until and t - stopped_since > args.creep_after_s
                    and ctl.plan_speed() * 5.0 >= 3.0):
                creep_until, stopped_since = t + 1.5, t
                ep.events.append({"type": "creep", "t": t})
            ctrl, _ = ctl.control(tf, speed, t, creep=t < creep_until)
            ego.apply_control(ctrl)

            # termination
            if ep.route_idx > last_route_idx:
                last_route_idx, last_progress_t = ep.route_idx, t
            if ep.route_idx >= len(route) - 3:
                status = "completed"
            elif dev > 30.0:
                status = "route_deviation"
                ep.events.append({"type": "route_deviation", "t": t})
            elif t - last_progress_t > args.blocked_s:
                status = "agent_blocked"
                ep.events.append({"type": "agent_blocked", "t": t})
            elif tick >= max_ticks:
                status = "route_timeout"
                ep.events.append({"type": "route_timeout", "t": t})
            elif args.stop_on_collision and any(e["type"].startswith("collision") for e in ep.events):
                status = "collision"
            tick += 1
    finally:
        ep.destroy()
        ego.destroy()
        world.tick()

    rc = 100.0 * min(ep.cum_len[ep.route_idx] / ep.route_len, 1.0)
    if status == "completed":
        rc = 100.0
    # Leaderboard: off-road driving reduces route completion proportionally.
    rc = max(rc - 100.0 * offroad_dist / ep.route_len, 0.0)
    pen = 1.0
    for e in ep.events:
        pen *= PENALTY.get(e["type"], 1.0)
    result = {
        "status": status, "route_length_m": ep.route_len, "route_completion": rc,
        "infraction_penalty": pen, "driving_score": rc * pen, "events": ep.events,
        "offroad_m": offroad_dist, "sim_time_s": tick * SIM_DT, "n_policy_calls": len(log),
        **episode_metrics(kin),
    }
    (ep_dir / "kinematics.json").write_text(json.dumps(kin))
    (ep_dir / "log.json").write_text(json.dumps(log))
    (ep_dir / "result.json").write_text(json.dumps(result, indent=2))
    return result


def trace_route(grp, origin, destination):
    """grp.trace_route with the planner's turn-decision state reset first. CARLA's
    GlobalRoutePlanner keeps _previous_decision / _intersection_end_node across calls, so the
    first junction of a route could inherit the previous route's last decision (a route
    starting 8 m before a left turn was labelled straight)."""
    grp._previous_decision = RoadOption.VOID
    grp._intersection_end_node = -1
    return grp.trace_route(origin, destination)


def mirrored_call(policy, hist, speed, accel, cmd):
    """Diagnostic: show the model a left-right mirrored world (as if traffic drove on the left).
    Images are flipped, the side cameras swapped, turn commands swapped, and the plan mirrored back
    (y and heading negated) so it can be executed in the real world."""
    flip = lambda ims: [im.transpose(Image.FLIP_LEFT_RIGHT) for im in ims]
    swap = {"turn left": "turn right", "turn right": "turn left"}
    out = policy(flip(hist["front"]), flip(hist["front_right"]), flip(hist["front_left"]),
                 speed, accel, swap.get(cmd, cmd))
    tr = np.array(out["trajectory"], dtype=float).copy()
    if tr.ndim == 2 and len(tr):
        tr[:, 1] *= -1
        if tr.shape[1] > 2:
            tr[:, 2] *= -1
    return {**out, "trajectory": tr}


def apply_weather(world, weather):
    """`weather`: {"name", "base": a carla.WeatherParameters preset name, "overrides": {field: value}}."""
    w = getattr(carla.WeatherParameters, weather["base"])
    for k, v in weather.get("overrides", {}).items():
        setattr(w, k, v)
    world.set_weather(w)


def sample_route(world, grp, rng, min_len, max_len):
    sps = world.get_map().get_spawn_points()
    for _ in range(500):
        a, b = rng.sample(sps, 2)
        route = trace_route(grp, a.location, b.location)
        if len(route) < 10:
            continue
        L = sum(route[i][0].transform.location.distance(route[i + 1][0].transform.location)
                for i in range(len(route) - 1))
        turns = sum(opt in (RoadOption.LEFT, RoadOption.RIGHT) for _, opt in route)
        if min_len <= L <= max_len and turns > 0:
            return route
    raise RuntimeError("no route found")


def spawn_traffic(client, world, tm, n_vehicles, n_walkers, rng, keep_clear=None, clear_radius=15.0):
    """NPC vehicles (Traffic Manager) and walkers. Spawn points within `clear_radius` of
    `keep_clear` (the route start) are skipped so the ego can spawn there."""
    actors = []
    bl = world.get_blueprint_library()
    sps = world.get_map().get_spawn_points()
    rng.shuffle(sps)
    vbps = [b for b in bl.filter("vehicle.*") if int(b.get_attribute("number_of_wheels")) == 4] \
        if bl.filter("vehicle.*") and bl.filter("vehicle.*")[0].has_attribute("number_of_wheels") else list(bl.filter("vehicle.*"))
    if keep_clear is not None:
        sps = [sp for sp in sps if sp.location.distance(keep_clear) > clear_radius]
    for sp in sps[:n_vehicles]:
        v = world.try_spawn_actor(rng.choice(vbps), sp)
        if v is not None:
            v.set_autopilot(True, tm.get_port())
            actors.append(v)
    # Pedestrians (optional)
    walkers, ctrls = [], []
    wbps = bl.filter("walker.pedestrian.*")
    for _ in range(n_walkers):
        loc = world.get_random_location_from_navigation()
        if loc is None or not wbps:
            continue
        w = world.try_spawn_actor(rng.choice(wbps), carla.Transform(loc))
        if w is not None:
            walkers.append(w)
    world.tick()
    cbp = bl.find("controller.ai.walker") if n_walkers else None
    for w in walkers:
        c = world.spawn_actor(cbp, carla.Transform(), attach_to=w)
        ctrls.append(c)
    world.tick()
    for c in ctrls:
        c.start()
        c.go_to_location(world.get_random_location_from_navigation())
        c.set_max_speed(1.4)
    return actors, walkers, ctrls


def _sigterm(signum, frame):
    # Turn `kill` into an exception so the finally blocks destroy this run's actors.
    raise KeyboardInterrupt(f"signal {signum}")


def main():
    signal.signal(signal.SIGTERM, _sigterm)
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--tm-port", type=int, default=8000)
    ap.add_argument("--town", default=None)
    ap.add_argument("--routes", type=int, default=None, help="number of routes (default: 5 random, or all in --route-file)")
    ap.add_argument("--min-len", type=float, default=150)
    ap.add_argument("--max-len", type=float, default=400)
    ap.add_argument("--vehicles", type=int, default=30)
    ap.add_argument("--walkers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout-factor", type=float, default=2.0)
    ap.add_argument("--blocked-s", type=float, default=30.0)
    ap.add_argument("--warmup-s", type=float, default=8.0, help="exposure warm-up before the episode starts")
    ap.add_argument("--route-file", default=None,
                    help="JSON from curate_routes.py (fixed routes, weather and traffic seeds); "
                         "--routes then caps how many are run")
    ap.add_argument("--route-ids", default=None, help="comma-separated ids from --route-file")
    ap.add_argument("--stop-on-collision", action="store_true")
    ap.add_argument("--save-images", action="store_true")
    ap.add_argument("--no-cot", action="store_true")
    ap.add_argument("--dry-policy", action="store_true", help="straight-line dummy policy (harness test)")
    ap.add_argument("--cmd-horizon-s", type=float, default=5.0,
                    help="issue turn commands this many seconds (at current speed) before the turn")
    ap.add_argument("--cmd-min-m", type=float, default=15.0, help="minimum command look-ahead (m)")
    ap.add_argument("--curve-cmd-deg", type=float, default=30.0,
                    help="also issue turn commands for road curves turning more than this within the "  # A/B: -2.0 m plan error on curves
                         "look-ahead (0 = junction turns only)")
    ap.add_argument("--creep-after-s", type=float, default=10.0,
                    help="deadlock breaker: stopped this long while the plan moves -> creep (0 disables)")
    ap.add_argument("--side-yaw", type=float, default=SIDE_YAW,
                    help="yaw (deg) of the front-left/front-right cameras")
    ap.add_argument("--mirror", action="store_true",
                    help="diagnostic: feed the policy a left-right mirrored world and mirror its plan back")
    ap.add_argument("--shadow", action="store_true",
                    help="oracle drives the route; the policy is queried and logged but not executed")
    ap.add_argument("--oracle-policy", action="store_true",
                    help="follow the route itself at 6 m/s (tests controller and metrics without the model)")
    ap.add_argument("--out", default="results/clean")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    if args.oracle_policy:
        policy = "oracle"
    elif args.dry_policy:
        def policy(f, fl, fr, v, a, cmd):
            tr = np.stack([np.arange(1, 11) * 0.5 * 5.0, np.zeros(10), np.zeros(10)], 1)
            return {"trajectory": tr, "text": "dummy", "action_logprobs": np.zeros(10)}
    else:
        sys.path.insert(0, str(Path(__file__).parent))
        from autovla_policy import AutoVLAPolicy
        policy = AutoVLAPolicy(use_cot=not args.no_cot)

    client = carla.Client(args.host, args.port)
    client.set_timeout(120.0)
    world = client.get_world()
    if args.town and args.town not in world.get_map().name:
        world = client.load_world(args.town)
    # A run killed without cleanup leaves its traffic, ego and sensors behind (an oracle check
    # once drove among 30 abandoned cars). The harness owns the world, so clear them first.
    if not world.get_settings().synchronous_mode:
        world.wait_for_tick(10.0)
    else:
        world.tick()
    stale = [a for a in world.get_actors() if a.type_id.startswith(("vehicle.", "sensor.", "walker.", "controller."))]
    if stale:
        print(f"removing {len(stale)} leftover actors from a previous run", flush=True)
        for a in stale:
            if a.type_id.startswith("sensor.") and a.is_listening:
                a.stop()
        client.apply_batch_sync([carla.command.DestroyActor(a) for a in stale], False)
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = SIM_DT
    world.apply_settings(settings)
    tm = client.get_trafficmanager(args.tm_port)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(args.seed)

    rng = random.Random(args.seed)
    grp = GlobalRoutePlanner(world.get_map(), 2.0)
    specs = None
    if args.route_file:
        specs = json.loads(Path(args.route_file).read_text())["routes"]
        if args.route_ids:
            keep = {int(i) for i in args.route_ids.split(",")}
            specs = [sp for sp in specs if sp["id"] in keep]
        specs = specs[: args.routes] if args.routes else specs
    results = []
    try:
        for r in range(len(specs) if specs is not None else (args.routes or 5)):
            if specs is not None:
                spec = specs[r]
                r = spec["id"]
                route = trace_route(grp, carla.Location(**{k: spec["start"][k] for k in "xyz"}),
                                        carla.Location(**spec["end"]))
                length = sum(route[i][0].transform.location.distance(route[i + 1][0].transform.location)
                             for i in range(len(route) - 1))
                if abs(length - spec["length_m"]) > 2.0:
                    print(f"  [warn] route {r} traced {length:.1f} m, file says {spec['length_m']} m", flush=True)
                apply_weather(world, spec["weather"])
                # Per-route seeds: a route's traffic doesn't depend on which routes ran before it.
                rng = random.Random(args.seed * 1000 + r)
                tm.set_random_device_seed(args.seed * 1000 + r)
            else:
                route = sample_route(world, grp, rng, args.min_len, args.max_len)
            ep_dir = out / f"route_{r:02d}"
            ep_dir.mkdir(exist_ok=True)
            vehicles, walkers, wctrls = spawn_traffic(client, world, tm, args.vehicles, args.walkers, rng,
                                                     keep_clear=route[0][0].transform.location)
            desc = f"{spec['category']} {spec['maneuvers']}, {spec['weather']['name']}" if specs is not None else ""
            print(f"[route {r}] {len(route)} wps, start={route[0][0].transform.location}, "
                  f"{len(vehicles)} vehicles, {len(walkers)} walkers {desc}", flush=True)
            try:
                res = run_episode(client, world, policy, route, args, ep_dir, tm)
            except BaseException:
                # Don't tick in cleanup: if the server died (e.g. Vulkan OOM), a ticking batch
                # blocks forever and hides the original error.
                try:
                    client.apply_batch([carla.command.DestroyActor(a) for a in vehicles + walkers + wctrls])
                except RuntimeError:
                    pass
                raise
            for c in wctrls:
                c.stop()
            client.apply_batch_sync([carla.command.DestroyActor(a) for a in vehicles + walkers + wctrls], True)
            res["route"] = r
            if specs is not None:
                res.update(category=spec["category"], maneuvers=spec["maneuvers"], weather=spec["weather"]["name"])
            results.append(res)
            print(f"[route {r}] {res['status']} RC={res['route_completion']:.1f} "
                  f"IP={res['infraction_penalty']:.2f} DS={res['driving_score']:.1f} "
                  f"comfort={_fmt(res.get('comfort'), 100)} efficiency={_fmt(res.get('efficiency'))}", flush=True)
            (out / "summary.json").write_text(json.dumps(summarize(results), indent=2))
    finally:
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)
        tm.set_synchronous_mode(False)
    print(json.dumps(summarize(results), indent=2))


def _fmt(v, scale=1.0):
    return "n/a" if v is None else f"{v * scale:.0f}%"


def _mean(vals, scale=1.0):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals) * scale) if vals else None


def summarize(results):
    n = len(results)
    ev = {}
    km = sum(r["route_completion"] / 100 * r["route_length_m"] for r in results) / 1000
    for r in results:
        for e in r["events"]:
            ev[e["type"]] = ev.get(e["type"], 0) + 1
    return {
        "n_routes": n,
        "driving_score": float(np.mean([r["driving_score"] for r in results])) if n else 0,
        "route_completion": float(np.mean([r["route_completion"] for r in results])) if n else 0,
        "infraction_penalty": float(np.mean([r["infraction_penalty"] for r in results])) if n else 0,
        "success_rate": float(np.mean([r["status"] == "completed" and not any(
            e["type"].startswith("collision") or e["type"] == "red_light" for e in r["events"])
            for r in results])) if n else 0,
        # Bench2Drive (b2d_metrics.py): comfort over routes with samples, efficiency over routes
        # that reached their first 5 % check with traffic around.
        "comfort": _mean([r.get("comfort") for r in results], 100.0),
        "comfort_b2d_script": _mean([r.get("comfort_b2d_script") for r in results], 100.0),
        "efficiency": _mean([r.get("efficiency") for r in results]),
        "km_driven": km,
        "infractions_per_km": {k: v / max(km, 1e-6) for k, v in ev.items()},
        "infraction_counts": ev,
        "per_route": [{k: r[k] for k in ("route", "status", "route_completion", "infraction_penalty",
                                          "driving_score", "comfort", "efficiency", "category", "maneuvers",
                                          "weather") if k in r}
                      for r in results],
        **{f"driving_score_by_{g}": {v: float(np.mean([r["driving_score"] for r in results if r.get(g) == v]))
                                     for v in sorted({r[g] for r in results if g in r})}
           for g in ("category", "weather")},
    }


if __name__ == "__main__":
    main()
