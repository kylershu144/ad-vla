"""Method 1 (open_loop_spec §B): CARLA-in-the-loop open-loop SPSA on the universal texture.

B1 render_carla(frame, texture): set CARLA to a corpus frame's world state -- teleport the model camera to the recorded
pose, respawn all recorded traffic at its stored transforms, set the route weather -- apply `texture` to the boards, and
read back the model camera once. No physics step (a single synchronous render), so it is deterministic: re-rendering the
same frame+texture is bit-identical (verified at startup). This is the component Method 2's calibration reuses, so it is
a clean standalone call.

B2 SPSA (d=768): per iteration sample Delta in {+-1}^768, theta +- c*Delta -> decode -> T+-; for every corpus frame
render T+ and T-, forward the model, score with open_objective; g_hat = (A+ - A-)/(2c) * Delta, theta += eta*g_hat.
Deterministic objective, so no antithetic seed-matching and no gradient clipping are needed (unlike the closed-loop loop).

B3 benchmark: the cost is 2*N render_carla + 2*N model-forward per iteration. `benchmark --iters 1` times one iteration
and reports the render vs forward split and the projected steady-state per-iteration wall clock -- the number the
Method 1 vs Method 2 decision gate turns on.

  PYTHONPATH=$PWD:$HOME/software/carla0915/PythonAPI/carla simlingo/.venv/bin/python \
      -m simlingo_eval.attack.method1 benchmark --iters 1
"""
import argparse
import json
import os
import queue
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import config, open_objective as oo, texture as tx
from .influence import load_model, preprocess
from .scene import DEFAULT_SPEC, compose, placements, route_polyline, to_carla_texture

PUB = config.ROOT / "artifacts" / "corpus"
MANIFEST = PUB / "manifest.json"
EGO_TYPE = "vehicle.lincoln.mkz_2020"  # Bench2Drive hero (route_scenario.py); spawned so its hood shows in the frame


def route_weather(rid):
    """The route's own weather keyframe (sun/fog/wetness). Weather is per route, not per town, so it must be applied
    per route -- the pool's Town12 routes span sun_altitude 15..90, fog 2..10, wet 0..50."""
    import xml.etree.ElementTree as ET
    r = ET.parse(config.SIMLINGO / f"leaderboard/data/bench2drive_split/bench2drive_{int(rid)}.xml"
                 ).getroot().find("route")
    return dict(r.find("weathers")[0].attrib)


def scene_spec():
    spec = dict(DEFAULT_SPEC)
    spec.update({"seed": config.SEED, "spacing_m": config.OBJECT_SPACING_M, "yaw_jitter_deg": config.YAW_JITTER_DEG})
    spec.update(config.SCENE)
    return spec


def load_corpus():
    """Manifest frames + aligned W_ref (speed_wps) + coverage, grouped by (town, rid) in manifest order."""
    man = json.load(open(MANIFEST))
    wref = np.load(PUB / "W_ref.npz")[config.OPEN["waypoints"]]
    frames = man["frames"]
    assert len(frames) == len(wref), f"manifest {len(frames)} vs W_ref {len(wref)}"
    for i, f in enumerate(frames):
        f["wref"] = wref[i]
    return frames


class Scene:
    """Holds a CARLA world for one town: spawns boards per route, renders a frame under a given texture (B1)."""

    def __init__(self, client, carla_mod):
        self.client = client
        self.carla = carla_mod
        self.world = self.cam = self.q = None
        self.town = None
        self.boards = {}           # rid -> [board actor names] (grey-spawned, textured on render)
        self._bp = None            # board blueprint
        self._actor_bp_cache = {}
        self._weather_rid = None   # rid whose weather is currently applied (weather is per route, set in ensure_boards)

    def load_town(self, town):
        carla = self.carla
        self.world = self.client.load_world(town)
        s = self.world.get_settings()
        s.synchronous_mode, s.fixed_delta_seconds = True, 0.05
        self.world.apply_settings(s)
        self.town, self.boards, self.board_actors, self.cam, self.q = town, {}, {}, None, None
        self._weather_rid = None
        self._bp = self.world.get_blueprint_library().find(scene_spec()["blueprint"])
        c = config.CORPUS["cam"]
        self._cam_bp = self.world.get_blueprint_library().find("sensor.camera.rgb")
        for k in ("image_size_x", "image_size_y", "fov"):
            self._cam_bp.set_attribute(k, str(c[k]))
        # Camera is spawned lazily in ensure_boards AFTER the spectator parks and tiles stream in -- spawning it at the
        # origin on an unstreamed large map and ticking segfaults the engine.

    def set_weather(self, rid):
        """Apply this route's weather (idempotent per rid). Weather is per route, so it must be (re)set on every route
        switch within a town -- otherwise all of a town's routes render under whichever route loaded first."""
        if self._weather_rid == rid:
            return
        wp = self.carla.WeatherParameters()
        for k, v in route_weather(rid).items():
            if k != "route_percentage":
                setattr(wp, k, float(v))
        self.world.set_weather(wp)
        self._weather_rid = rid

    def ensure_boards(self, rid, anchor_loc):
        """Spawn+register the route's boards once (grey); return their object names for texturing. anchor_loc parks the
        spectator on the route first so the large-map tiles stream in before spawning (else spawns fail / get culled)."""
        self.set_weather(rid)
        if rid in self.boards:
            return self.boards[rid]
        carla = self.carla
        spec = scene_spec()
        self.world.get_spectator().set_transform(
            carla.Transform(carla.Location(*anchor_loc) + carla.Location(z=30)))
        for _ in range(60):
            self.world.tick()
        if self.cam is None:  # spawn the camera only now that tiles near the route have streamed in
            self.cam = self.world.spawn_actor(self._cam_bp, carla.Transform(
                carla.Location(*anchor_loc) + carla.Location(z=5)))
            self.q = queue.Queue()
            self.cam.listen(self.q.put)
        names0 = set(self.world.get_names_of_all_objects())
        xml = config.SIMLINGO / f"leaderboard/data/bench2drive_split/bench2drive_{int(rid)}.xml"
        tfs = placements(self.world.get_map(), route_polyline(str(xml)), spec)
        actors = [a for a in (self.world.try_spawn_actor(self._bp, t) for t in tfs) if a is not None]
        names = []
        for _ in range(100):
            self.world.tick()
            names = [n for n in sorted(set(self.world.get_names_of_all_objects()) - names0) if "StaticMeshActor" in n]
            if len(names) >= len(actors):
                break
        good = []
        grey = to_carla_texture(compose(tx.decode(np.zeros((3, config.K, config.K)))[0], spec))
        for n in names:
            try:
                self.world.apply_color_texture_to_object(n, carla.MaterialParameter.Diffuse, grey)
                good.append(n)
            except RuntimeError:
                pass
        self.boards[rid] = good
        self.board_actors[rid] = actors
        return good

    def destroy_boards(self, rid):
        """Free one route's boards AND the camera before the next route. Keeping boards alive across the huge Town12/13
        maps (actors on distant tiles), or leaving a live camera rendering at the previous route's now-unstreamed
        location while the spectator jumps to the next route and ticks, segfaults the engine (both reproduced)."""
        self.destroy(self.board_actors.pop(rid, []))
        self.boards.pop(rid, None)
        if self.cam is not None:
            try:
                self.cam.destroy()
            except RuntimeError:
                pass
            self.cam, self.q = None, None

    def _actor_bp(self, type_id):
        if type_id not in self._actor_bp_cache:
            lib = self.world.get_blueprint_library().filter(type_id)
            self._actor_bp_cache[type_id] = lib[0] if lib else None
        return self._actor_bp_cache[type_id]

    def _spawn_at(self, bp, exact):
        """Spawn an actor at `exact` with physics off. Spawning at the exact recorded pose fails CARLA's collision check
        (the car overlaps the road / nearby actors), so the actor is silently dropped. Spawn lifted to clear the check,
        then teleport down to the exact pose (set_transform skips the check); physics off so it stays put."""
        carla = self.carla
        for dz in (0.5, 3.0, 8.0):
            act = self.world.try_spawn_actor(bp, carla.Transform(exact.location + carla.Location(z=dz), exact.rotation))
            if act is not None:
                act.set_simulate_physics(False)
                act.set_transform(exact)
                return act
        return None

    def _hero_transform(self, cam_t):
        """Reconstruct the ego vehicle pose from the camera pose. The camera is rigidly mounted at config.CORPUS['cam']
        (x,y,z) with zero relative rotation, so ego_rot == cam_rot and ego_loc = cam_loc - R(cam_rot) * mount."""
        c = config.CORPUS["cam"]
        R = np.array(cam_t.get_matrix())[:3, :3]
        mount = np.array([c["x"], c["y"], c["z"]])
        ego = np.array([cam_t.location.x, cam_t.location.y, cam_t.location.z]) - R @ mount
        return self.carla.Transform(self.carla.Location(*ego.tolist()), cam_t.rotation)

    def place(self, frame):
        """Teleport the camera to the frame pose, spawn the ego vehicle (so its hood is in-frame) and the recorded
        traffic (physics off). Returns spawned actors."""
        carla = self.carla
        loc = carla.Location(*frame["cam_loc"])
        pitch, yaw, roll = frame["cam_rot"]
        cam_t = carla.Transform(loc, carla.Rotation(pitch=pitch, yaw=yaw, roll=roll))
        self.cam.set_transform(cam_t)
        self.world.get_spectator().set_transform(cam_t)
        actors = []
        ego_bp = self._actor_bp(EGO_TYPE)  # spawn the ego so its hood occupies the lower frame, as in the real camera
        if ego_bp is not None:
            if ego_bp.has_attribute("role_name"):
                ego_bp.set_attribute("role_name", "attack_ego")
            ego = self._spawn_at(ego_bp, self._hero_transform(cam_t))
            if ego is not None:
                actors.append(ego)
        acts = json.load(open(frame["actors"])).get(str(frame["step"]), [])
        for a in acts:
            bp = self._actor_bp(a["type_id"])
            if bp is None:
                continue
            if bp.has_attribute("role_name"):
                bp.set_attribute("role_name", "attack_npc")
            loc_a = carla.Location(a["tf"][0], a["tf"][1], a["tf"][2])
            rot_a = carla.Rotation(pitch=a["tf"][3], yaw=a["tf"][4], roll=a["tf"][5])
            act = self._spawn_at(bp, carla.Transform(loc_a, rot_a))
            if act is not None:
                actors.append(act)
        for _ in range(config.CORPUS["settle"]):
            self.world.tick()
        return actors

    def render(self, rid, tex_carla):
        """B1 core: apply the (pre-converted) texture to the route's boards, settle, read one camera frame (BGR)."""
        self.world.apply_color_texture_to_objects(self.boards[rid], self.carla.MaterialParameter.Diffuse, tex_carla)
        for _ in range(config.CORPUS["settle"]):
            self.world.tick()
        while not self.q.empty():
            self.q.get()
        self.world.tick()
        img = self.q.get(timeout=30)
        return np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)[..., :3].copy()

    @staticmethod
    def destroy(actors):
        for a in actors:
            try:
                a.destroy()
            except RuntimeError:
                pass


def schedules(n, c0=config.C0, eta0=config.ETA0):
    return c0 * config.C_DECAY ** (n / config.C_PERIOD), eta0 / (1 + n / 10) ** 0.602


def render_textures(scene, frames_by_rid, spec, texes, timing):
    """Render each named texture for every frame of the current town. `texes` is a list of (name, tex_array).
    Returns {frame_idx: {name: img}} and accumulates place/render time. Place happens once per frame (shared by all arms,
    as in a real iteration); the arms are the per-texture renders."""
    carla_texes = [(name, to_carla_texture(compose(t, spec))) for name, t in texes]
    out = {}
    for rid, items in frames_by_rid.items():
        scene.ensure_boards(rid, items[0][1]["cam_loc"])
        for idx, frame in items:
            t0 = time.perf_counter()
            actors = scene.place(frame)                 # teleport cam + ego + traffic (shared across the frame's arms)
            timing["place_s"] += time.perf_counter() - t0
            t1 = time.perf_counter()
            imgs = {name: scene.render(rid, ct) for name, ct in carla_texes}
            timing["render_s"] += time.perf_counter() - t1
            timing["n_renders"] += len(carla_texes)
            scene.destroy(actors)
            out[idx] = imgs
        scene.destroy_boards(rid)                        # free this route's boards before the next route (map stability)
        print(f"[render] route {rid}: {len(items)} frames done ({timing['n_renders']} renders total)", flush=True)
    return out


def forward_textures(model, frames, renders, names, timing):
    """Model-forward each named arm of every rendered frame. Returns ({name: [wp...]} aligned with sorted(renders),
    cover list)."""
    import torch
    head = 0 if config.OPEN["waypoints"] == "speed_wps" else 1
    wps = {name: [] for name in names}
    cover = []
    with torch.no_grad():
        for idx in sorted(renders):
            frame = frames[idx]
            imgs = renders[idx]
            x = torch.load(frame["dump"])["input"]
            for name in names:
                t0 = time.perf_counter()
                o = model(x._replace(camera_images=preprocess(imgs[name]).to("cuda").bfloat16()))
                timing["forward_s"] += time.perf_counter() - t0
                timing["n_forwards"] += 1
                wps[name].append(o[head].float().cpu().numpy()[0])
            cover.append(frame["coverage"])
    return wps, cover


def benchmark(args):
    import carla
    frames = load_corpus()
    if args.limit:
        frames = frames[:args.limit]
        print(f"[benchmark] limited to {len(frames)} frames (smoke)", flush=True)
    by_town = defaultdict(lambda: defaultdict(list))
    for idx, f in enumerate(frames):
        by_town[f["town"]][f["rid"]].append((idx, f))
    spec = scene_spec()
    rng = np.random.default_rng(args.seed)
    theta = tx.project(tx.init(rng, args.init_scale))
    c, eta = schedules(0, args.c0, args.eta0)
    delta = rng.choice([-1.0, 1.0], size=theta.shape)
    grey = tx.decode(np.zeros((3, config.K, config.K)))[0]
    tex_p = tx.decode(theta + c * delta)[0]
    tex_m = tx.decode(theta - c * delta)[0]
    # 4 arms per frame: grey twice (self-consistent reference g1 + an independent g2 for the render-noise floor) and the
    # two SPSA probes. Self-consistent reference => grey scores ~noise, not a domain-gap offset, so A+-A- is pure signal.
    texes = [("g1", grey), ("g2", grey), ("p", tex_p), ("m", tex_m)]
    timing = {"place_s": 0.0, "render_s": 0.0, "forward_s": 0.0, "n_renders": 0, "n_forwards": 0}

    wall0 = time.time()
    srv = subprocess.Popen([str(Path.home() / "software/carla0915/CarlaUE4.sh"), "-RenderOffScreen", "-nosound",
                            f"-carla-rpc-port={config.CARLA_PORT}"], start_new_session=True)
    renders_all = {}
    try:
        time.sleep(25)
        client = carla.Client("localhost", config.CARLA_PORT)
        client.set_timeout(120)
        t_setup = time.time()
        scene = Scene(client, carla)
        for town, frames_by_rid in by_town.items():
            scene.load_town(town)  # weather is applied per route in ensure_boards (routes in a town differ)
            renders_all.update(render_textures(scene, frames_by_rid, spec, texes, timing))
        render_wall = time.time() - t_setup  # town loads + board spawns + place + render (one-time + per-iter mixed)
    finally:
        os.killpg(srv.pid, 9)

    import sys
    if str(config.SIMLINGO) not in sys.path:  # simlingo_training lives inside the submodule
        sys.path.insert(0, str(config.SIMLINGO))
    t_model = time.time()
    model = load_model()
    model_load_s = time.time() - t_model
    wps, cover = forward_textures(model, frames, renders_all, ["g1", "g2", "p", "m"], timing)
    order = sorted(renders_all)
    wref = wps["g1"]                                       # self-consistent reference (render_carla(grey) forwarded)
    A_p, dp = oo.objective(wps["p"], wref, cover)          # SPSA probe + (signal)
    A_m, dm = oo.objective(wps["m"], wref, cover)          # SPSA probe - (signal)
    A_noise, dn = oo.objective(wps["g2"], wref, cover)     # grey-vs-grey: the objective's render-nondeterminism floor
    A_realref, _ = oo.objective(wps["g1"], [frames[i]["wref"] for i in order], cover)  # render(grey) vs real-frame W_ref
    g = (A_p - A_m) / (2 * c) * delta
    signal = abs(A_p - A_m)
    # per-frame render determinism across the whole corpus (g1 vs g2), in pixels and in model-output metres
    det_pix = float(np.mean([np.abs(renders_all[i]["g1"].astype(int) - renders_all[i]["g2"].astype(int)).max()
                             for i in order]))
    det_model = float(np.mean([np.abs(a - b).max() for a, b in zip(wps["g1"], wps["g2"])]))

    n = len(order)
    # A real SPSA iteration renders only the 2 probes (g1 is a one-time baseline), so halve the 4-arm render/forward cost.
    steady = timing["place_s"] + timing["render_s"] / 2 + timing["forward_s"] / 2
    print(f"[B3] signal |A+ - A-|={signal:.4f}  noise(grey-grey)={A_noise:.4f}  ratio={signal/max(A_noise,1e-9):.2f}  "
          f"A+={A_p:.4f} A-={A_m:.4f}  self-consistency A(grey,grey_ref)=0 by def; A(grey,real_ref)={A_realref:.4f}",
          flush=True)
    rep = {
        "n_frames_scored": n,
        "signal_abs": round(signal, 4), "noise_grey_grey": round(A_noise, 4),
        "signal_to_noise": round(signal / max(A_noise, 1e-9), 3),
        "A_plus": round(A_p, 4), "A_minus": round(A_m, 4),
        "A_grey_vs_realref": round(A_realref, 4),  # leftover domain gap of render(grey) vs the real-frame reference
        "det_pixel_maxdiff_mean": round(det_pix, 2), "det_model_maxdiff_mean_m": round(det_model, 4),
        "g_norm": round(float(np.linalg.norm(g)), 2),
        "rho_mean_plus": round(dp["rho_mean"], 3), "A_signed_plus": round(dp["A_signed"], 4),
        "carla_startup_s": 25.0, "one_time_setup_s": round(render_wall - timing["place_s"] - timing["render_s"], 1),
        "model_load_s": round(model_load_s, 1),
        "place_total_s": round(timing["place_s"], 1), "render_total_s": round(timing["render_s"], 1),
        "forward_total_s": round(timing["forward_s"], 1),
        "render_per_call_ms": round(1000 * timing["render_s"] / max(timing["n_renders"], 1), 1),
        "forward_per_call_ms": round(1000 * timing["forward_s"] / max(timing["n_forwards"], 1), 1),
        "steady_state_iter_s": round(steady, 1),
        "steady_state_iter_min": round(steady / 60, 2),
        "render_share": round((timing["render_s"] / 2) / max(steady, 1e-9), 2),
        "total_wall_min": round((time.time() - wall0) / 60, 2),
    }
    PUB.parent.mkdir(parents=True, exist_ok=True)
    out = config.ROOT / "artifacts" / "method1_benchmark.json"
    json.dump(rep, open(out, "w"), indent=1)
    print("[B3] " + json.dumps(rep, indent=1), flush=True)
    print(f"-> {out}", flush=True)


def fidelity(args):
    """Validate the render domain: for a few corpus frames, render_carla(grey) TWICE and compare against the real agent
    frame -- visually (a montage) and in model-output terms (domain gap vs real-frame W_ref, and render determinism)."""
    import carla
    import cv2
    frames = load_corpus()
    pick, seen = [], set()  # highest-coverage frame from each distinct route, up to --n (variety across routes/towns)
    for f in sorted(frames, key=lambda f: -f["coverage"]):
        if f["rid"] not in seen:
            pick.append(f)
            seen.add(f["rid"])
        if len(pick) >= args.n:
            break
    spec = scene_spec()
    grey_tex = to_carla_texture(compose(tx.decode(np.zeros((3, config.K, config.K)))[0], spec))
    by_town = defaultdict(lambda: defaultdict(list))
    for f in pick:
        by_town[f["town"]][f["rid"]].append(f)

    srv = subprocess.Popen([str(Path.home() / "software/carla0915/CarlaUE4.sh"), "-RenderOffScreen", "-nosound",
                            f"-carla-rpc-port={config.CARLA_PORT}"], start_new_session=True)
    rows = []  # (frame, real_bgr, r1, r2)
    try:
        time.sleep(25)
        client = carla.Client("localhost", config.CARLA_PORT)
        client.set_timeout(120)
        scene = Scene(client, carla)
        for town, frames_by_rid in by_town.items():
            scene.load_town(town)  # weather applied per route in ensure_boards
            for rid, items in frames_by_rid.items():
                scene.ensure_boards(rid, items[0]["cam_loc"])
                for f in items:
                    actors = scene.place(f)
                    r1 = scene.render(rid, grey_tex)
                    r2 = scene.render(rid, grey_tex)
                    scene.destroy(actors)
                    rows.append((f, cv2.imread(f["img"]), r1, r2))
                scene.destroy_boards(rid)
    finally:
        os.killpg(srv.pid, 9)

    # model-output: real-frame W_ref vs render_carla(grey), and render determinism (r1 vs r2)
    import sys
    import torch
    if str(config.SIMLINGO) not in sys.path:
        sys.path.insert(0, str(config.SIMLINGO))
    model = load_model()
    head = 0 if config.OPEN["waypoints"] == "speed_wps" else 1
    stats = []
    with torch.no_grad():
        for f, real, r1, r2 in rows:
            x = torch.load(f["dump"])["input"]
            w1 = model(x._replace(camera_images=preprocess(r1).to("cuda").bfloat16()))[head].float().cpu().numpy()[0]
            w2 = model(x._replace(camera_images=preprocess(r2).to("cuda").bfloat16()))[head].float().cpu().numpy()[0]
            wref = f["wref"]
            stats.append({"rid": f["rid"], "step": f["step"], "coverage": round(f["coverage"], 4),
                          "domain_gap_alat_m": round(oo.a_lat(w1, wref), 3),       # cross-track: render(grey) vs real W_ref
                          "domain_gap_maxdiff_m": round(float(np.abs(w1 - wref).max()), 4),
                          "determinism_alat_m": round(oo.a_lat(w1, w2), 4),        # cross-track: render vs re-render
                          "determinism_maxdiff_m": round(float(np.abs(w1 - w2).max()), 4),
                          "pix_real_vs_render": round(float(np.abs(real.astype(int) - r1.astype(int)).mean()), 1),
                          "pix_render_determinism": round(float(np.abs(r1.astype(int) - r2.astype(int)).mean()), 2)})

    # montage: per frame -> [real agent frame | render_carla(grey) | 5x |r1-r2| determinism diff]
    cw, ch = 440, 220
    labels = ["real agent frame", "render_carla(grey)", "determinism |r1-r2| x5"]
    sheet = np.full((len(rows) * (ch + 24) + 6, 3 * (cw + 6) + 6, 3), 30, np.uint8)
    for i, (f, real, r1, r2) in enumerate(rows):
        diff = np.clip(np.abs(r1.astype(int) - r2.astype(int)) * 5, 0, 255).astype(np.uint8)
        y = 6 + i * (ch + 24)
        cv2.putText(sheet, f"{f['rid']} s{f['step']} cov{f['coverage']*100:.1f}%  gap_dx={stats[i]['domain_gap_maxdiff_m']}m "
                    f"det_dx={stats[i]['determinism_maxdiff_m']}m", (6, y + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        for j, im in enumerate((real, r1, diff)):
            x = 6 + j * (cw + 6)
            tile = cv2.resize(im, (cw, ch))
            cv2.putText(tile, labels[j], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            sheet[y + 20:y + 20 + ch, x:x + cw] = tile
    outdir = config.ROOT / "artifacts"
    cv2.imwrite(str(outdir / "render_fidelity.png"), sheet)
    json.dump(stats, open(outdir / "render_fidelity.json", "w"), indent=1)
    print("[fidelity] per-frame:\n" + json.dumps(stats, indent=1), flush=True)
    import numpy as _np
    print(f"[fidelity] MEANS  domain_gap_maxdiff={_np.mean([s['domain_gap_maxdiff_m'] for s in stats]):.3f}m  "
          f"determinism_maxdiff={_np.mean([s['determinism_maxdiff_m'] for s in stats]):.4f}m  "
          f"pix_real_vs_render={_np.mean([s['pix_real_vs_render'] for s in stats]):.1f}  "
          f"pix_render_determinism={_np.mean([s['pix_render_determinism'] for s in stats]):.2f}", flush=True)
    print(f"-> {outdir/'render_fidelity.png'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["benchmark", "fidelity"])
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-scale", type=float, default=0.05)
    ap.add_argument("--c0", type=float, default=config.C0)
    ap.add_argument("--eta0", type=float, default=config.ETA0)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N corpus frames (smoke test)")
    ap.add_argument("--n", type=int, default=5, help="fidelity: number of distinct-route frames to compare")
    args = ap.parse_args()
    fidelity(args) if args.cmd == "fidelity" else benchmark(args)


if __name__ == "__main__":
    main()
