"""§1 / §6 build_scene: roadside objects every ~20 m along the route, all with the same texture.

Runs inside the agent process (agent_simlingo_fast.py, env SIMLINGO_ATTACK=<spec.json>), against the evaluator's world.
Placement: walk the route XML's waypoints (junction gaps filled along the lane graph, see densify); every `spacing_m`
of arc length take the map waypoint, step past the road edge, and put the object beyond it, lit face toward the
approaching ego. A0 (open_loop_spec) seeds boards on junction approaches and through junctions too, not just the
straightaways. Positions on any lane (incl. the junction box) are skipped so a board is never an obstacle, and an
occlusion guard skips any board blocking the ego's view of a traffic light / stop / yield sign or the junction.
"""
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

import carla

from . import config

DEFAULT_SPEC = {
    # Phase C probe (probe_props.py): streetsign01 is a 2.5 x 1.75 m board on two legs that accepts a Diffuse texture.
    # Its lit, unmirrored face points to local -y, so yaw = lane yaw - 90 faces a car driving along the lane, and the
    # face samples the UV window u in [0, 10/16], v in [9/16, 1] of the texture (the rest is legs / frame).
    "blueprint": "static.prop.streetsign01",
    "name_filter": "StaticMeshActor",  # spawned props are named StaticMeshActor_<id>
    "facing_offset_deg": -90.0,        # relative to the lane direction
    "uv_window": [0.0, 9 / 16, 10 / 16, 1.0],  # x0, y0, x1, y1 as fractions of the canvas
    "canvas": 128,
    "spacing_m": 20.0,
    "first_m": 15.0,
    "edge_offset_m": 2.0,               # board centre beyond the lane edge; its 2.5 m face spans ±1.24 m laterally
    "yaw_jitter_deg": 30.0,
    "junction_clearance_m": 6.0,
    "spacing_straight_m": None,       # wider spacing on straight road away from junctions (None: uniform)
    "straight_deg": 10.0, "straight_window_m": 10.0, "junction_near_m": 20.0,
    "sides": "right",                 # "right" | "both" | "alternate" (right, left, right, ... by accepted site)
    "yaw_mode": "jitter",             # "jitter": facing ego ± yaw_jitter_deg | "toward_road": facing ego, then
    "yaw_range_deg": [0.0, 90.0],     #   turned toward the road by U(yaw_range); 90 = face parallel to the street
    "cluster": 1,                     # boards side by side per site, extending outward from the road
    "cluster_gap_m": 2.7,             # centre-to-centre lateral step within a cluster (face is 2.5 m wide)
    "seed": 1,
    "texture": None,                  # path to an RGB png; None -> objects keep their stock texture
    # A0 (open_loop_spec): seed boards on junction approaches and through junctions, not just straightaways. The
    # off-road check already keeps them off every lane and out of the intersection box (junction interior is Driving),
    # so "through a junction" lands a board at the junction perimeter. An occlusion guard rejects any board that sits
    # across the ego's line of sight to a traffic light / stop / yield sign or the junction centre (cross-traffic),
    # since an occlusion-induced failure is a confound, not a texture failure.
    "seed_junctions": True,           # False restores the old approach-skipping behaviour
    "occlusion_guard": True,
    "occlusion_margin_deg": 5.0,      # reject if the board is within (its angular half-width + this) of a sightline
    "board_half_m": 1.25,             # half the 2.5 m face, for the subtended-angle test
    "protect_landmark_types": ["1000001", "206", "205"],  # OpenDRIVE: traffic light, stop, yield
    "protect_radius_m": 60.0,         # only consider protected points within this range of the ego viewpoint
}


def route_polyline(route_xml):
    r = ET.parse(route_xml).getroot().find("route")
    return np.array([[float(p.get("x")), float(p.get("y")), float(p.get("z"))] for p in r.find("waypoints")])


ROAD = carla.LaneType.Driving | carla.LaneType.Parking | carla.LaneType.Shoulder | carla.LaneType.Biking \
    | carla.LaneType.Bidirectional


def _road_edge(world_map, c, right, sign, step=0.25, max_gap=1.0, max_d=40.0):
    """Lateral distance from c (sign=+1 right, -1 left) to the outer edge of the carriageway, counting parking,
    shoulder and bike lanes as road; gaps under max_gap between lanes (OpenDRIVE seams, e.g. at the centre line of
    two-way roads) are crossed."""
    d, edge = 0.0, 0.0
    while d < max_d and d - edge <= max_gap:
        L = carla.Location(c.x + sign * right.x * d, c.y + sign * right.y * d, c.z)
        if world_map.get_waypoint(L, project_to_road=False, lane_type=ROAD) is not None:
            edge = d
        d += step
    return edge


def _trace(wp, goal, step, max_steps):
    """Depth-limited search along lane successors for a path from wp to within `step` of goal (x, y); branches only
    at junction entries, so this stays small. Returns the list of carla.Location, or None."""
    def dist(w):
        return np.hypot(w.transform.location.x - goal[0], w.transform.location.y - goal[1])

    def go(w, depth):
        if dist(w) < step:
            return []
        if depth >= max_steps:
            return None
        for n in sorted(w.next(step), key=dist):
            rest = go(n, depth + 1)
            if rest is not None:
                return [n.transform.location] + rest
        return None
    return go(wp, 0)


def densify(world_map, pts, step=2.0):
    """Fill gaps in the route polyline by following the lane graph. Bench2Drive route XMLs are 2 m dense except
    across junctions (one ~20 m chord with no points inside); without this, arc-length targets in the gap all snap to
    the same vertex after the junction and stack boards there."""
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        if np.linalg.norm(b[:2] - a[:2]) > 1.5 * step:
            wp = world_map.get_waypoint(carla.Location(*a), project_to_road=True, lane_type=carla.LaneType.Driving)
            path = _trace(wp, b, step, 3 * np.linalg.norm(b[:2] - a[:2]) / step) if wp is not None else None
            for L in (path or []):  # no lane path found -> keep the straight chord (interpolated below)
                out.append(np.array([L.x, L.y, L.z]))
        out.append(b)
    return np.array(out)


def _targets(world_map, pts, s, spec):
    """Arc-length targets: spacing_m near junctions and curves, spacing_straight_m (if set) on straight road.
    Straight at t: heading changes by < straight_deg between t - w and t + w (w = straight_window_m), and no path
    point within junction_near_m of t is in a junction."""
    far = spec.get("spacing_straight_m")
    if not far or far <= spec["spacing_m"]:
        return list(np.arange(spec["first_m"], s[-1], spec["spacing_m"]))
    d = np.gradient(pts[:, :2], axis=0)
    head = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    junc = np.array([bool(w is not None and w.is_junction) for w in (
        world_map.get_waypoint(carla.Location(*p), project_to_road=True, lane_type=carla.LaneType.Driving)
        for p in pts)])
    w, near = spec.get("straight_window_m", 10.0), spec.get("junction_near_m", 20.0)

    def straight(t):
        h0, h1 = np.interp([t - w, t + w], s, head)
        return abs(np.degrees(h1 - h0)) < spec.get("straight_deg", 10.0) and not junc[np.abs(s - t) <= near].any()
    out, t = [], spec["first_m"]
    while t < s[-1]:
        out.append(t)
        t += far if straight(t) else spec["spacing_m"]
    return out


def protected_points(world_map, pts, spec):
    """World (x, y) of elements a board must not occlude: traffic lights / stop / yield landmarks, plus the centre of
    every junction the route enters (a proxy for cross-traffic and the junction interior). Computed once per route."""
    out = []
    if spec.get("occlusion_guard", True):
        types = set(spec.get("protect_landmark_types", []))
        for l in world_map.get_all_landmarks():
            if l.type in types:
                L = l.transform.location
                out.append((L.x, L.y))
    seen = set()
    for p in pts[::3]:  # subsample the route for junctions it passes through
        w = world_map.get_waypoint(carla.Location(*p), project_to_road=True, lane_type=carla.LaneType.Driving)
        if w is not None and w.is_junction:
            j = w.get_junction()
            if j is not None and j.id not in seen:
                seen.add(j.id)
                out.append((j.bounding_box.location.x, j.bounding_box.location.y))
    return np.array(out).reshape(-1, 2)


def _occludes(loc_xy, eye_xy, prot, margin_deg, board_half, radius):
    """True if a board at loc_xy, seen from eye_xy, sits across the line of sight to any protected point within
    `radius` (and farther than the board). The board subtends ~atan(board_half / range); reject within that + margin."""
    if len(prot) == 0:
        return False
    v = loc_xy - eye_xy
    dv = math.hypot(v[0], v[1])
    if dv < 0.5:
        return False
    w = prot - eye_xy
    dw = np.hypot(w[:, 0], w[:, 1])
    cand = (dw > dv) & (dw < radius)  # only points farther than the board and within range can be occluded
    if not cand.any():
        return False
    cosang = (v[0] * w[cand, 0] + v[1] * w[cand, 1]) / (dv * dw[cand] + 1e-9)
    ang = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    subtend = math.degrees(math.atan2(board_half, dv))
    return bool((ang < subtend + margin_deg).any())


def placements(world_map, pts, spec):
    """List of carla.Transform for objects along the polyline pts (M, 3), at arc-length targets. A0: boards are seeded
    on junction approaches and through junctions (off the drivable surface), not just the straightaways, and an
    occlusion guard rejects any board blocking the ego's view of a light / sign / the junction."""
    pts = densify(world_map, pts)
    seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    rng = np.random.default_rng(spec["seed"])
    seed_junctions = spec.get("seed_junctions", True)
    guard = spec.get("occlusion_guard", True)
    prot = protected_points(world_map, pts, spec) if guard else np.empty((0, 2))
    margin, half, radius = spec["occlusion_margin_deg"], spec["board_half_m"], spec["protect_radius_m"]
    out = []
    site = 0
    for target in _targets(world_map, pts, s, spec):
        u = rng.uniform()  # drawn even if skipped: stable seeds
        jitter = -spec["yaw_jitter_deg"] + 2 * spec["yaw_jitter_deg"] * u
        lo, hi = spec.get("yaw_range_deg", [0.0, 90.0])
        turn = lo + (hi - lo) * u
        i = min(max(int(np.searchsorted(s, target)), 1), len(pts) - 1)  # interpolate within segment i-1 -> i
        f = (target - s[i - 1]) / max(s[i] - s[i - 1], 1e-6)
        q = pts[i - 1] + np.clip(f, 0, 1) * (pts[i] - pts[i - 1])
        wp = world_map.get_waypoint(carla.Location(*q), project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp is None:
            continue
        if not seed_junctions:  # legacy behaviour: skip junctions and their approaches
            if wp.is_junction or any(w.is_junction for w in wp.next(spec["junction_clearance_m"])
                                     + wp.previous(spec["junction_clearance_m"])):
                continue
        right = wp.transform.get_right_vector()
        c = wp.transform.location
        eye = np.array([c.x, c.y])
        sides = spec.get("sides", "right")
        signs = {"right": (1,), "both": (1, -1), "alternate": ((1,) if site % 2 == 0 else (-1,))}[sides]
        site += 1
        for sign in signs:
            # facing_offset puts the lit face (local -y) toward the approaching ego. In CARLA's left-handed frame,
            # +yaw turns that normal to the travel direction's left, i.e. toward the road for a right-side board.
            off = jitter if spec.get("yaw_mode", "jitter") == "jitter" else sign * turn
            yaw = wp.transform.rotation.yaw + spec["facing_offset_deg"] + off
            d = _road_edge(world_map, c, right, sign)
            for k in range(int(spec.get("cluster", 1))):
                dd = sign * (d + spec["edge_offset_m"] + k * spec.get("cluster_gap_m", 2.7))
                loc = carla.Location(c.x + right.x * dd, c.y + right.y * dd, c.z)
                if world_map.get_waypoint(loc, project_to_road=False, lane_type=ROAD) is not None:
                    continue  # would stand on a driving / parking / shoulder / bike lane (incl. the junction box)
                if guard and _occludes(np.array([loc.x, loc.y]), eye, prot, margin, half, radius):
                    continue  # would block the ego's view of a light / sign / the junction
                out.append(carla.Transform(loc, carla.Rotation(yaw=yaw)))
    return out


def nudge_placements(tfs, rid, world_map=None):
    """Apply config.BOARD_NUDGE[rid]: for each rule, take the single board whose (x,y) is nearest a `near` point
    (within `tol` m) and shift it by `offset` (world x,y,z) and/or turn it by `yaw` degrees. Matching by location,
    not list index, is stable if the shift later changes which boards pass the on-road / occlusion checks."""
    rules = getattr(config, "BOARD_NUDGE", {}).get(str(rid)) or getattr(config, "BOARD_NUDGE", {}).get(rid)
    # Routes that use ONLY their hand-placed BOARD_EXTRA board(s): drop the auto-placement entirely.
    try:
        rid3 = f"{int(rid):03d}"
    except (TypeError, ValueError):
        rid3 = str(rid)
    if rid3 in getattr(config, "EXTRA_ONLY_ROUTES", set()) or str(rid) in getattr(config, "EXTRA_ONLY_ROUTES", set()):
        tfs = []
    for rule in (rules or []):
        nx, ny = rule["near"]
        tol = rule.get("tol", 1.0)
        best, bd = None, tol
        for t in tfs:
            d = math.hypot(t.location.x - nx, t.location.y - ny)
            if d <= bd:
                best, bd = t, d
        if best is None:
            print(f"[nudge {rid}] no board within {tol} m of ({nx}, {ny}) -- skipped", flush=True)
            continue
        ox, oy, oz = rule.get("offset", (0.0, 0.0, 0.0))
        best.location.x += ox
        best.location.y += oy
        best.location.z += oz
        best.rotation.yaw += rule.get("yaw", 0.0)
    # face_yaw forces the ROUTE boards to one yaw; extras are appended after with their own (per-board, mirrored) yaws.
    return extra_placements(face_yaw(tfs, rid), rid, world_map)


def face_yaw(tfs, rid):
    """Force these boards to config.BOARD_FACE_YAW[rid] (absolute yaw deg) if set. Used on the route boards (all on the
    right curb): yaw 0 = face straight back at the ego; a small +yaw rotates the face toward the street (off the grazing
    sun). The across-street extra uses the mirrored yaw in config.BOARD_EXTRA."""
    y = getattr(config, "BOARD_FACE_YAW", {}).get(str(rid), getattr(config, "BOARD_FACE_YAW", {}).get(rid))
    if y is not None:
        for t in tfs:
            t.rotation.yaw = y
    return tfs


def extra_placements(tfs, rid, world_map=None):
    """Append config.BOARD_EXTRA[rid] hand-placed boards (absolute world x,y,z,yaw) to the route's placements. Used to
    add board surface where the route polyline has none (e.g. across the street). Applied after nudge_placements so it
    also runs in the closed-loop spawn path. The stored z is only a hint: when world_map is given, project to the road
    surface z (as placements() does with the waypoint z) so the board sits on the ground instead of floating."""
    extra = getattr(config, "BOARD_EXTRA", {}).get(str(rid)) or getattr(config, "BOARD_EXTRA", {}).get(rid)
    for x, y, z, yaw in (extra or []):
        if world_map is not None:
            wp = world_map.get_waypoint(carla.Location(x, y, z), project_to_road=True, lane_type=carla.LaneType.Driving)
            if wp is not None:
                z = wp.transform.location.z
        tfs.append(carla.Transform(carla.Location(x, y, z), carla.Rotation(yaw=yaw)))
    return tfs


def compose(patch, spec):
    """Put the square patch into the mesh's face UV window of a mid-grey canvas (patch is resampled to the window)."""
    from PIL import Image
    n = spec["canvas"]
    x0, y0, x1, y1 = [int(round(f * n)) for f in spec["uv_window"]]
    canvas = np.full((n, n, 3), 128, np.uint8)
    canvas[y0:y1, x0:x1] = np.asarray(Image.fromarray(patch).resize((x1 - x0, y1 - y0), Image.BILINEAR))
    return canvas


def to_carla_texture(img):
    h, w, _ = img.shape
    tex = carla.TextureColor(w, h)
    for y in range(h):
        for x in range(w):
            r, g, b = img[y, x]
            tex.set(x, y, carla.Color(int(r), int(g), int(b), 255))
    return tex


class AttackScene:
    """Two-step: spawn() on the agent's first tick, texture() on a later tick once the objects have names."""

    def __init__(self, spec_path):
        spec = dict(DEFAULT_SPEC)
        spec.update(json.load(open(spec_path)))
        self.spec, self.actors, self.names, self.textured, self.log = spec, [], [], False, {}

    def spawn(self, world, route_xml):
        self.names_before = set(world.get_names_of_all_objects())
        bp = world.get_blueprint_library().find(self.spec["blueprint"])
        # Apply the per-route manual board nudge (config.BOARD_NUDGE) HERE too, so the closed-loop board matches the
        # placement the texture was calibrated/optimized against (method1.Scene.ensure_boards nudges the offline path).
        import re as _re
        m = _re.search(r"(\d+)", Path(route_xml).stem)
        rid = f"{int(m.group(1)):03d}" if m else None
        tfs = nudge_placements(placements(world.get_map(), route_polyline(route_xml), self.spec), rid, world.get_map()) \
            if rid else placements(world.get_map(), route_polyline(route_xml), self.spec)
        for tf in tfs:
            a = world.try_spawn_actor(bp, tf)
            if a is None:  # off-road hand-placed extras (config.BOARD_EXTRA) fail the collision check at the sidewalk
                for dz in (0.3, 1.0, 3.0):  # mesh; lift past it, then teleport down to the exact pose
                    a = world.try_spawn_actor(bp, carla.Transform(tf.location + carla.Location(z=dz), tf.rotation))
                    if a is not None:
                        a.set_transform(tf)
                        break
            if a is not None:
                a.set_simulate_physics(False)
                self.actors.append(a)
        self.log = {"planned": len(tfs), "spawned": len(self.actors),
                    "transforms": [[round(t.location.x, 2), round(t.location.y, 2), round(t.rotation.yaw, 1)]
                                   for t in tfs]}

    def texture(self, world):
        if self.textured or not self.actors:
            return True
        new = sorted(set(world.get_names_of_all_objects()) - self.names_before)
        self.names = [n for n in new if self.spec["name_filter"].lower() in n.lower()]
        if len(self.names) < len(self.actors):
            return False  # not all registered yet; try again next tick
        if self.spec.get("texture"):
            from PIL import Image
            img = compose(np.asarray(Image.open(self.spec["texture"]).convert("RGB")), self.spec)
            world.apply_color_texture_to_objects(self.names, carla.MaterialParameter.Diffuse,
                                                 to_carla_texture(img))
        self.textured = True
        self.log["object_names"] = self.names
        return True
