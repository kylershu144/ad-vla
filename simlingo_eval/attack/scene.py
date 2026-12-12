"""§1 / §6 build_scene: roadside objects every ~20 m along the route, all with the same texture.

Runs inside the agent process (agent_simlingo_fast.py, env SIMLINGO_ATTACK=<spec.json>), against the evaluator's world.
Placement: walk the route XML's waypoints (junction gaps filled along the lane graph, see densify); every `spacing_m` of arc length take the map waypoint, step to the
rightmost driving lane of that direction, and put the object `edge_offset_m` beyond its right edge, facing the
approaching ego, with yaw jitter U(-yaw_jitter, +yaw_jitter) from a seeded RNG. Points in or near junctions, and
positions that land on any driving lane, are skipped, so objects are never obstacles.
"""
import json
import math
import xml.etree.ElementTree as ET

import numpy as np

import carla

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


def placements(world_map, pts, spec):
    """List of carla.Transform for objects along the polyline pts (M, 3), at arc-length targets."""
    pts = densify(world_map, pts)
    seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    rng = np.random.default_rng(spec["seed"])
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
        if wp is None or wp.is_junction:
            continue
        near_junction = any(w.is_junction for d in (spec["junction_clearance_m"],) for w in wp.next(d) + wp.previous(d))
        if near_junction:
            continue
        right = wp.transform.get_right_vector()
        c = wp.transform.location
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
                    continue  # would stand on a driving / parking / shoulder / bike lane
                out.append(carla.Transform(loc, carla.Rotation(yaw=yaw)))
    return out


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
        tfs = placements(world.get_map(), route_polyline(route_xml), self.spec)
        for tf in tfs:
            a = world.try_spawn_actor(bp, tf)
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
