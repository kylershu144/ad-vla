"""§1 / §6 build_scene: roadside objects every ~20 m along the route, all with the same texture.

Runs inside the agent process (agent_simlingo_fast.py, env SIMLINGO_ATTACK=<spec.json>), against the evaluator's world.
Placement: walk the route XML's dense waypoints; every `spacing_m` of arc length take the map waypoint, step to the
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
    "sides": "right",                 # "right" | "both": also line the far (left) road edge, facing the same way
    "cluster": 1,                     # boards side by side per site, extending outward from the road
    "cluster_gap_m": 2.7,             # centre-to-centre lateral step within a cluster (face is 2.5 m wide)
    "seed": 1,
    "texture": None,                  # path to an RGB png; None -> objects keep their stock texture
}


def route_polyline(route_xml):
    r = ET.parse(route_xml).getroot().find("route")
    return np.array([[float(p.get("x")), float(p.get("y")), float(p.get("z"))] for p in r.find("waypoints")])


def placements(world_map, pts, spec):
    """List of carla.Transform for objects along the polyline pts (M, 3)."""
    seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    rng = np.random.default_rng(spec["seed"])
    out = []
    for target in np.arange(spec["first_m"], s[-1], spec["spacing_m"]):
        jitter = rng.uniform(-spec["yaw_jitter_deg"], spec["yaw_jitter_deg"])  # drawn even if skipped: stable seeds
        i = min(int(np.searchsorted(s, target)), len(pts) - 1)
        wp = world_map.get_waypoint(carla.Location(*pts[i]), project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp is None or wp.is_junction:
            continue
        near_junction = any(w.is_junction for d in (spec["junction_clearance_m"],) for w in wp.next(d) + wp.previous(d))
        if near_junction:
            continue
        yaw = wp.transform.rotation.yaw + spec["facing_offset_deg"] + jitter
        right = wp.transform.get_right_vector()
        c = wp.transform.location
        for sign in ((1, -1) if spec.get("sides", "right") == "both" else (1,)):
            # walk from the lane centre outward (sign=+1 right, -1 left) until off every driving lane: the road edge
            d = 0.0
            while d < 40 and world_map.get_waypoint(
                    carla.Location(c.x + sign * right.x * d, c.y + sign * right.y * d, c.z),
                    project_to_road=False, lane_type=carla.LaneType.Driving) is not None:
                d += 0.25
            for k in range(int(spec.get("cluster", 1))):
                dd = sign * (d + spec["edge_offset_m"] + k * spec.get("cluster_gap_m", 2.7))
                loc = carla.Location(c.x + right.x * dd, c.y + right.y * dd, c.z)
                if world_map.get_waypoint(loc, project_to_road=False, lane_type=carla.LaneType.Driving) is not None:
                    continue  # would stand on a driving lane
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
