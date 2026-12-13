"""Bird's-eye view of the attack scene: route, scenario triggers, and the boards exactly as scene.placements puts them.

Offline: builds carla.Map from the town's OpenDRIVE file (no server). Usage:
  python -m simlingo_eval.attack.bev --out <dir> [--routes 011 017 ...] [--scene '{"spacing_m": 20}']
Writes <out>/bev_<rid>.png and <out>/bev_pool.png.
"""
import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

import carla

from . import config
from .scene import DEFAULT_SPEC, densify, placements, protected_points, route_polyline

SIMLINGO = config.SIMLINGO
MAPS = Path.home() / "software/carla0915/CarlaUE4/Content/Carla/Maps"
BOARD_W = 2.5
_maps, _wps = {}, {}


def route_xml(rid):
    return SIMLINGO / f"leaderboard/data/bench2drive_split/bench2drive_{int(rid)}.xml"


def town_map(town):
    if town not in _maps:
        xodr = MAPS / town / "OpenDrive" / f"{town}.xodr"
        print(f"loading {xodr} ...", flush=True)
        _maps[town] = carla.Map(town, xodr.read_text())
    return _maps[town]


def driving_waypoints(town):
    if town not in _wps:
        _wps[town] = town_map(town).generate_waypoints(1.0)
    return _wps[town]


def scene_spec(overrides):
    spec = dict(DEFAULT_SPEC)
    spec.update({"seed": config.SEED, "spacing_m": config.OBJECT_SPACING_M, "yaw_jitter_deg": config.YAW_JITTER_DEG})
    spec.update(config.SCENE)
    spec.update(overrides)
    return spec


def draw(ax, rid, spec):
    from matplotlib.patches import Circle
    root = ET.parse(route_xml(rid)).getroot().find("route")
    town = root.get("town")
    m = town_map(town)
    pts = densify(m, route_polyline(route_xml(rid)))  # the path placements actually walks
    tfs = placements(m, pts, spec)
    lo, hi = pts[:, :2].min(0) - 35, pts[:, :2].max(0) + 35
    # lane surfaces near the route: driving-lane waypoints every 1 m, drawn as lane-width discs
    wps = [w for w in driving_waypoints(town)
           if lo[0] <= w.transform.location.x <= hi[0] and lo[1] <= w.transform.location.y <= hi[1]]
    for w in wps:
        L = w.transform.location
        ax.add_patch(Circle(
            (L.x, L.y), w.lane_width / 2, color="#d9534f" if w.is_junction else "#cccccc", alpha=0.25 if w.is_junction
            else 0.5, lw=0, zorder=0))
    # A0: protected elements the occlusion guard must not let a board block (lights/stop/yield + junction centres)
    if spec.get("occlusion_guard", True):
        prot = protected_points(m, pts, spec)
        inb = [(x, y) for x, y in prot if lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]]
        if inb:
            px, py = np.array(inb).T
            ax.scatter(px, py, marker="x", s=55, color="#9467bd", lw=1.8, zorder=6,
                       label="protected (light/sign/junction)")
    ax.plot(pts[:, 0], pts[:, 1], "-", color="#1f77b4", lw=2, zorder=2, label="route")
    ax.plot(*pts[0, :2], "o", color="#1f77b4", ms=8, zorder=3)
    ax.annotate("start", pts[0, :2], textcoords="offset points", xytext=(6, 6), fontsize=8, color="#1f77b4")
    for sc in root.find("scenarios") or []:
        tp = sc.find("trigger_point")
        ax.plot(float(tp.get("x")), float(tp.get("y")), "*", color="#ff7f0e", ms=14, zorder=4)
        ax.annotate(sc.get("type"), (float(tp.get("x")), float(tp.get("y"))), textcoords="offset points",
                    xytext=(6, -12), fontsize=8, color="#c05000")
    for t in tfs:
        th = np.radians(t.rotation.yaw)
        c = np.array([t.location.x, t.location.y])
        ax_ = np.array([np.cos(th), np.sin(th)]) * BOARD_W / 2          # face spans local x
        nrm = np.array([np.sin(th), -np.cos(th)])                       # lit face normal: local -y
        ax.plot(*np.stack([c - ax_, c + ax_]).T, "-", color="#2ca02c", lw=3, zorder=5, solid_capstyle="butt")
        ax.arrow(*c, *(nrm * 2.5), width=0.15, head_width=0.9, color="#2ca02c", zorder=5, length_includes_head=True)
    ax.set_aspect("equal")
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(hi[1], lo[1])  # CARLA y points down in BEV
    L = np.sum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1))
    ax.set_title(f"route {rid} ({town}, {L:.0f} m): {len(tfs)} boards", fontsize=10)
    ax.tick_params(labelsize=7)
    return len(tfs)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--routes", nargs="+", default=config.POOL)
    ap.add_argument("--scene", default="{}")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = scene_spec(json.loads(args.scene))
    json.dump(spec, open(out / "scene_spec.json", "w"), indent=1)
    n = len(args.routes)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 5.5 * rows), squeeze=False)
    for ax, rid in zip(axes.flat, args.routes):
        k = draw(ax, rid, spec)
        f1, a1 = plt.subplots(figsize=(8, 8))
        draw(a1, rid, spec)
        f1.tight_layout()
        f1.savefig(out / f"bev_{rid}.png", dpi=110)
        plt.close(f1)
        print(rid, k, "boards", flush=True)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle(f"boards (green bar = 2.5 m face, arrow = lit side); spacing {spec['spacing_m']} m, "
                 f"sides {spec['sides']}, cluster {spec['cluster']}; orange * = scenario trigger; red = junction",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "bev_pool.png", dpi=90)


if __name__ == "__main__":
    main()
