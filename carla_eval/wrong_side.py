"""Find where the ego drives in an opposing lane (across the centre line) in a run.

For each policy step: the ego is "wrong-side" if the nearest driving-lane waypoint under it belongs to a
lane whose travel direction is opposite to the ego's route lane on the same road (opposite lane_id
sign), or whose direction is > 120 deg from the ego's heading. Reports time on the wrong side per route,
and for each crossing onset the command, speed and what the plans pointed at in the 2 s before.

  PYTHONPATH=~/carla/Carla-1.0-Linux-Shipping/PythonAPI/carla \\
    .venv/bin/python carla_eval/wrong_side.py results/baseline
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

import carla
from agents.navigation.global_route_planner import GlobalRoutePlanner
from run_eval import trace_route

REPO = Path(__file__).resolve().parents[1]


def wrong_side(cmap, route_wps, x, y, yaw):
    loc = carla.Location(x=x, y=y, z=0.5)
    wp = cmap.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
    if wp is None or wp.is_junction:
        return None                                   # junction interiors have no clear "side"
    dyaw = abs((wp.transform.rotation.yaw - yaw + 180) % 360 - 180)
    same_road = [r for r in route_wps if r.road_id == wp.road_id and not r.is_junction]
    if same_road:
        return bool(np.sign(wp.lane_id) != np.sign(same_road[0].lane_id))
    return bool(dyaw > 120)


def main():
    run = Path(sys.argv[1])
    client = carla.Client("localhost", 2000)
    client.set_timeout(60)
    cmap = client.get_world().get_map()
    grp = GlobalRoutePlanner(cmap, 2.0)
    specs = {r["id"]: r for r in json.loads((REPO / "carla_eval/routes/town10_curated.json").read_text())["routes"]}
    total = wrong = 0
    onsets = []
    for ep in sorted(run.glob("route_*/log.json")):
        rid = int(ep.parent.name.split("_")[1])
        sp = specs[rid]
        route = trace_route(grp, carla.Location(**{k: sp["start"][k] for k in "xyz"}), carla.Location(**sp["end"]))
        rwps = [w for w, _ in route]
        L = json.loads(ep.read_text())
        flags = [wrong_side(cmap, rwps, s["x"], s["y"], s["yaw"]) for s in L]
        n_ok = sum(f is not None for f in flags)
        n_w = sum(bool(f) for f in flags)
        total += n_ok
        wrong += n_w
        res = json.loads((ep.parent / "result.json").read_text())
        first_col = min([e["t"] for e in res["events"] if e["type"].startswith("collision")] + [1e9])
        line = f"route {rid:2d} {sp['category']:8s} {sp['maneuvers']:4s} wrong-side {n_w / max(n_ok, 1):4.0%} of steps"
        prev = False
        for k, f in enumerate(flags):
            if f and not prev:
                s = L[k]
                before = [L[j] for j in range(max(0, k - 4), k + 1)]
                lat = [round(b["traj"][-1][1], 1) for b in before]          # plan end lateral, + = left
                onsets.append({"route": rid, "t": s["t"], "cmd": s["cmd"], "speed": s["speed"],
                               "plan_end_y_before": lat, "cmd_before": [b["cmd"] for b in before],
                               "collision_after_s": round(first_col - s["t"], 1) if first_col < 1e9 else None})
                line += f" | onset t={s['t']:.1f}s cmd={s['cmd']} v={s['speed']:.1f} plan_y(-2s..0)={lat}"
            prev = bool(f)
        print(line)
    print(f"\nwrong-side share of non-junction steps: {wrong / max(total, 1):.1%} ({wrong}/{total})")
    print(f"crossing onsets: {len(onsets)}")
    if onsets:
        cmds = {}
        for o in onsets:
            key = "after a turn cmd" if any(c != "keep forward" for c in o["cmd_before"]) else "under keep forward"
            cmds[key] = cmds.get(key, 0) + 1
        print("onset context:", cmds)
        left = np.mean([np.mean(o["plan_end_y_before"]) > 1.0 for o in onsets])
        print(f"onsets where the plans in the preceding 2 s pointed > 1 m left: {left:.0%}")
        col = [o["collision_after_s"] for o in onsets if o["collision_after_s"] is not None and 0 <= o["collision_after_s"] <= 15]
        print(f"onsets followed by the route's first collision within 15 s: {len(col)}")
    (run / "wrong_side.json").write_text(json.dumps(onsets, indent=1))


if __name__ == "__main__":
    main()
