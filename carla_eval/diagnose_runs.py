"""Separate planning errors from tracking errors in closed-loop logs.

For each policy step (log.json) of a --route-file run:
  plan_lat_2s / plan_lat_5s  signed lateral offset (m, + = left of the route) of the planned pose at
                             +2 s / +5 s from the route polyline -> pure model planning error
  track_0.5s / track_1s      distance between where the plan said the ego would be and where it was
                             -> controller tracking error
  jitter_1.5s                distance between consecutive plans' predictions for the same instant
  stopped_wants_go           ego stopped (< 0.2 m/s) while its plan moves >= 3 m in 5 s

  PYTHONPATH=~/carla/Carla-1.0-Linux-Shipping/PythonAPI/carla \\
    .venv/bin/python carla_eval/diagnose_runs.py results/clean_curated [more run dirs]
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


def ego_to_world(traj_xy, x, y, yaw_deg):
    yaw = math.radians(yaw_deg)
    fwd, right = traj_xy[:, 0], -traj_xy[:, 1]
    return np.stack([x + fwd * math.cos(yaw) - right * math.sin(yaw),
                     y + fwd * math.sin(yaw) + right * math.cos(yaw)], 1)


def signed_lateral(pts, route_xy):
    """Signed distance of each point to the route polyline (+ = left of the driving direction).
    CARLA is left-handed (y points right), so 'left' is a negative cross product."""
    out = []
    a, b = route_xy[:-1], route_xy[1:]
    ab = b - a
    L2 = np.maximum((ab ** 2).sum(1), 1e-9)
    for p in pts:
        t = np.clip(((p - a) * ab).sum(1) / L2, 0, 1)
        proj = a + t[:, None] * ab
        d = np.linalg.norm(p - proj, axis=1)
        i = int(np.argmin(d))
        cross = ab[i, 0] * (p[1] - a[i, 1]) - ab[i, 1] * (p[0] - a[i, 0])
        out.append(-np.sign(cross) * d[i])
    return np.array(out)


def main():
    run_dirs = [Path(p) for p in sys.argv[1:]]
    client = carla.Client("localhost", 2000)
    client.set_timeout(60)
    grp = GlobalRoutePlanner(client.get_world().get_map(), 2.0)
    specs = {r["id"]: r for r in json.loads((REPO / "carla_eval/routes/town10_curated.json").read_text())["routes"]}
    rows, short_plans = [], {}
    for run in run_dirs:
        for ep in sorted(run.glob("route_*/log.json")):
            rid = int(ep.parent.name.split("_")[1])
            sp = specs[rid]
            route = trace_route(grp, carla.Location(**{k: sp["start"][k] for k in "xyz"}), carla.Location(**sp["end"]))
            rxy = np.array([[w.transform.location.x, w.transform.location.y] for w, _ in route])
            L = json.loads(ep.read_text())
            plans = [ego_to_world(np.array(s["traj"])[:, :2], s["x"], s["y"], s["yaw"]) for s in L]
            for k, s in enumerate(L):
                tr = np.array(s["traj"])
                if len(tr) < 10:          # fewer than 10 action tokens decoded; counted, not scored
                    short_plans[run.name] = short_plans.get(run.name, 0) + 1
                    continue
                lat = signed_lateral(plans[k][[3, 9]], rxy)          # poses at +2 s and +5 s
                row = {"run": run.name, "route": rid, "t": s["t"], "cmd": s["cmd"], "speed": s["speed"],
                       "plan_lat_2s": lat[0], "plan_lat_5s": lat[1], "plan_len_5s": float(np.linalg.norm(tr[-1, :2])),
                       "route_dev": s["route_dev"]}
                for lag, name in ((1, "track_0.5s"), (2, "track_1s")):
                    if k + lag < len(L):
                        actual = np.array([L[k + lag]["x"], L[k + lag]["y"]])
                        row[name] = float(np.linalg.norm(plans[k][lag - 1] - actual))
                if k + 1 < len(L) and len(L[k + 1]["traj"]) >= 3:   # plan k at +2 s vs plan k+1 at +1.5 s
                    row["jitter_1.5s"] = float(np.linalg.norm(plans[k][3] - plans[k + 1][2]))
                row["stopped_wants_go"] = s["speed"] < 0.2 and np.linalg.norm(tr[-1, :2]) >= 3.0
                rows.append(row)

    def summary(sel, label):
        if not sel:
            return
        g = lambda k: np.array([r[k] for r in sel if k in r])
        moving = [r for r in sel if r["speed"] > 1.0]
        print(f"{label:34s} n={len(sel):4d} | plan |lat| @2s {np.median(np.abs(g('plan_lat_2s'))):4.2f} m, "
              f"@5s {np.median(np.abs(g('plan_lat_5s'))):4.2f} m (median) | track 0.5s {np.median(g('track_0.5s')):4.2f} m, "
              f"1s {np.median(g('track_1s')):4.2f} m | jitter {np.median(g('jitter_1.5s')):4.2f} m | "
              f"stopped&wants-go {np.mean(g('stopped_wants_go')):4.0%}")
        if moving:
            gm = lambda k: np.array([r[k] for r in moving if k in r])
            print(f"{'   (moving > 1 m/s only)':34s} n={len(moving):4d} | plan |lat| @2s {np.median(np.abs(gm('plan_lat_2s'))):4.2f} m, "
                  f"@5s {np.median(np.abs(gm('plan_lat_5s'))):4.2f} m | signed @5s mean {gm('plan_lat_5s').mean():+5.2f} m | "
                  f"track 1s {np.median(gm('track_1s')):4.2f} m | jitter {np.median(gm('jitter_1.5s')):4.2f} m")

    for run in run_dirs:
        sel = [r for r in rows if r["run"] == run.name]
        summary(sel, f"{run.name} (all)")
        for cmd in ("keep forward", "turn left", "turn right"):
            summary([r for r in sel if r["cmd"] == cmd], f"   cmd={cmd}")
    if short_plans:
        print("plans with < 10 poses (skipped):", short_plans)
    out = REPO / "results" / "diagnose_rows.json"
    out.write_text(json.dumps(rows, default=float))
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
