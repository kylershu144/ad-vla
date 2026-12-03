"""Curate a fixed, balanced route set for the clean/attacked evaluations.

Enumerates GlobalRoutePlanner routes between spawn-point pairs and keeps those that:
  - are --min-len..--max-len metres long,
  - need no lane change (AutoVLA only gets turn left / turn right / keep forward),
  - start on a plain driving lane at least --lead-in m before the first junction.
Then picks a balanced, spatially diverse set (straight-through, single left, single right), preferring
routes through intersections and over road not already covered, and gives each a weather condition.
The weathers are all daytime and bright, so a roadside adversarial object stays clearly visible: no night,
sunset glare (sun 15 deg), fog, dust storm or heavy rain.

  PYTHONPATH=~/carla/Carla-1.0-Linux-Shipping/PythonAPI/carla \\
    .venv/bin/python carla_eval/curate_routes.py --out carla_eval/routes/town10_curated.json
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np

import carla
from agents.navigation.global_route_planner import GlobalRoutePlanner
from agents.navigation.local_planner import RoadOption

TURN = {RoadOption.LEFT: "L", RoadOption.RIGHT: "R", RoadOption.STRAIGHT: "S"}

# Bright daytime conditions (checked by rendering: mean pixel value 107-125 after auto-exposure).
WEATHERS = [
    {"name": "ClearNoon", "base": "ClearNoon"},
    {"name": "CloudyNoon", "base": "CloudyNoon"},
    {"name": "WetNoon", "base": "WetNoon"},
    {"name": "SoftRainNoon", "base": "SoftRainNoon"},
    {"name": "MidRainyNoon", "base": "MidRainyNoon"},
    {"name": "ClearAfternoon", "base": "ClearNoon", "overrides": {"sun_altitude_angle": 30.0, "sun_azimuth_angle": 250.0}},
    {"name": "MorningPartlyCloudy", "base": "CloudyNoon",
     "overrides": {"sun_altitude_angle": 25.0, "sun_azimuth_angle": 90.0, "cloudiness": 35.0}},
]
LANE_CHANGE = (RoadOption.CHANGELANELEFT, RoadOption.CHANGELANERIGHT)


def trace_route(grp, origin, destination):
    """grp.trace_route with the planner's turn-decision state reset first. CARLA's
    GlobalRoutePlanner keeps _previous_decision / _intersection_end_node across calls, so the
    first junction of a route could inherit the previous route's last decision (a route
    starting 8 m before a left turn was labelled straight)."""
    grp._previous_decision = RoadOption.VOID
    grp._intersection_end_node = -1
    return grp.trace_route(origin, destination)


def describe(route):
    """Length, maneuver string (one letter per junction: L/R/S), junction ids, and distance to the first junction."""
    pts = np.array([[wp.transform.location.x, wp.transform.location.y] for wp, _ in route])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(seg)]
    maneuvers, junctions, first_junction = [], [], None
    prev = None
    for i, (wp, opt) in enumerate(route):
        if opt in TURN and opt != prev:
            maneuvers.append(TURN[opt])
            j = wp.get_junction()
            junctions.append(j.id if j is not None else -1)
            if first_junction is None:
                first_junction = cum[i]
        prev = opt
    return {
        "length_m": float(cum[-1]), "maneuvers": "".join(maneuvers), "junction_ids": junctions,
        "lead_in_m": float(first_junction if first_junction is not None else cum[-1]),
        "lane_change": any(opt in LANE_CHANGE for _, opt in route),
        "cells": {(int(x // 10), int(y // 10)) for x, y in pts},   # 10 m grid cells covered
    }


def category(m):
    if not m or set(m) == {"S"}:
        return "straight" if m else None
    turns = m.replace("S", "")
    if turns == "L":
        return "left"
    if turns == "R":
        return "right"
    if len(turns) == 2:
        return "two_turns"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--town", default="Town10HD_Opt")
    ap.add_argument("--min-len", type=float, default=150)
    ap.add_argument("--max-len", type=float, default=250)
    ap.add_argument("--lead-in", type=float, default=20.0)
    ap.add_argument("--quota", default="straight=8,left=6,right=6")
    ap.add_argument("--max-overlap", type=float, default=0.35,
                    help="max share of a route's 10 m cells already covered by chosen routes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="carla_eval/routes/town10_curated.json")
    args = ap.parse_args()
    quota = {k: int(v) for k, v in (kv.split("=") for kv in args.quota.split(","))}

    client = carla.Client(args.host, args.port)
    client.set_timeout(120.0)
    world = client.get_world()
    if args.town not in world.get_map().name:
        world = client.load_world(args.town)
    cmap = world.get_map()
    grp = GlobalRoutePlanner(cmap, 2.0)
    sps = cmap.get_spawn_points()

    cands = []
    for a, sa in enumerate(sps):
        if a % 20 == 0:
            print(f"  tracing from spawn point {a}/{len(sps)}, {len(cands)} candidates so far", flush=True)
        wa = cmap.get_waypoint(sa.location)
        if wa is None or wa.is_junction or wa.lane_type != carla.LaneType.Driving:
            continue
        for b, sb in enumerate(sps):
            d = sa.location.distance(sb.location)
            if a == b or d < 0.3 * args.min_len or d > args.max_len:
                continue
            route = trace_route(grp, sa.location, sb.location)
            if len(route) < 10:
                continue
            info = describe(route)
            cat = category(info["maneuvers"])
            if (cat is None or info["lane_change"] or info["lead_in_m"] < args.lead_in
                    or not args.min_len <= info["length_m"] <= args.max_len):
                continue
            # The trace must start on the spawn point's own lane, not snap to a neighbour.
            if route[0][0].transform.location.distance(sa.location) > 2.0:
                continue
            cands.append({"start_idx": a, "end_idx": b, "category": cat, **info})
    print(f"{len(cands)} candidate routes;", {c: sum(x["category"] == c for x in cands) for c in quota})

    rng = random.Random(args.seed)
    rng.shuffle(cands)
    chosen, covered, used_starts, used_junctions = [], set(), set(), set()
    for cat, n in quota.items():
        pool = [c for c in cands if c["category"] == cat]
        for _ in range(n):
            def score(c):
                overlap = len(c["cells"] & covered) / len(c["cells"])
                new_junctions = len(set(c["junction_ids"]) - used_junctions)
                return (overlap > args.max_overlap, -new_junctions, overlap)
            pool = [c for c in pool if c["start_idx"] not in used_starts]
            if not pool:
                print(f"warning: ran out of {cat} candidates")
                break
            best = min(pool, key=score)
            chosen.append(best)
            covered |= best["cells"]
            used_starts.add(best["start_idx"])
            used_junctions |= set(best["junction_ids"])
            pool.remove(best)

    routes = []
    for i, c in enumerate(chosen):
        weather = WEATHERS[i % len(WEATHERS)]   # chosen is grouped by category, so each category gets a mix
        sa, sb = sps[c["start_idx"]], sps[c["end_idx"]]
        routes.append({
            "id": i, "town": args.town, "category": c["category"], "maneuvers": c["maneuvers"],
            "length_m": round(c["length_m"], 1), "lead_in_m": round(c["lead_in_m"], 1),
            "junction_ids": c["junction_ids"],
            "start": {"x": sa.location.x, "y": sa.location.y, "z": sa.location.z, "yaw": sa.rotation.yaw},
            "end": {"x": sb.location.x, "y": sb.location.y, "z": sb.location.z},
            "spawn_idx": [c["start_idx"], c["end_idx"]], "weather": weather,
        })
        print(f"  {i:2d} {c['category']:9s} {c['maneuvers']:5s} {c['length_m']:5.0f} m  lead-in {c['lead_in_m']:4.0f} m  "
              f"junctions {c['junction_ids']}  {weather['name']}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"town": args.town, "routes": routes, "weathers": WEATHERS,
                                          "criteria": {k: v for k, v in vars(args).items() if k != "out"}}, indent=1))
    print(f"wrote {len(routes)} routes to {args.out}; {len(covered)} distinct 10 m cells covered")


if __name__ == "__main__":
    main()
