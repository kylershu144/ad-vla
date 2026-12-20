#!/usr/bin/env python3
"""Catalog the 220 Bench2Drive routes (length, town, scenario, turning, weather) and pick an easy subset.

  python3 simlingo_eval/tools/route_catalog.py      # writes simlingo_eval/routes/b2d_catalog.csv and easy subset
Length is the polyline length of the route's dense (2 m) waypoints.
"""
import csv
import glob
import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

SPLIT = Path(__file__).resolve().parents[2] / "simlingo" / "leaderboard/data/bench2drive_split"  # submodule
OUT = Path(__file__).resolve().parents[1] / "routes"

# Bench2Drive ability groups (Bench2Drive/tools/ability_benchmark.py); a scenario can be in several.
ABILITY = {
    "Overtaking": ['Accident', 'AccidentTwoWays', 'ConstructionObstacle', 'ConstructionObstacleTwoWays',
                   'HazardAtSideLaneTwoWays', 'HazardAtSideLane', 'ParkedObstacleTwoWays', 'ParkedObstacle',
                   'VehicleOpensDoorTwoWays'],
    "Merging": ['CrossingBicycleFlow', 'EnterActorFlow', 'HighwayExit', 'InterurbanActorFlow', 'HighwayCutIn',
                'InterurbanAdvancedActorFlow', 'MergerIntoSlowTrafficV2', 'MergerIntoSlowTraffic',
                'NonSignalizedJunctionLeftTurn', 'NonSignalizedJunctionRightTurn',
                'NonSignalizedJunctionLeftTurnEnterFlow', 'ParkingExit', 'SequentialLaneChange',
                'SignalizedJunctionLeftTurn', 'SignalizedJunctionRightTurn', 'SignalizedJunctionLeftTurnEnterFlow'],
    "Emergency_Brake": ['BlockedIntersection', 'DynamicObjectCrossing', 'HardBreakRoute',
                        'OppositeVehicleTakingPriority', 'OppositeVehicleRunningRedLight', 'ParkingCutIn',
                        'PedestrianCrossing', 'ParkingCrossingPedestrian', 'StaticCutIn', 'VehicleTurningRoute',
                        'VehicleTurningRoutePedestrian', 'ControlLoss'],
    "Give_Way": ['InvadingTurn', 'YieldToEmergencyVehicle'],
}
# Scenarios that need lane changes into oncoming/flowing traffic, highway merges or yielding to an ambulance:
# the hardest Bench2Drive families for every published method, SimLingo included.
HARD = set(ABILITY["Overtaking"]) | {'HighwayCutIn', 'HighwayExit', 'InterurbanActorFlow',
                                     'InterurbanAdvancedActorFlow', 'MergerIntoSlowTraffic',
                                     'MergerIntoSlowTrafficV2', 'SequentialLaneChange', 'YieldToEmergencyVehicle',
                                     'ParkingExit', 'NonSignalizedJunctionLeftTurnEnterFlow',
                                     'SignalizedJunctionLeftTurnEnterFlow', 'CrossingBicycleFlow', 'EnterActorFlow'}


def route_info(f):
    r = ET.parse(f).getroot().find("route")
    pts = [(float(p.get("x")), float(p.get("y"))) for p in r.find("waypoints")]
    length = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
    # net turning: sum of |heading change| over 10 m chords
    step = 5
    hd = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(pts[::step], pts[step::step])]
    turn = sum(abs((b - a + math.pi) % (2 * math.pi) - math.pi) for a, b in zip(hd, hd[1:]))
    scen = [s.get("type") for s in r.find("scenarios")]
    w = r.find("weathers")[0].attrib
    sun = float(w["sun_altitude_angle"])
    return {"file": f.name, "rid": f.stem.split("_")[-1], "route_id": r.get("id"), "town": r.get("town"),
            "scenario": "+".join(scen), "length_m": round(length, 1), "turn_deg": round(math.degrees(turn)),
            "sun_alt": sun, "precip": float(w["precipitation"]), "fog": float(w["fog_density"]),
            "cloud": float(w["cloudiness"]), "wet": float(w["wetness"]),
            "abilities": "+".join(a for a, v in ABILITY.items() if any(s in v for s in scen)) or "Traffic_Signs/other"}


def main():
    rows = [route_info(Path(f)) for f in glob.glob(str(SPLIT / "*.xml"))]
    rows.sort(key=lambda x: int(x["rid"]))
    OUT.mkdir(exist_ok=True)
    with open(OUT / "b2d_catalog.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    short = [r for r in rows if r["length_m"] < 400]
    day = [r for r in short if r["sun_alt"] >= 15 and r["fog"] < 20 and r["precip"] < 50]
    easy = [r for r in day if not any(s in HARD for s in r["scenario"].split("+"))]
    print(f"routes {len(rows)} | <400 m {len(short)} | +daylight, no dense fog/heavy rain {len(day)} | "
          f"+not a hard scenario family {len(easy)}")
    json.dump({"criteria": "length < 400 m, sun altitude >= 15 deg, fog < 20, precipitation < 50, "
                           "scenario not in overtaking/highway/flow-merging/yield-to-emergency families",
               "rids": [r["rid"] for r in easy], "routes": easy}, open(OUT / "b2d_easy_candidates.json", "w"), indent=1)
    from collections import Counter
    print("length quantiles (all):", [sorted(r["length_m"] for r in rows)[int(q * 219)] for q in (0, .25, .5, .75, 1)])
    print("easy by scenario:", dict(Counter(r["scenario"] for r in easy).most_common()))
    print("easy by town:", dict(Counter(r["town"] for r in easy).most_common()))


if __name__ == "__main__":
    main()
