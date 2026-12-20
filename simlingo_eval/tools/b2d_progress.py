#!/usr/bin/env python3
"""Partial / final Bench2Drive Driving Score and Success Rate over finished routes.

Uses the same rules as Bench2Drive/tools/merge_route_json.py: DS = mean score_composed; success = status Completed or
Perfect with no infractions other than min_speed_infractions; 'Failed - Agent crashed' records are excluded.

  python3 simlingo_eval/tools/b2d_progress.py [res_dir]
"""
import glob
import json
import math
import os
import sys
from collections import Counter, defaultdict

res_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "simlingo/eval_results/Bench2Drive/simlingo/bench2drive/1/res")
recs, statuses, infr = [], Counter(), Counter()
for f in sorted(glob.glob(f"{res_dir}/*_res.json")):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    prog = d["_checkpoint"].get("progress", [])
    if len(prog) < 2 or prog[0] < prog[1]:
        continue  # still running
    for r in d["_checkpoint"]["records"]:
        statuses[r["status"]] += 1
        if r["status"] == "Failed - Agent crashed":
            continue
        ok = r["status"] in ("Completed", "Perfect") and not any(
            len(v) > 0 for k, v in r["infractions"].items() if k != "min_speed_infractions")
        for k, v in r["infractions"].items():
            if v:
                infr[k] += 1
        town = r.get("town_name") or r["route_id"].split("_")[2]
        recs.append((r["route_id"], r["scores"]["score_composed"], r["scores"]["score_route"], ok, town))

n = len(recs)
if not n:
    sys.exit("no finished routes yet")
ds = [x[1] for x in recs]
mean = sum(ds) / n
sd = math.sqrt(sum((x - mean) ** 2 for x in ds) / max(n - 1, 1))
print(f"finished routes: {n}/220   statuses: {dict(statuses)}")
print(f"Driving Score {mean:.2f}  (±{1.96 * sd / math.sqrt(n):.1f} 95% CI over routes)   "
      f"Success Rate {100 * sum(x[3] for x in recs) / n:.2f}%   Route Completion {sum(x[2] for x in recs) / n:.2f}")
print("routes with each infraction:", dict(infr.most_common()))
by_town = defaultdict(list)
for x in recs:
    by_town[x[4]].append(x)
print("by town: " + ", ".join(f"{t} {sum(y[1] for y in v) / len(v):.0f} (n={len(v)})" for t, v in sorted(by_town.items())))
