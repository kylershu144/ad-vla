#!/usr/bin/env python3
"""Phase A spot-check, Phase D determinism gate, Phase E(i) visibility gate.

  python -m simlingo_eval.attack.gates determinism --routes 011 040     # same (route, texture, seed) twice
  python -m simlingo_eval.attack.gates baseline --routes 011 040        # no objects, twice (spot-check + noise floor)
  python -m simlingo_eval.attack.gates visibility --routes 011 040      # grey vs strong random texture
Each pair runs its two rollouts in parallel on workers 0 and 1 (separate CARLA servers).
"""
import argparse
import json
import time

import numpy as np

from . import config, objective as obj, texture as tx
from .spsa import run_pair


def traj_diff(p, q):
    n = min(len(p), len(q))
    d = np.linalg.norm(p[:n] - q[:n], axis=1)
    return {"ticks": [len(p), len(q)], "max_m": float(d.max()), "mean_m": float(d.mean()),
            "first_tick_over_5cm": int(np.argmax(d > 0.05)) if (d > 0.05).any() else None,
            "final_m": float(np.linalg.norm(p[-1] - q[-1]))}


def summarize(r):
    if "record" not in r:
        return {"error": r.get("error")}
    a, br = obj.objective(r["record"], r["path"], 1.0, 1.0)
    return {"A(w=1,1)": round(a, 4), "status": r["record"]["status"], "ds": r["record"]["scores"]["score_composed"],
            "shake": round(br["shake"], 5), "counts": br["counts"],
            "objects": (r.get("attack_scene") or {}).get("spawned"),
            "textured": (r.get("attack_scene") or {}).get("textured"), "sim_s": r["record"]["meta"]["duration_game"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gate", choices=["baseline", "determinism", "visibility"])
    ap.add_argument("--routes", nargs="+", default=["011", "040"])
    ap.add_argument("--strong-rms", type=float, default=0.3)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    root = config.RESULTS / f"gate_{args.gate}{args.tag}"
    rng = np.random.default_rng(123)
    strong, clip = tx.decode(tx.project(rng.normal(0, args.strong_rms, (3, config.K, config.K))))
    grey, _ = tx.decode(np.zeros((3, config.K, config.K)))
    arms = {"baseline": ("none", "none"), "determinism": (strong, strong), "visibility": (grey, strong)}[args.gate]
    report = {"gate": args.gate, "strong_texture_clip_frac": clip, "routes": {}}
    for rid in args.routes:
        t = time.time()
        a, b = run_pair(rid, arms[0], arms[1], config.SEED, root)
        entry = {"arm0": summarize(a), "arm1": summarize(b), "wall_min": round((time.time() - t) / 60, 1)}
        if "path" in a and "path" in b:
            entry["trajectory"] = traj_diff(a["path"], b["path"])
        report["routes"][rid] = entry
        print(json.dumps({rid: entry}, indent=1), flush=True)
    json.dump(report, open(root / "report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
