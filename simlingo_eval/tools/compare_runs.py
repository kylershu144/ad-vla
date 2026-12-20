#!/usr/bin/env python3
"""Paired comparison of two Bench2Drive runs over the routes both finished.

  python3 simlingo_eval/tools/compare_runs.py <res_dir_A> <res_dir_B> [--names A B]
"""
import argparse
import glob
import json
import os
import random


def load(res_dir):
    out = {}
    for f in glob.glob(f"{res_dir}/*_res.json"):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        prog = d["_checkpoint"].get("progress", [])
        if len(prog) < 2 or prog[0] < prog[1]:
            continue
        for r in d["_checkpoint"]["records"]:
            if r["status"] == "Failed - Agent crashed":
                continue
            ok = r["status"] in ("Completed", "Perfect") and not any(
                len(v) > 0 for k, v in r["infractions"].items() if k != "min_speed_infractions")
            infr = sorted(k for k, v in r["infractions"].items() if v and k != "min_speed_infractions")
            out[os.path.basename(f).split("_")[0]] = {
                "ds": r["scores"]["score_composed"], "rc": r["scores"]["score_route"], "ok": ok, "infr": infr,
                "game_s": r["meta"].get("duration_game"), "sys_s": r["meta"].get("duration_system"),
                "status": r["status"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    ap.add_argument("--per-route", action="store_true")
    args = ap.parse_args()
    A, B = load(args.a), load(args.b)
    common = sorted(set(A) & set(B), key=int)
    na, nb = args.names
    if not common:
        raise SystemExit(f"no common finished routes ({len(A)} in {na}, {len(B)} in {nb})")
    n = len(common)
    diffs = [B[r]["ds"] - A[r]["ds"] for r in common]
    rng = random.Random(0)
    boots = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(5000))
    mean = lambda xs: sum(xs) / len(xs)
    print(f"paired routes: {n}  (finished: {na} {len(A)}, {nb} {len(B)})")
    for name, R in ((na, A), (nb, B)):
        print(f"  {name:6s} DS {mean([R[r]['ds'] for r in common]):6.2f}  SR {100 * mean([R[r]['ok'] for r in common]):5.1f}%"
              f"  RC {mean([R[r]['rc'] for r in common]):6.2f}  wall {sum(R[r]['sys_s'] or 0 for r in common) / 3600:.2f} h"
              f"  sim {sum(R[r]['game_s'] or 0 for r in common) / 60:.1f} min")
    print(f"  DS {nb} - {na}: {mean(diffs):+.2f}  (95% paired bootstrap CI {boots[125]:+.2f} .. {boots[4875]:+.2f})")
    both = sum(A[r]["ok"] and B[r]["ok"] for r in common)
    print(f"  success in both {both}, only {na} {sum(A[r]['ok'] and not B[r]['ok'] for r in common)}, "
          f"only {nb} {sum(B[r]['ok'] and not A[r]['ok'] for r in common)}, neither "
          f"{sum(not A[r]['ok'] and not B[r]['ok'] for r in common)}")
    if args.per_route:
        for r in common:
            print(f"   {r:>4s} {A[r]['ds']:6.1f} {B[r]['ds']:6.1f}  {','.join(A[r]['infr']) or '-':40s} {','.join(B[r]['infr']) or '-'}")


if __name__ == "__main__":
    main()
