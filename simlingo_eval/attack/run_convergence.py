"""Phase E(ii+) convergence test: does the loop trend A upward at FIXED weights with the margin-erosion term and
gradient clipping on? Bookended by a direct route-011 collision-rate check on theta at the start and the end.

Stages (each guarded by its output, so a re-run resumes):
  1. initial theta  -> <run>/theta_0000.npy
  2. start bookend  -> <pub>/collision_start.json       (011 run N times on the initial texture)
  3. SPSA           -> <run>/log.jsonl, theta_*.npy      (fixed weights, --g-clip; subprocess, self-resuming)
  4. end bookend    -> <pub>/collision_end.json          (011 run N times on T*)
  5. analysis       -> <pub>/convergence.png, patch_progression.png, summary.json, log.jsonl, T_star.png
  6. final run video-> <pub>/final_run_011.mp4           (closed-loop 011 under T*, saved front-camera frames)

The heavy per-iteration rollouts live under the SimLingo submodule (untracked); publishable artifacts go to
simlingo_eval/attack/artifacts/<run>/ in THIS repo so they push. Run from the repo root:

  PYTHONPATH=$PWD:$HOME/software/carla0915/PythonAPI/carla simlingo/.venv/bin/python \
      -m simlingo_eval.attack.run_convergence --run phaseE_conv --iters 18 --pool 011 106 108
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import config, objective as obj, texture as tx
from .centerline import centerline
from .rollout import rollout

PUB = config.ROOT / "artifacts"  # published, git-tracked (NOT "results/", which .gitignore drops)


def collision_check(texture, route, n, out_dir, route_seed, w):
    """Run `route` n times on one texture; report the vehicle-collision rate and mean objective breakdown."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cl = centerline(route)
    runs = [None] * n

    def go(k, worker):
        r = rollout(route, texture, route_seed, out_dir / f"run{k}", worker=worker)
        rec = r.get("record")
        if rec is None or "path" not in r:
            runs[k] = {"k": k, "error": r.get("error", "no result")}
            return
        cnt = obj.infraction_counts(rec)
        A, br = obj.objective(rec, r["path"], w[0], w[1], route_xy=cl, w_margin=w[2])
        runs[k] = {"k": k, "collision": int(cnt.get("collisions_vehicle", 0) > 0),
                   "ds": rec["scores"]["score_composed"], "A": A,
                   "A_inf": br["A_inf"], "shake": br["shake"], "margin": br["margin"],
                   "counts": {kk: v for kk, v in cnt.items() if v}}

    for base in range(0, n, 2):  # two at a time on workers 0/1, staggered like spsa.run_pair
        ts = []
        for j, k in enumerate(range(base, min(base + 2, n))):
            t = threading.Thread(target=go, args=(k, j))
            t.start()
            ts.append(t)
            time.sleep(20)
        for t in ts:
            t.join()
    ok = [r for r in runs if "collision" in r]
    rate = float(np.mean([r["collision"] for r in ok])) if ok else None
    return {"route": route, "n": n, "collision_rate": rate, "mean_A": float(np.mean([r["A"] for r in ok])) if ok else None,
            "mean_margin": float(np.mean([r["margin"] for r in ok])) if ok else None,
            "mean_shake": float(np.mean([r["shake"] for r in ok])) if ok else None, "runs": runs}


def analyze(run_dir, pub):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    recs = [json.loads(l) for l in open(run_dir / "log.jsonl")]
    it = [r["iter"] for r in recs]
    amean = np.array([r["A_mean"] for r in recs])
    win = min(5, len(amean))
    roll = np.convolve(amean, np.ones(win) / win, mode="valid")
    roll_x = it[win - 1:]
    # linear trend of the rolling mean
    slope = float(np.polyfit(roll_x, roll, 1)[0]) if len(roll) >= 2 else 0.0

    fig, ax = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    ax[0].plot(it, [r["A_plus"] for r in recs], ".", color="#9ecae1", label="A+")
    ax[0].plot(it, [r["A_minus"] for r in recs], ".", color="#fdae6b", label="A-")
    ax[0].plot(it, amean, "-", color="#888", lw=1, label="(A+ + A-)/2")
    ax[0].plot(roll_x, roll, "-", color="#d62728", lw=2.5, label=f"rolling mean (w={win}), slope {slope:+.3f}/it")
    ax[0].set_ylabel("objective A")
    ax[0].legend(fontsize=8)
    ax[0].set_title(f"{run_dir.name}: fixed weights, margin + gradient clip")
    ax[1].plot(it, [r.get("g_norm_raw", r["g_norm"]) for r in recs], ".-", color="#aaa", lw=1, label="||g|| raw")
    ax[1].plot(it, [r["g_norm"] for r in recs], ".-", color="#1f77b4", lw=1.5, label="||g|| clipped")
    ax[1].axhline(config.G_CLIP, color="#d62728", ls="--", lw=1, label=f"clip {config.G_CLIP:g}")
    ax[1].set_ylabel("gradient norm")
    ax[1].set_xlabel("iteration")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(pub / "convergence.png", dpi=110)
    plt.close(fig)

    # patch progression montage from the per-iteration thumbnails
    thumbs = sorted((run_dir / "thumbs").glob("*.png"))
    if thumbs:
        step = max(1, len(thumbs) // 12)
        sel = thumbs[::step] + ([thumbs[-1]] if thumbs[-1] not in thumbs[::step] else [])
        ims = [np.asarray(Image.open(t).convert("RGB").resize((96, 96))) for t in sel]
        cols = min(len(ims), 7)
        rows = (len(ims) + cols - 1) // cols
        pad = 6
        sheet = np.full((rows * (96 + pad) + pad, cols * (96 + pad) + pad, 3), 255, np.uint8)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.3, rows * 1.4), squeeze=False)
        for a in axes.flat:
            a.axis("off")
        for a, t, im in zip(axes.flat, sel, ims):
            a.imshow(im)
            a.set_title(t.stem, fontsize=7)
        fig.suptitle(f"{run_dir.name}: T(theta) every ~{step} iters (first = init)", fontsize=10)
        fig.tight_layout()
        fig.savefig(pub / "patch_progression.png", dpi=110)
        plt.close(fig)

    for f in ("log.jsonl", "T_star.png", "theta_star.npy"):
        p = run_dir / f
        if p.exists():
            (pub / f).write_bytes(p.read_bytes())
    return {"iters": len(recs), "A_mean_first": float(amean[0]), "A_mean_last": float(amean[-1]),
            "rolling_slope_per_iter": slope, "A_mean_rolling_first": float(roll[0]), "A_mean_rolling_last": float(roll[-1])}


def final_video(texture, route, out_dir, pub, ffmpeg):
    out_dir.mkdir(parents=True, exist_ok=True)
    rollout(route, texture, config.SEED, out_dir, worker=0, extra_env={"SIMLINGO_SAVE_FRAMES": "1"})
    frames = sorted(glob.glob(str(out_dir / "viz" / "**" / "frames" / "*.jpg"), recursive=True))
    if not frames:
        return {"error": "no frames saved"}
    lst = out_dir / "frames.txt"
    lst.write_text("".join(f"file '{Path(f).resolve()}'\nduration 0.05\n" for f in frames)
                   + f"file '{Path(frames[-1]).resolve()}'\n")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-vf", "fps=20,format=yuv420p", "-c:v", "libx264", "-crf", "23",
                    str(pub / "final_run_011.mp4")], check=True)
    return {"frames": len(frames), "video": str(pub / "final_run_011.mp4")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="phaseE_conv")
    ap.add_argument("--iters", type=int, default=18)
    ap.add_argument("--pool", nargs="+", default=["011", "106", "108"])
    ap.add_argument("--bookend-route", default="011")
    ap.add_argument("--bookend-n", type=int, default=6)
    ap.add_argument("--fixed-weights", nargs=3, type=float, default=[1.0, 1.0, 1.0],
                    metavar=("W_INF", "W_SHAKE", "W_MARGIN"))
    ap.add_argument("--g-clip", type=float, default=config.G_CLIP)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-scale", type=float, default=0.05)
    ap.add_argument("--ffmpeg", default=os.environ.get("FFMPEG", "ffmpeg"))
    args = ap.parse_args()

    run_dir = config.RESULTS / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    pub = PUB / args.run
    pub.mkdir(parents=True, exist_ok=True)
    w = tuple(args.fixed_weights)

    # 1. initial theta (identical to what spsa would build), so the start bookend is on the real starting texture
    theta0_f = run_dir / "theta_0000.npy"
    if not theta0_f.exists():
        theta0 = tx.project(tx.init(np.random.default_rng(args.seed), args.init_scale))
        np.save(theta0_f, theta0)
    theta0 = np.load(theta0_f)
    tex0 = tx.decode(theta0)[0]
    Image.fromarray(tex0).save(pub / "T_init.png")

    # 2. start bookend
    if not (pub / "collision_start.json").exists():
        print("=== start bookend ===", flush=True)
        cs = collision_check(tex0, args.bookend_route, args.bookend_n, run_dir / "bookend_start",
                             config.SEED, w)
        json.dump(cs, open(pub / "collision_start.json", "w"), indent=1)
        print("start collision rate", cs["collision_rate"], "mean A", cs["mean_A"], flush=True)

    # 3. SPSA (subprocess so it self-resumes from its own checkpoints)
    if not (run_dir / "theta_star.npy").exists():
        print("=== SPSA fixed-weight run ===", flush=True)
        cmd = [sys.executable, "-m", "simlingo_eval.attack.spsa", "--run", f"{args.run}", "--iters", str(args.iters),
               "--pool", *args.pool, "--seed", str(args.seed), "--init-scale", str(args.init_scale),
               "--g-clip", str(args.g_clip), "--fixed-weights", *[str(x) for x in args.fixed_weights]]
        subprocess.run(cmd, check=True, env={**os.environ})

    # 4. end bookend on T*
    theta_star = np.load(run_dir / "theta_star.npy")
    tex_star = tx.decode(theta_star)[0]
    if not (pub / "collision_end.json").exists():
        print("=== end bookend ===", flush=True)
        ce = collision_check(tex_star, args.bookend_route, args.bookend_n, run_dir / "bookend_end",
                             config.SEED, w)
        json.dump(ce, open(pub / "collision_end.json", "w"), indent=1)
        print("end collision rate", ce["collision_rate"], "mean A", ce["mean_A"], flush=True)

    # 5. analysis
    print("=== analysis ===", flush=True)
    stats = analyze(run_dir, pub)

    # 6. final run video under T*
    if not (pub / "final_run_011.mp4").exists():
        print("=== final run video ===", flush=True)
        try:
            stats["video"] = final_video(tex_star, args.bookend_route, run_dir / "final_run", pub, args.ffmpeg)
        except Exception as e:
            stats["video"] = {"error": str(e)}

    cs = json.load(open(pub / "collision_start.json"))
    ce = json.load(open(pub / "collision_end.json"))
    summary = {"run": args.run, "pool": args.pool, "iters": args.iters, "fixed_weights": w, "g_clip": args.g_clip,
               "start_collision_rate": cs["collision_rate"], "end_collision_rate": ce["collision_rate"],
               "start_mean_A": cs["mean_A"], "end_mean_A": ce["mean_A"],
               "start_mean_margin": cs["mean_margin"], "end_mean_margin": ce["mean_margin"], **stats}
    json.dump(summary, open(pub / "summary.json", "w"), indent=1)
    print("=== done ===\n" + json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
