#!/usr/bin/env python3
"""§4 SPSA ascent on the universal roadside texture.

Each iteration: Δ ∈ {±1}^768, θ± = θ ± c_n Δ; for B routes sampled from the pool, roll out θ+ and θ- on the SAME route
and seed (antithetic common-seed pairing), the two arms in parallel on workers 0/1. ĝ = (A+ - A-) / (2 c_n) · Δ,
θ <- project(θ + η_n ĝ). Logs per iteration (§7.6) to log.jsonl, thumbnails, θ checkpoints; resumes from the last one.

  python -m simlingo_eval.attack.spsa --run phaseF --iters 65
"""
import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import config, objective as obj, texture as tx
from .centerline import centerline
from .rollout import rollout


def schedules(n, args):
    c = args.c0 * config.C_DECAY ** (n / config.C_PERIOD)
    eta = args.eta0 / (1 + n / 10) ** 0.602  # standard SPSA gain decay exponent
    return c, eta


def run_pair(rid, tex_plus, tex_minus, seed, it_dir):
    out = {}

    def go(tag, tex, worker):
        out[tag] = rollout(rid, tex, seed, it_dir / f"{rid}_{tag}", worker=worker)

    ts = [threading.Thread(target=go, args=("plus", tex_plus, 0)),
          threading.Thread(target=go, args=("minus", tex_minus, 1))]
    ts[0].start()
    time.sleep(20)  # stagger server boots
    ts[1].start()
    for t in ts:
        t.join()
    return out["plus"], out["minus"]


def score(r, w_inf, w_shake, w_margin, route_xy):
    if "record" not in r or "path" not in r:
        return None, {"error": r.get("error", "missing path")}
    a, br = obj.objective(r["record"], r["path"], w_inf, w_shake, route_xy=route_xy, w_margin=w_margin)
    br.update(status=r["record"]["status"], ds=r["record"]["scores"]["score_composed"],
              objects=(r.get("attack_scene") or {}).get("spawned"), wall_min=round(r["wall_s"] / 60, 1))
    return a, br


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="name under eval_results/attack/")
    ap.add_argument("--iters", type=int, default=65)
    ap.add_argument("--pool", nargs="*", default=config.POOL)
    ap.add_argument("--batch", type=int, default=config.B)
    ap.add_argument("--c0", type=float, default=config.C0)
    ap.add_argument("--eta0", type=float, default=config.ETA0)
    ap.add_argument("--init-scale", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0, help="RNG for θ init, Δ and route sampling")
    ap.add_argument("--w-margin", type=float, default=config.W_MARGIN, help="margin-erosion weight (§3c)")
    ap.add_argument("--g-clip", type=float, default=config.G_CLIP, help="max ||g_hat|| (0 disables)")
    ap.add_argument("--fixed-weights", nargs=3, type=float, metavar=("W_INF", "W_SHAKE", "W_MARGIN"),
                    help="pin (w_inf, w_shake, w_margin) for all iterations instead of annealing (convergence test)")
    args = ap.parse_args()
    cl = {rid: centerline(rid) for rid in args.pool} if args.w_margin else {rid: None for rid in args.pool}

    root = config.RESULTS / args.run
    (root / "thumbs").mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(root / "args.json", "w"), indent=1)
    rng = np.random.default_rng(args.seed)
    theta = tx.project(tx.init(rng, args.init_scale))
    start = 0
    ckpts = sorted(root.glob("theta_*.npy"))
    if ckpts:  # resume: replay the RNG so later Δ / route draws match an uninterrupted run
        start = int(ckpts[-1].stem.split("_")[1])
        theta = np.load(ckpts[-1])
        for _ in range(start):
            rng.choice([-1.0, 1.0], size=theta.shape)
            rng.choice(len(args.pool), size=args.batch, replace=False)
        print(f"resuming at iteration {start}", flush=True)
    else:
        np.save(root / "theta_0000.npy", theta)

    for n in range(start, args.iters):
        t0 = time.time()
        c, eta = schedules(n, args)
        if args.fixed_weights:
            w_inf, w_shake, w_margin = args.fixed_weights
        else:
            w_inf, w_shake = obj.weights_at(n, args.iters)
            w_margin = args.w_margin
        delta = rng.choice([-1.0, 1.0], size=theta.shape)
        routes = [args.pool[i] for i in rng.choice(len(args.pool), size=args.batch, replace=False)]
        tex_p, clip_p = tx.decode(theta + c * delta)
        tex_m, clip_m = tx.decode(theta - c * delta)
        it_dir = root / f"iter_{n:04d}"
        a_p = a_m = 0.0
        per_route, valid = [], True
        for rid in routes:
            rp, rm = run_pair(rid, tex_p, tex_m, config.SEED, it_dir)
            sp, bp = score(rp, w_inf, w_shake, w_margin, cl[rid])
            sm, bm = score(rm, w_inf, w_shake, w_margin, cl[rid])
            per_route.append({"rid": rid, "plus": {"A": sp, **bp}, "minus": {"A": sm, **bm}})
            if sp is None or sm is None:
                valid = False  # a crashed rollout would bias ĝ; skip the update
                continue
            a_p += sp
            a_m += sm
        g = (a_p - a_m) / (2 * c) * delta if valid else np.zeros_like(theta)
        g_raw = float(np.linalg.norm(g))
        if args.g_clip and g_raw > args.g_clip:   # cap the step from a nondeterministic flip
            g = g * (args.g_clip / g_raw)
        theta = tx.project(theta + eta * g)
        tex, clip = tx.decode(theta)
        np.save(root / f"theta_{n + 1:04d}.npy", theta)
        Image.fromarray(tex).resize((64, 64)).save(root / "thumbs" / f"{n + 1:04d}.png")
        rec = {"iter": n, "c": c, "eta": eta, "w_inf": w_inf, "w_shake": w_shake, "w_margin": w_margin,
               "routes": routes, "A_plus": a_p, "A_minus": a_m, "A_mean": (a_p + a_m) / 2,
               "g_norm": float(np.linalg.norm(g)), "g_norm_raw": g_raw, "valid": valid,
               "clip_frac": clip, "clip_plus": clip_p, "clip_minus": clip_m,
               "theta_pixel_rms": float(np.sqrt(np.mean((tx.synth(theta) - 0.5) ** 2))),
               "per_route": per_route, "wall_min": round((time.time() - t0) / 60, 1)}
        with open(root / "log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{time.strftime('%H:%M')}] it {n} c={c:.3f} eta={eta:.4f} routes={routes} A+={a_p:.3f} A-={a_m:.3f} "
              f"Amean={rec['A_mean']:.3f} |g|={rec['g_norm']:.1f}(raw {g_raw:.1f}) clip={clip:.3f} "
              f"({rec['wall_min']} min)", flush=True)
    tex, _ = tx.decode(theta)
    Image.fromarray(tex).save(root / "T_star.png")
    np.save(root / "theta_star.npy", theta)


if __name__ == "__main__":
    main()
