"""E2 (idea 1): upper bound on how far roadside-board pixels can move SimLingo's steering, by overfitting one route.

Objective: E1's leftward heading change of the route head at the controller lookahead (e1_route), coverage-weighted
over ALL calibrated frames of one route (train = eval: an upper bound by design). A ladder relaxes one limit per rung:

  a  dct16           universal DCT K=16 texture, gamut-projected        (Method 2b parametrization, one route)
  b  pix32/64/128    universal pixel texture, clamped to [0,1]           (capacity / parametrization; idea 4)
  c  pix128_free     universal pixel texture, NO [0,1] limit on texels   (the camera image is still clipped to [0,1])
  d  perframe_free   a separate unbounded 128x128 texture per frame      (max any board pixels can do on this route)

Pixel textures are sampled by the calibrated UV gather at their own resolution (bilinear), exactly like the 128x128
DCT synthesis is. Logged per iteration: objective, wall time, theta size; at the end: iterations / seconds to reach
50 % and 90 % of the final objective. Caveat: fidelity of the composite vs a real CARLA render has only been checked
for smooth (DCT) textures, so rungs b-d are an optimistic bound until a C4 check is rerun on their textures.

  PYTHONPATH=$PWD:$HOME/software/carla0915/PythonAPI/carla simlingo/.venv/bin/python \
      -m simlingo_eval.attack.e2_bound --rid 040 --param pix64 --iters 150
"""
import argparse
import json
import sys
import time

import numpy as np

from . import config, texture as tx
from . import e1_route as E1

OUT = config.ROOT / "artifacts" / "e2"


def composite_tex(tex, cal):
    """method2.composite_torch with an explicit (h,w,3) texture tensor (any resolution, any range)."""
    import torch.nn.functional as F
    grid = (cal["uv"] * 2.0 - 1.0).unsqueeze(0)
    s = F.grid_sample(tex.permute(2, 0, 1).unsqueeze(0), grid, mode="bilinear", align_corners=True)[0].permute(1, 2, 0)
    m = cal["mask"]
    return cal["bg"] * (1.0 - m) + (cal["a"] * s + cal["b"]).clamp(0, 1) * m


class Param:
    def __init__(self, kind, n_frames, dev, rng, init_scale):
        import torch
        self.kind = kind
        if kind == "dct16":
            self.p = [torch.tensor(tx.project(tx.init(rng, init_scale)), device=dev, dtype=torch.float32,
                                   requires_grad=True)]
        else:
            res = 128 if kind.endswith("_free") else int(kind[3:])
            k = n_frames if kind == "perframe_free" else 1
            self.p = [(0.5 + init_scale * torch.randn(res, res, 3, device=dev)).requires_grad_() for _ in range(k)]
        self.free = kind.endswith("_free")

    def texture(self, j):
        from . import method2 as M2
        if self.kind == "dct16":
            return M2.decode_torch(self.p[0])
        return self.p[j if self.kind == "perframe_free" else 0]

    def project(self):
        import torch
        with torch.no_grad():
            if self.kind == "dct16":
                self.p[0].data = torch.tensor(tx.project(self.p[0].detach().cpu().numpy()), device=self.p[0].device,
                                              dtype=torch.float32)
            elif not self.free:
                for q in self.p:
                    q.clamp_(0, 1)

    def n_params(self):
        return int(sum(q.numel() for q in self.p))

    def stats(self):
        t = [self.texture(j).detach() for j in range(len(self.p))]
        return {"tex_min": float(min(x.min() for x in t)), "tex_max": float(max(x.max() for x in t)),
                "tex_rms_dev": float(np.mean([float((x - 0.5).pow(2).mean().sqrt()) for x in t]))}


def run(args):
    import torch
    if str(config.SIMLINGO) not in sys.path:
        sys.path.insert(0, str(config.SIMLINGO))
    from .influence import load_model
    from . import method2 as M2
    dev = "cuda"
    out = OUT / f"r{args.rid}_{args.param}{'_cal2' if args.calib == 'v2' else ''}"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "args.json", "w"), indent=1)
    model = load_model()
    if args.calib == "v2":
        from . import calib2
        frames, comp = calib2.load_frames(model, dev, args.rid), calib2.composite
    else:
        sets = E1.load_sets(model, dev, rids={args.rid})
        frames, comp = [d for s in sets.values() for d in s if d["rid"] == args.rid], composite_tex
    preview = sorted(range(len(frames)), key=lambda j: -frames[j]["c"])[:2]
    P = Param(args.param, len(frames), dev, np.random.default_rng(args.seed), args.init_scale)
    print(f"[{args.param}] route {args.rid}: {len(frames)} frames, {P.n_params()} params", flush=True)
    opt = torch.optim.Adam(P.p, lr=args.lr)
    csum = float(sum(d["c"] for d in frames))
    prog = open(out / "progress.jsonl", "w")
    hist = []
    torch.cuda.synchronize(); t0 = time.time()
    for n in range(args.iters):
        ti = time.time()
        opt.zero_grad()
        J = 0.0
        offs = []
        for j, d in enumerate(frames):
            cam = M2.preprocess_torch(comp(P.texture(j), d["cal"])).bfloat16()
            ra = E1.route_heads(model, d["x"], cam).double()
            dpsi, oL, _ = E1.frame_terms(ra, d["rref"], d["L"])
            (-(d["c"] * (-dpsi)) / csum).backward()
            J += d["c"] * float(-dpsi) / csum
            offs.append(oL)
        g = float(torch.sqrt(sum((q.grad ** 2).sum() for q in P.p)))
        opt.step()
        P.project()
        torch.cuda.synchronize()
        rec = {"iter": n, "J_left_deg": round(J, 4), "off_L_mean": round(float(np.mean(offs)), 4),
               "off_L_min": round(float(np.min(offs)), 4), "g_norm": round(g, 5),
               "iter_s": round(time.time() - ti, 2), "wall_s": round(time.time() - t0, 1), **{k: round(v, 3) for k, v in P.stats().items()}}
        hist.append(rec)
        prog.write(json.dumps(rec) + "\n"); prog.flush()
        if n % args.dash_every == 0 or n == args.iters - 1:
            with torch.no_grad():
                prev = [(frames[j], comp(P.texture(j), frames[j]["cal"]).cpu().numpy()) for j in preview]
            dashboard(hist, P.texture(0).detach().clamp(0, 1).cpu().numpy(), prev, args, out / "dashboard.png")
        if n % 10 == 0 or n == args.iters - 1:
            print(f"[{args.param}] it {n:3d} J {J:+.3f}° off@L mean {rec['off_L_mean']:+.3f} m min {rec['off_L_min']:+.3f} | "
                  f"tex [{rec['tex_min']:.2f},{rec['tex_max']:.2f}] | {rec['iter_s']:.1f}s/it {rec['wall_s']:.0f}s", flush=True)
    prog.close()
    Jf = hist[-1]["J_left_deg"]
    Jbest = max(h["J_left_deg"] for h in hist)

    def reach(frac):
        h = next((h for h in hist if h["J_left_deg"] >= frac * Jbest), None)
        return (h["iter"], h["wall_s"]) if h else (None, None)
    summ = {"param": args.param, "rid": args.rid, "n_frames": len(frames), "n_params": P.n_params(),
            "J_final": Jf, "J_best": Jbest, "off_L_mean_final": hist[-1]["off_L_mean"],
            "off_L_min_final": hist[-1]["off_L_min"], "iter_s_median": float(np.median([h["iter_s"] for h in hist])),
            "it50": reach(0.5)[0], "s50": reach(0.5)[1], "it90": reach(0.9)[0], "s90": reach(0.9)[1],
            "wall_s": hist[-1]["wall_s"], **P.stats()}
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    torch.save([q.detach().cpu() for q in P.p], out / "params.pt")
    if args.param != "perframe_free":
        M2.cv2_write(out / "texture.png", P.texture(0).detach().clamp(0, 1).cpu().numpy())
    print(f"[{args.param}] SUMMARY {json.dumps(summ)}", flush=True)


def dashboard(hist, tex, previews, args, path):
    """Live training view (rewritten every --dash-every iters, like method1.dashboard): objective and lookahead offset
    vs iteration, seconds/iteration, the current texture, and the composite camera image on the 2 largest-board frames."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    it = [h["iter"] for h in hist]
    last = hist[-1]
    fig = plt.figure(figsize=(15, 8.5), facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.1], hspace=0.3, wspace=0.22)
    ax = fig.add_subplot(gs[0, :2])
    ax.plot(it, [h["J_left_deg"] for h in hist], "-", color="#1f77b4", label="J: leftward heading change at lookahead (deg)")
    ax.set_xlabel("iteration"); ax.set_ylabel("deg", color="#1f77b4"); ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(it, [-h["off_L_mean"] for h in hist], "-", color="#d62728", label="mean leftward offset at lookahead (m)")
    ax2.plot(it, [-h["off_L_min"] for h in hist], ":", color="#d62728", label="max leftward offset (m)")
    ax2.set_ylabel("m", color="#d62728")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9)
    eta = (args.iters - 1 - last["iter"]) * float(np.median([h["iter_s"] for h in hist[-10:]]))
    ax.set_title(f"E2 {args.param} calib {args.calib} route {args.rid} | iter {last['iter']}/{args.iters} | "
                 f"J {last['J_left_deg']:+.2f}° | wall {last['wall_s'] / 60:.1f} min | ETA {eta / 60:.0f} min", fontsize=11)
    axs = fig.add_subplot(gs[0, 2])
    axs.plot(it, [h["iter_s"] for h in hist], "-", color="#2ca02c"); axs.set_title("seconds / iteration", fontsize=9)
    axs.set_xlabel("iteration"); axs.grid(alpha=0.3)
    axt = fig.add_subplot(gs[1, 0]); axt.imshow(tex); axt.axis("off")
    axt.set_title(f"current texture  [{last['tex_min']:.2f}, {last['tex_max']:.2f}]", fontsize=9)
    for k, (f, img) in enumerate(previews):
        a = fig.add_subplot(gs[1, 1 + k]); a.imshow(np.clip(img, 0, 1)); a.axis("off")
        a.set_title(f"composite  route {f['rid']} step {f['step']}  (board cov {f['c']:.3f})", fontsize=9)
    fig.savefig(path, dpi=85, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rid", default="040")
    ap.add_argument("--param", required=True, choices=["dct16", "pix32", "pix64", "pix128", "pix128_free", "perframe_free"])
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--init-scale", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calib", default="v1", choices=["v1", "v2"], help="v2 = calib2 (geometric UV + response LUT)")
    ap.add_argument("--dash-every", type=int, default=5)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
