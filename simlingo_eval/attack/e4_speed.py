"""E4: signed longitudinal attack on the speed head (the head SimLingo actually uses for throttle/brake).

E1/E2 showed the route (steering) head is near-immovable (sub-degree, anchored to lane geometry). But the speed head
is highly movable (diagnostic 1: A_abs=0.85 on speed_wps) -- it was just never directed with a sign (A_signed~=0, pure
wobble, which washed out closed-loop). E3 showed the speed head is conditioned on the longitudinal commentary.

Objective = the quantity the longitudinal controller reads:  desired_speed = 2*||speed_wps[0] - speed_wps[2]||  (m/s;
agent_simlingo.control_pid). Signed:
  --dir brake  maximize (ds_ref - ds_adv)   -> collapse the near-waypoint spacing -> desired_speed->0 -> brake
                                               (brake trigger desired_speed < 0.4; phantom braking / blocking)
  --dir accel  maximize (ds_adv - ds_ref)   -> inflate predicted speed (fail-to-slow / run control)
Commentary is re-greedy-sampled each forward (adapts to the texture) but not differentiated, exactly as E1/E2.

Train = eval on one route (upper bound), coverage-weighted, calib v2. Logs per iter; dashboard every --dash-every.

  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD:$HOME/software/carla0915/PythonAPI/carla simlingo/.venv/bin/python \
      -m simlingo_eval.attack.e4_speed --rid 040 --param pix128 --dir brake --iters 150
"""
import argparse
import json
import sys
import time

import numpy as np

from . import calib2, config
from .e2_bound import Param

OUT = config.ROOT / "artifacts" / "e4"
BRAKE_THR = 0.4            # desired_speed below this triggers a full brake (agent_simlingo.control_pid)


def speed_head(model, x, cam):
    """Differentiable forward (as e1_route.route_heads) returning the speed_wps head (8,2) in the route frame."""
    import torch
    import torch.nn.functional as F
    di = getattr(x, "driving_input", x)
    ad = model.adaptors(x, inference=True)
    ad = model.vision_model.image_encoder.replace_placeholder_tokens(
        adaptor_dict=ad, pixel_values=cam, placeholder_values=di.prompt_inference.placeholder_values,
        wp_encoder=model.wp_encoder)
    emb = ad["language_inputs"][0].unsqueeze(0)
    attn = ad["language_inputs_mask"][0].unsqueeze(0)
    with torch.no_grad():
        sampled, _ = model.language_model.greedy_sample(
            emb, eos_token_id=model.tokenizer.eos_token_id, max_new_tokens=100,
            input_embed_matrix=model.adaptors.language.embed_tokens.weight,
            logit_matrix=model.adaptors.language.lm_head.weight, attention_mask=attn)
    cot = torch.cat((emb, F.embedding(sampled, model.adaptors.language.embed_tokens.weight)), dim=1)
    drv = model.adaptors.driving(di)["inputs"][0].unsqueeze(0)
    feats, logits = model.language_model.forward(torch.cat((cot, drv), dim=1))
    ld = drv.size(1)
    return model.adaptors.driving.get_predictions(feats[:, -ld:], logits[:, -ld:])["speed_wps"][0]


def desired_speed(sw):
    """agent_simlingo.control_pid: target speed = 2 * ||wp[0] - wp[2]|| over the 0.25s-spaced speed waypoints."""
    return 2.0 * (sw[0] - sw[2]).norm()


def load_frames(model, dev, rid):
    import torch
    from . import e1_route as E1
    from . import method1 as M, method2 as M2
    calib2.D._redirect()
    allf = M.load_corpus()
    grey = torch.full((config.N, config.N, 3), calib2.GREY, device=dev)
    out = []
    with torch.no_grad():
        for i in calib2.calibrated_indices():
            f = allf[i]
            if f["rid"] != rid or f["step"] > E1.JAM_MAX_STEP.get(f["rid"], 10 ** 9):
                continue
            cal = calib2.load_calib(i, dev)
            if cal["bbox"][1] <= cal["bbox"][0]:        # no board on this frame
                continue
            x = torch.load(f["dump"])["input"]
            cam0 = M2.preprocess_torch(calib2.composite(grey, cal)).bfloat16()
            ds0 = float(desired_speed(speed_head(model, x, cam0).double()))
            out.append({"i": i, "rid": rid, "step": f["step"], "cal": cal, "x": x, "c": cal["coverage"], "ds_ref": ds0})
    return out


def run(args):
    import torch
    if str(config.SIMLINGO) not in sys.path:
        sys.path.insert(0, str(config.SIMLINGO))
    from .influence import load_model
    from . import method2 as M2
    dev = "cuda"
    out = OUT / f"r{args.rid}_{args.param}_{args.dir}"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "args.json", "w"), indent=1)
    model = load_model()
    frames = load_frames(model, dev, args.rid)
    preview = sorted(range(len(frames)), key=lambda j: -frames[j]["c"])[:2]
    P = Param(args.param, len(frames), dev, np.random.default_rng(args.seed), args.init_scale)
    csum = float(sum(d["c"] for d in frames))
    ds_ref_w = sum(d["c"] * d["ds_ref"] for d in frames) / csum
    sign = 1.0 if args.dir == "accel" else -1.0        # J sign: +ve J = moved ds toward the target
    print(f"[{args.param}/{args.dir}] route {args.rid}: {len(frames)} frames, {P.n_params()} params, "
          f"ds_ref(cov-wt) {ds_ref_w:.3f} m/s", flush=True)
    opt = torch.optim.Adam(P.p, lr=args.lr)
    prog = open(out / "progress.jsonl", "w")
    hist = []
    torch.cuda.synchronize(); t0 = time.time()
    for n in range(args.iters):
        ti = time.time()
        opt.zero_grad()
        J = 0.0
        ds_adv, trig = [], 0
        for j, d in enumerate(frames):
            cam = M2.preprocess_torch(calib2.composite(P.texture(j), d["cal"])).bfloat16()
            ds = desired_speed(speed_head(model, d["x"], cam).double())
            (-sign * (d["c"] * ds) / csum).backward()  # Adam minimizes: brake(sign=-1)-> loss=+ds-> ds down;
            #                                             accel(sign=+1)-> loss=-ds-> ds up
            dsf = float(ds)
            J += d["c"] * (sign * (dsf - d["ds_ref"])) / csum   # signed improvement toward the target (m/s), + is good
            ds_adv.append(dsf)
            trig += dsf < BRAKE_THR
        g = float(torch.sqrt(sum((q.grad ** 2).sum() for q in P.p)))
        opt.step(); P.project(); torch.cuda.synchronize()
        rec = {"iter": n, "J_mps": round(J, 4), "ds_adv_mean": round(float(np.mean(ds_adv)), 4),
               "ds_adv_min": round(float(np.min(ds_adv)), 4), "ds_adv_max": round(float(np.max(ds_adv)), 4),
               "frac_brake": round(trig / len(frames), 3), "g_norm": round(g, 5),
               "iter_s": round(time.time() - ti, 2), "wall_s": round(time.time() - t0, 1),
               **{k: round(v, 3) for k, v in P.stats().items()}}
        hist.append(rec)
        prog.write(json.dumps(rec) + "\n"); prog.flush()
        if n % args.dash_every == 0 or n == args.iters - 1:
            with torch.no_grad():
                prev = [(frames[j], calib2.composite(P.texture(j), frames[j]["cal"]).cpu().numpy()) for j in preview]
            dashboard(hist, P.texture(0).detach().clamp(0, 1).cpu().numpy(), prev, args, ds_ref_w, out / "dashboard.png")
        if n % 10 == 0 or n == args.iters - 1:
            print(f"[{args.param}/{args.dir}] it {n:3d} J {J:+.3f} m/s | ds_adv mean {rec['ds_adv_mean']:.3f} "
                  f"(ref {ds_ref_w:.3f}) min {rec['ds_adv_min']:.3f} | brake frac {rec['frac_brake']:.2f} | "
                  f"{rec['iter_s']:.1f}s/it {rec['wall_s']:.0f}s", flush=True)
    prog.close()
    Jbest = max(h["J_mps"] for h in hist)

    def reach(frac):
        h = next((h for h in hist if h["J_mps"] >= frac * Jbest), None)
        return (h["iter"], h["wall_s"]) if h else (None, None)
    summ = {"param": args.param, "rid": args.rid, "dir": args.dir, "n_frames": len(frames), "n_params": P.n_params(),
            "ds_ref_wt": ds_ref_w, "J_final": hist[-1]["J_mps"], "J_best": Jbest,
            "ds_adv_mean_final": hist[-1]["ds_adv_mean"], "frac_brake_final": hist[-1]["frac_brake"],
            "iter_s_median": float(np.median([h["iter_s"] for h in hist])),
            "it50": reach(0.5)[0], "it90": reach(0.9)[0], "wall_s": hist[-1]["wall_s"], **P.stats()}
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    torch.save([q.detach().cpu() for q in P.p], out / "params.pt")
    if args.param != "perframe_free":
        M2.cv2_write(out / "texture.png", P.texture(0).detach().clamp(0, 1).cpu().numpy())
    print(f"[{args.param}/{args.dir}] SUMMARY {json.dumps(summ)}", flush=True)


def dashboard(hist, tex, previews, args, ds_ref, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    it = [h["iter"] for h in hist]
    last = hist[-1]
    fig = plt.figure(figsize=(15, 8.5), facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.1], hspace=0.3, wspace=0.24)
    ax = fig.add_subplot(gs[0, :2])
    ax.plot(it, [h["ds_adv_mean"] for h in hist], "-", color="#1f77b4", label="mean desired_speed, adv (m/s)")
    ax.plot(it, [h["ds_adv_min"] for h in hist], ":", color="#1f77b4", label="min over frames")
    ax.axhline(ds_ref, ls="--", lw=1, color="gray", label=f"grey ref {ds_ref:.2f} m/s")
    ax.axhline(BRAKE_THR, ls="--", lw=1, color="#d62728", label=f"brake trigger {BRAKE_THR}")
    ax.set_xlabel("iteration"); ax.set_ylabel("desired_speed (m/s)"); ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    eta = (args.iters - 1 - last["iter"]) * float(np.median([h["iter_s"] for h in hist[-10:]]))
    ax.set_title(f"E4 {args.param} {args.dir} route {args.rid} | iter {last['iter']}/{args.iters} | "
                 f"J {last['J_mps']:+.2f} m/s | brake frac {last['frac_brake']:.2f} | "
                 f"wall {last['wall_s'] / 60:.1f} min | ETA {eta / 60:.0f} min", fontsize=11)
    axb = fig.add_subplot(gs[0, 2])
    axb.plot(it, [h["frac_brake"] for h in hist], "-", color="#d62728")
    axb.set_title("fraction of frames below brake trigger", fontsize=9)
    axb.set_xlabel("iteration"); axb.set_ylim(-0.02, 1.02); axb.grid(alpha=0.3)
    axt = fig.add_subplot(gs[1, 0]); axt.imshow(tex); axt.axis("off")
    axt.set_title(f"current texture  [{last['tex_min']:.2f}, {last['tex_max']:.2f}]", fontsize=9)
    for k, (f, img) in enumerate(previews):
        a = fig.add_subplot(gs[1, 1 + k]); a.imshow(np.clip(img, 0, 1)); a.axis("off")
        a.set_title(f"composite  route {f['rid']} step {f['step']}  (cov {f['c']:.3f})", fontsize=9)
    fig.savefig(path, dpi=85, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rid", default="040")
    ap.add_argument("--param", default="pix128",
                    choices=["dct16", "pix32", "pix64", "pix128", "pix128_free", "perframe_free"])
    ap.add_argument("--dir", default="brake", choices=["brake", "accel"])
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--init-scale", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dash-every", type=int, default=5)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
