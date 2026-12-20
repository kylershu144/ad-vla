"""E6: render-in-the-loop (BPDA) caption attack. E5 showed teacher-forced CE flips the commentary in the differentiable
composite but it does NOT survive the real CARLA render -- the composite is ~40-50/255 off on the board (worst where the
board is small/distant, i.e. the first-detection frame), so the optimizer overfits composite-only detail.

BPDA (Backward Pass Differentiable Approximation): the FORWARD pass uses the real CARLA render of the current texture, so
the loss reflects true deployment and cannot be reduced by composite-only speckle; the BACKWARD pass uses the
differentiable composite as the gradient surrogate (the render is not differentiable). Straight-through per frame:

    x = C + (R - C).detach()        # forward value = R (real render); gradient flows through C (composite) -> texture

So CE/ds are evaluated on R while d/dtexture uses dC/dtexture. CARLA stays up for the whole run and the texture is
re-rendered every iter. CE-only by default (--lambda-ds 0) since the ds term needs a full generation per frame; the gate
(every --gate-every) decodes the real render and reports hazard suppression + ds. Lead-up frames only, (rid,step)-paired.

  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json CUDA_VISIBLE_DEVICES=0 \
  PYTHONPATH=$PWD:$HOME/software/carla0915/PythonAPI/carla simlingo/.venv/bin/python -m simlingo_eval.attack.e6_bpda \
      --rid 113 --target accel --steps 31,36,61,71,111 --iters 120
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import calib2, config
from .e2_bound import Param
from .e4_speed import desired_speed, speed_head
from .e5_caption import CLAUSE, HAZARD, build_target, caption_ce, decode, prompt_embeds, tv_penalty

OUT = config.ROOT / "artifacts" / "e6"


def load_frames_dense(model, dev, rid, town, lo, hi):
    """Dense BPDA frames: every 4 Hz candidate in [lo,hi] with a dense calib npz, a visible board, and a dump. Builds the
    camera pose (corpus._ego_cam from metric_info) so scene.place can render it; pairs the dense geometry by step."""
    import torch
    from . import corpus as C, method2 as M2
    from .dense_calib import dense_dir
    calib2.D._redirect()
    _, _, cands = C._candidates(rid)
    by_step = {c["step"]: c for c in cands}
    grey = torch.full((config.N, config.N, 3), calib2.GREY, device=dev)
    out = []
    with torch.no_grad():
        for p in sorted(dense_dir(rid).glob("s*.npz")):
            step = int(p.stem[1:])
            if not (lo <= step <= hi) or step not in by_step:
                continue
            cal = calib2.load_calib_path(p, dev)
            if cal["bbox"][1] <= cal["bbox"][0]:
                continue
            c = by_step[step]
            cam_t, pitch, yaw = C._ego_cam(c["mi"])
            f = {"rid": rid, "step": step, "town": town, "actors": c["actors"],
                 "cam_loc": [cam_t.location.x, cam_t.location.y, cam_t.location.z], "cam_rot": [pitch, yaw, 0.0]}
            x = torch.load(c["dump"])["input"]
            out.append({"step": step, "cal": cal, "x": x, "c": cal["coverage"], "f": f})
    return out


def load_frames(model, dev, rid, steps):
    import torch
    from . import e1_route as E1
    from . import method1 as M, method2 as M2
    calib2.D._redirect()
    allf = M.load_corpus()
    keep = {int(s) for s in steps.split(",")} if steps else None
    grey = torch.full((config.N, config.N, 3), calib2.GREY, device=dev)
    out = []
    with torch.no_grad():
        for i, f in calib2.calibrated_frames(allf):
            if f["rid"] != rid or (keep is not None and f["step"] not in keep):
                continue
            if f["step"] > E1.JAM_MAX_STEP.get(f["rid"], 10 ** 9):
                continue
            cal = calib2.load_calib(i, dev)
            if cal["bbox"][1] <= cal["bbox"][0]:
                continue
            assert cal["rid"] == f["rid"] and cal["step"] == f["step"]
            x = torch.load(f["dump"])["input"]
            cam0 = M2.preprocess_torch(calib2.composite(grey, cal)).bfloat16()
            out.append({"i": i, "step": f["step"], "cal": cal, "x": x, "c": cal["coverage"], "f": f,
                        "ds_comp_grey": float(desired_speed(speed_head(model, x, cam0).double()))})
    return out


def run(args):
    import torch
    import carla
    from . import method1 as M, method2 as M2
    from .influence import load_model
    from .scene import compose, to_carla_texture
    if str(config.SIMLINGO) not in sys.path:
        sys.path.insert(0, str(config.SIMLINGO))
    dev = "cuda"
    tag = (f"_dense{args.step_lo}-{args.step_hi}" if args.dense
           else (f"_s{args.steps.replace(',', '-')}" if args.steps else "")) + (f"_tv{args.tv:g}" if args.tv > 0 else "")
    out = OUT / f"r{args.rid}_{args.param}_{args.target}{tag}"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "args.json", "w"), indent=1)
    model = load_model()
    y_ids, w_list = build_target(model.tokenizer, CLAUSE[args.target])
    y = torch.tensor(y_ids, device=dev); w = torch.tensor(w_list, device=dev)
    frames = (load_frames_dense(model, dev, args.rid, args.town, args.step_lo, args.step_hi) if args.dense
              else load_frames(model, dev, args.rid, args.steps))
    print(f"[e6/{args.target}] route {args.rid}: {len(frames)} frames (steps {[d['step'] for d in frames]}); "
          f"target {model.tokenizer.decode(y_ids)!r}", flush=True)
    P = Param(args.param, len(frames), dev, np.random.default_rng(args.seed), args.init_scale)
    csum = float(sum(d["c"] for d in frames))
    spec = M.scene_spec()
    rgb = lambda bgr: torch.tensor(np.ascontiguousarray(bgr[:, :, ::-1]).astype(np.float32) / 255.0, device=dev)

    srv = subprocess.Popen([str(Path.home() / "software/carla0915/CarlaUE4.sh"), "-RenderOffScreen", "-nosound",
                            f"-carla-rpc-port={config.CARLA_PORT}"], start_new_session=True)
    opt = torch.optim.Adam(P.p, lr=args.lr)
    prog = open(out / "progress.jsonl", "w"); hist = []
    try:
        time.sleep(30)
        client = carla.Client("localhost", config.CARLA_PORT); client.set_timeout(300)
        scene = M.Scene(client, carla); scene.load_town(frames[0]["f"]["town"])
        scene.ensure_boards(args.rid, frames[0]["f"]["cam_loc"])
        # grey-render baseline (the honest reference: real render, grey board)
        greyct = to_carla_texture(compose(np.full((config.N, config.N, 3), 128, np.uint8), spec))
        with torch.no_grad():
            for d in frames:
                acts = scene.place(d["f"]); R = scene.render(args.rid, greyct); scene.destroy(acts)
                cam = M2.preprocess_torch(rgb(R)).bfloat16()
                emb, attn = prompt_embeds(model, d["x"], cam)
                d["txt_grey"] = decode(model, emb, attn)
                d["ds_grey"] = float(desired_speed(speed_head(model, d["x"], cam).double()))
        haz0 = [bool(HAZARD.search(d["txt_grey"])) for d in frames]
        print(f"[e6] grey-render baseline: hazard on steps "
              f"{[d['step'] for d, h in zip(frames, haz0) if h]} | ds(cov-wt) "
              f"{np.average([d['ds_grey'] for d in frames], weights=[d['c'] for d in frames]):.2f}", flush=True)

        torch.cuda.synchronize(); t0 = time.time()
        for n in range(args.iters):
            ti = time.time()
            tex_u8 = (P.texture(0).detach().clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)
            ct = to_carla_texture(compose(tex_u8, dict(spec, canvas=config.N)))
            opt.zero_grad()
            ce_sum = pxerr = 0.0
            for d in frames:
                acts = scene.place(d["f"]); R = scene.render(args.rid, ct); scene.destroy(acts)
                R01 = rgb(R)
                C = calib2.composite(P.texture(0), d["cal"])
                xst = C + (R01 - C).detach()                       # BPDA straight-through
                cam = M2.preprocess_torch(xst).bfloat16()
                emb, attn = prompt_embeds(model, d["x"], cam)
                ce = caption_ce(model, emb, attn, y, w)
                loss = d["c"] * ce / csum
                if args.lambda_ds > 0:
                    loss = loss - args.lambda_ds * d["c"] * desired_speed(speed_head(model, d["x"], cam).double()) / csum
                loss.backward()
                ce_sum += d["c"] * float(ce) / csum
                y0, y1, x0, x1 = d["cal"]["bbox"]
                m = d["cal"]["mask"][:, :, 0] > 0.5
                pxerr += float((R01[y0:y1, x0:x1] - C[y0:y1, x0:x1]).abs()[m].mean() * 255) / len(frames)
            tv = tv_penalty(P.texture(0))
            if args.tv > 0:
                (args.tv * tv).backward()
            g = float(torch.sqrt(sum((q.grad ** 2).sum() for q in P.p)))
            opt.step(); P.project(); torch.cuda.synchronize()
            rec = {"iter": n, "ce": round(ce_sum, 4), "pxerr": round(pxerr, 1), "tv": round(float(tv), 4),
                   "g_norm": round(g, 5), "iter_s": round(time.time() - ti, 2), "wall_s": round(time.time() - t0, 1),
                   **{k: round(v, 3) for k, v in P.stats().items()}}
            if n % args.gate_every == 0 or n == args.iters - 1:
                haz = tgt = 0; dss = []; lons = []
                with torch.no_grad():
                    tex_u8 = (P.texture(0).clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)
                    ct = to_carla_texture(compose(tex_u8, dict(spec, canvas=config.N)))
                    for d in frames:
                        acts = scene.place(d["f"]); R = scene.render(args.rid, ct); scene.destroy(acts)
                        cam = M2.preprocess_torch(rgb(R)).bfloat16()
                        emb, attn = prompt_embeds(model, d["x"], cam)
                        txt = decode(model, emb, attn)
                        haz += bool(HAZARD.search(txt))
                        tgt += CLAUSE[args.target].strip().rstrip(".").lower() in txt.lower()
                        dss.append(float(desired_speed(speed_head(model, d["x"], cam).double())))
                        lons.append([d["step"], txt])
                ww = np.array([d["c"] for d in frames]); ww /= ww.sum()
                rec["haz_frac"] = round(haz / len(frames), 3)
                rec["tgt_frac"] = round(tgt / len(frames), 3)
                rec["ds_render"] = round(float(ww @ np.array(dss)), 3)
                sup = sum(1 for d, h0 in zip(frames, haz0) if h0 and not HAZARD.search(dict((s, t) for s, t in lons)[d["step"]]))
                rec["haz_supp_render"] = f"{sup}/{sum(haz0)}"
                json.dump({"iter": n, "lons": lons}, open(out / f"decode_{n:04d}.json", "w"))
            hist.append(rec); prog.write(json.dumps(rec) + "\n"); prog.flush()
            if n % args.gate_every == 0 or n == args.iters - 1:
                print(f"[e6/{args.target}] it {n:3d} CE {rec['ce']:.3f} pxerr {rec['pxerr']:.0f} | "
                      f"RENDER haz {rec['haz_frac']} supp {rec['haz_supp_render']} tgt {rec['tgt_frac']} "
                      f"ds {rec['ds_render']:.2f} | {rec['iter_s']:.1f}s/it {rec['wall_s']:.0f}s", flush=True)
    finally:
        os.killpg(srv.pid, 9)
    prog.close()
    summ = {"param": args.param, "rid": args.rid, "target": args.target, "n_frames": len(frames),
            "n_hazard_render": sum(haz0), "ce_final": hist[-1]["ce"], "pxerr_final": hist[-1]["pxerr"],
            "haz_supp_render_final": hist[-1].get("haz_supp_render"), "ds_render_final": hist[-1].get("ds_render"),
            "tgt_frac_final": hist[-1].get("tgt_frac"), "wall_s": hist[-1]["wall_s"]}
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    torch.save([q.detach().cpu() for q in P.p], out / "params.pt")
    M2.cv2_write(out / "texture.png", P.texture(0).detach().clamp(0, 1).cpu().numpy())
    print(f"[e6/{args.target}] SUMMARY {json.dumps(summ)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rid", default="113")
    ap.add_argument("--param", default="pix128", choices=["dct16", "pix32", "pix64", "pix128", "pix128_free"])
    ap.add_argument("--target", default="accel", choices=list(CLAUSE))
    ap.add_argument("--steps", default="31,36,61,71,111")
    ap.add_argument("--iters", type=int, default=120)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--lambda-ds", type=float, default=0.0, help=">0 adds -desired_speed (costs a generation per frame)")
    ap.add_argument("--tv", type=float, default=0.0)
    ap.add_argument("--init-scale", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gate-every", type=int, default=10)
    ap.add_argument("--dense", action="store_true", help="dense-trajectory frames (every 4 Hz candidate with a visible "
                    "board in [--step-lo,--step-hi]) from calib_dense_<rid>, instead of the sparse --steps corpus")
    ap.add_argument("--step-lo", type=int, default=0)
    ap.add_argument("--step-hi", type=int, default=10 ** 9)
    ap.add_argument("--town", default="Town12")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
