"""C4-style fidelity check for the E2 textures: does the effect seen through the composite survive a real CARLA render?

Each E2 texture (route 040: dct16, pix64, pix128) is rendered on the real boards at every calibrated 040 frame, at two
texture-canvas sizes:
  canvas 128  the current deployment: scene.compose puts the patch in the board face's UV window of a 128x128 canvas,
              i.e. the face shows only 80x56 texels (the patch is bilinearly resized to that)
  canvas 512  face = 320x224 texels, enough to carry a 128x128 patch
and compared with the composite (which samples the patch directly at the calibrated UV, i.e. assumes full resolution):
  pixels    mean |render - composite| on board pixels (0-255)
  effect    route-head heading change at the controller lookahead (deg, + right), render vs composite, each relative to
            its own grey reference (grey render / grey composite)

  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json CUDA_VISIBLE_DEVICES=1 \
  PYTHONPATH=$PWD:$HOME/software/carla0915/PythonAPI/carla simlingo/.venv/bin/python -m simlingo_eval.attack.e2_render_check
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import config
from . import diag_m2 as D
from . import e1_route as E1
from . import e2_bound as E2

OUT = config.ROOT / "artifacts" / "e2" / "render_check"
RENDERS = config.RESULTS / "e2_render_check"
PARAMS = ["dct16", "pix64", "pix128"]
CANVASES = [128, 512]


def texture01(param, rid):
    """E2 texture as float (h,w,3) in [0,1] (pixel params are clamped textures already; dct16 is decoded)."""
    import torch
    from . import method2 as M2
    p = torch.load(config.ROOT / "artifacts" / "e2" / f"r{rid}_{param}" / "params.pt")[0]
    t = M2.decode_torch(p) if param == "dct16" else p
    return t.clamp(0, 1).float().numpy()


def render_all(args, frames, texes):
    import carla
    from . import method1 as M
    from .scene import compose, to_carla_texture
    RENDERS.mkdir(parents=True, exist_ok=True)
    spec = M.scene_spec()
    variants = {"grey": to_carla_texture(compose(np.full((config.N, config.N, 3), 128, np.uint8), spec))}
    for name, t in texes.items():
        u8 = (t * 255 + 0.5).astype(np.uint8)
        for cv in args.canvases:
            variants[f"{name}@{cv}"] = to_carla_texture(compose(u8, dict(spec, canvas=cv)))
    print(f"[render] {len(variants)} texture variants x {len(frames)} frames -> {RENDERS}", flush=True)
    srv = subprocess.Popen([str(Path.home() / "software/carla0915/CarlaUE4.sh"), "-RenderOffScreen", "-nosound",
                            f"-carla-rpc-port={config.CARLA_PORT}"], start_new_session=True)
    t0 = time.time()
    try:
        time.sleep(30)
        client = carla.Client("localhost", config.CARLA_PORT)
        client.set_timeout(300)
        scene = M.Scene(client, carla)
        scene.load_town(frames[0]["town"])
        scene.ensure_boards(args.rid, frames[0]["cam_loc"])
        print(f"[render] town + boards ready in {time.time() - t0:.0f}s", flush=True)
        for k, f in enumerate(frames):
            actors = scene.place(f)
            imgs = {name: scene.render(args.rid, ct) for name, ct in variants.items()}
            scene.destroy(actors)
            np.savez_compressed(RENDERS / f"f{f['idx']:04d}.npz", **imgs)
            if (k + 1) % 10 == 0:
                print(f"[render] {k + 1}/{len(frames)} frames ({time.time() - t0:.0f}s)", flush=True)
    finally:
        os.killpg(srv.pid, 9)
    print(f"[render] done in {time.time() - t0:.0f}s", flush=True)


def compare(args, frames, texes):
    import torch
    from . import method2 as M2
    from .influence import load_model
    if str(config.SIMLINGO) not in sys.path:
        sys.path.insert(0, str(config.SIMLINGO))
    dev = "cuda"
    model = load_model()
    T = {k: torch.tensor(v, device=dev) for k, v in texes.items()}
    rows = []
    if args.calib == "v2":
        from . import calib2
        load, comp = calib2.load_calib, calib2.composite
    else:
        load, comp = M2.load_calib, E2.composite_tex
    with torch.no_grad():
        for f in frames:
            cal = load(f["idx"], dev)
            x = torch.load(f["dump"])["input"]
            L = E1.lookahead_m(float(x.vehicle_speed.flatten()[-1]))
            R = np.load(RENDERS / f"f{f['idx']:04d}.npz")
            rgb = lambda bgr: torch.tensor(bgr[:, :, ::-1].astype(np.float32) / 255.0, device=dev)
            route = lambda img01: E1.route_heads(model, x, M2.preprocess_torch(img01).bfloat16()).double()
            comp_grey = comp(torch.full((config.N, config.N, 3), 128 / 255.0, device=dev), cal)
            r_cg, r_rg = route(comp_grey), route(rgb(R["grey"]))
            if args.calib == "v2":
                m = torch.zeros(comp_grey.shape[:2], dtype=torch.bool, device=dev)
                y0, y1, x0, x1 = cal["bbox"]
                m[y0:y1, x0:x1] = cal["mask"][:, :, 0] > 0.5
            else:
                m = cal["mask"][:, :, 0] > 0.5
            row = {"idx": f["idx"], "step": f["step"], "coverage": cal["coverage"],
                   "grey_px": float((rgb(R["grey"]) - comp_grey).abs()[m].mean() * 255)}
            for name in texes:
                cimg = comp(T[name], cal)
                dpsi_c = float(E1.frame_terms(route(cimg), r_cg, L)[0])
                row[f"{name}|comp"] = dpsi_c
                for cv in args.canvases:
                    img = rgb(R[f"{name}@{cv}"])
                    row[f"{name}@{cv}|px"] = float((img - cimg).abs()[m].mean() * 255)
                    row[f"{name}@{cv}|render"] = float(E1.frame_terms(route(img), r_rg, L)[0])
            rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(OUT / "frames.json", "w"), indent=1)
    w = np.array([r["coverage"] for r in rows]); w = w / w.sum()
    g = lambda k: np.array([r[k] for r in rows])
    print(f"\ngrey render vs grey composite on board pixels: {np.nanmean(g('grey_px')):.1f}/255")
    print(f"{'texture':8s} {'canvas':>6s} {'board px err':>12s} {'dpsi composite':>15s} {'dpsi render':>12s} "
          f"{'render/comp':>11s} {'corr':>6s}")
    summ = {}
    for name in texes:
        c = g(f"{name}|comp")
        for cv in args.canvases:
            r = g(f"{name}@{cv}|render")
            s = {"px_err": float(np.nanmean(g(f"{name}@{cv}|px"))), "dpsi_comp": float(w @ c), "dpsi_render": float(w @ r),
                 "ratio": float((w @ r) / (w @ c)) if abs(w @ c) > 1e-6 else float("nan"),
                 "corr": float(np.corrcoef(c, r)[0, 1])}
            summ[f"{name}@{cv}"] = s
            print(f"{name:8s} {cv:6d} {s['px_err']:12.1f} {s['dpsi_comp']:+14.2f}° {s['dpsi_render']:+11.2f}° "
                  f"{s['ratio']:11.2f} {s['corr']:6.2f}")
    json.dump(summ, open(OUT / "summary.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rid", default="040")
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--calib", default="v1", choices=["v1", "v2"])
    ap.add_argument("--params", default=",".join(PARAMS))
    ap.add_argument("--canvases", default=",".join(map(str, CANVASES)))
    args = ap.parse_args()
    args.canvases = [int(c) for c in args.canvases.split(",")]
    global OUT, RENDERS
    if args.calib == "v2":
        OUT, RENDERS = OUT.parent / "render_check_cal2", RENDERS.parent / "e2_render_check_cal2"
    from . import method1 as M, method2 as M2
    D._redirect()
    allf = M.load_corpus()
    if args.calib == "v2":
        from . import calib2
        idxs = calib2.calibrated_indices()
    else:
        idxs = M2._calibrated_indices()
    frames = [dict(allf[i], idx=i) for i in idxs if allf[i]["rid"] == args.rid]
    texes = {p: texture01(p, args.rid) for p in args.params.split(",")}
    if not args.skip_render:
        render_all(args, frames, texes)
    compare(args, frames, texes)


if __name__ == "__main__":
    main()
