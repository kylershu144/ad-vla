"""Calibration v2 for the Method 2 composite: geometric UV + per-pixel response LUT, 15 renders per frame.

Replaces method2.calibrate's photometric UV inversion (colour UV ramp + affine a*t+b), which mis-mapped the texture
(dead zone near black -> u,v clipped to 0; channel mixing -> bent columns) and let render-noise speckle into the mask.
See calib_fix.py for the 26-render study this was cut down from.

Per frame, 15 renders of the static scene with only the board texture swapped:
  7 flat levels LEVELS15      per-pixel, per-channel response LUT (texel value -> rendered value); L128 is also bg
  8 Gray-code stripe shots    4 bits in u, 4 in v, read against the black/white midpoint -> per-board RANSAC
                              homography pixel -> face coords s in [0,1]^2. Mask = projected quad & (white-black > 3)
Composite: patch -> composed into the 128 canvas window (as scene.compose, bilinear antialiased resize) -> sampled at
canvas coords from s -> LUT -> pasted over bg inside the mask. Differentiable in the patch.

  calibrate:  VK_ICD_FILENAMES=... CUDA_VISIBLE_DEVICES=1 PYTHONPATH=... python -m simlingo_eval.attack.calib2 \
                  calibrate [--rids 040,108]
"""
import argparse
import json
import os
import subprocess
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from . import config
from . import diag_m2 as D
from . import method1 as M
from .calib_fix import LEVELS15, geometric_uv
from .calib_fix_render import gray_patterns

CALIB2 = config.RESULTS / "calib2"
MIN_FIT = 60          # min decodable pixels per board fit (150 dropped small distant boards)
GREY = 128 / 255.0


def shots():
    n = config.N
    P = OrderedDict((f"L{L}", np.full((n, n, 3), L, np.uint8)) for L in LEVELS15)
    P.update((k, v) for k, v in gray_patterns().items() if not k.endswith("i"))
    return P


def fit_frame(R):
    """R: dict name -> (H,W,3) RGB uint8 render. Returns the npz payload."""
    Rf = {k: v.astype(np.float32) for k, v in R.items()}
    a = Rf["L255"] - Rf["L0"]
    s, mask, boards = geometric_uv(Rf, a, inverse=False, min_fit=MIN_FIT)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        bbox = np.array([0, 0, 0, 0])
    else:
        bbox = np.array([ys.min(), ys.max() + 1, xs.min(), xs.max() + 1])
    y0, y1, x0, x1 = bbox
    Y = np.stack([R[f"L{L}"][y0:y1, x0:x1] for L in LEVELS15], -1)   # (h,w,3,7) uint8
    return {"bbox": bbox, "s": s[y0:y1, x0:x1].astype(np.float32), "mask": mask[y0:y1, x0:x1], "Y": Y,
            "bg": R["L128"], "boards": json.dumps(boards)}


def calibrate(args):
    import carla
    from .scene import compose, to_carla_texture
    D._redirect()
    CALIB2.mkdir(parents=True, exist_ok=True)
    spec = M.scene_spec()
    T = [(k, to_carla_texture(compose(p, spec))) for k, p in shots().items()]
    allf = M.load_corpus()
    want = set(args.rids.split(",")) if args.rids else None
    order = {r: i for i, r in enumerate(args.first.split(","))} if args.first else {}
    frames = [dict(f, idx=i) for i, f in enumerate(allf) if want is None or f["rid"] in want]
    frames.sort(key=lambda f: (order.get(f["rid"], 99), f["town"], f["rid"], f["idx"]))
    if not args.redo:
        frames = [f for f in frames if not (CALIB2 / f"f{f['idx']:04d}.npz").exists()]
    print(f"[calib2] {len(frames)} frames, {len(T)} renders each", flush=True)
    srv = subprocess.Popen([str(Path.home() / "software/carla0915/CarlaUE4.sh"), "-RenderOffScreen", "-nosound",
                            f"-carla-rpc-port={config.CARLA_PORT}"], start_new_session=True)
    t0 = time.time()
    try:
        time.sleep(30)
        client = carla.Client("localhost", config.CARLA_PORT)
        client.set_timeout(300)
        sc = M.Scene(client, carla)
        town = rid = None
        done = 0
        for f in frames:
            if f["town"] != town:
                sc.load_town(f["town"])
                town, rid = f["town"], None
            if f["rid"] != rid:
                if rid is not None:
                    sc.destroy_boards(rid)
                sc.ensure_boards(f["rid"], f["cam_loc"])
                rid = f["rid"]
            act = sc.place(f)
            R = {k: sc.render(rid, t)[..., ::-1] for k, t in T}          # BGR -> RGB uint8
            sc.destroy(act)
            pay = fit_frame(R)
            np.savez_compressed(CALIB2 / f"f{f['idx']:04d}.npz", rid=f["rid"], step=f["step"],
                                coverage=np.float32(f["coverage"]), **pay)
            done += 1
            if done % 10 == 0 or done == len(frames):
                nb = len(json.loads(str(pay["boards"])))
                print(f"[calib2] {done}/{len(frames)} (route {rid}, {nb} boards, {int(pay['mask'].sum())} px) "
                      f"{time.time() - t0:.0f}s", flush=True)
    finally:
        os.killpg(srv.pid, 9)
    print(f"[calib2] done in {time.time() - t0:.0f}s -> {CALIB2}", flush=True)


def calibrated_indices():
    return sorted(int(p.stem[1:]) for p in CALIB2.glob("f*.npz"))


def calibrated_frames(allf):
    """Pair each calibrated npz with its corpus frame by (rid, step), robust to manifest reordering.

    The npz is saved at f<idx>.npz where idx was the frame's position in the corpus AT CALIBRATION TIME; if the
    manifest is later rebuilt (e.g. frames added), that position no longer matches the current load_corpus() order, so
    pairing load_calib(idx) with allf[idx] composites a board onto the wrong frame. Each npz already stores its own
    rid/step and all its geometry is frame-intrinsic, so we re-pair on (rid, step) and ignore the filename index for
    anything but reading the npz. Returns [(idx, corpus_frame)] sorted by idx; idx is still what load_calib() reads."""
    by_key = {}
    for f in allf:
        by_key.setdefault((str(f["rid"]), int(f["step"])), f)
    out = []
    for idx in calibrated_indices():
        d = np.load(CALIB2 / f"f{idx:04d}.npz", allow_pickle=True)
        f = by_key.get((str(d["rid"]), int(d["step"])))
        if f is not None:
            out.append((idx, f))
    return out


def load_calib(idx, device):
    return load_calib_path(CALIB2 / f"f{idx:04d}.npz", device)


def load_calib_path(path, device):
    import torch
    d = np.load(path)
    y0, y1, x0, x1 = [int(v) for v in d["bbox"]]
    n = config.N
    wx0, wy0, wx1, wy1 = [int(round(f * n)) for f in M.scene_spec()["uv_window"]]
    s = torch.tensor(d["s"], device=device)
    cx = wx0 + s[..., 0] * (wx1 - wx0)                    # canvas pixel coords (pixel centres at i + 0.5)
    cy = wy0 + s[..., 1] * (wy1 - wy0)
    grid = torch.stack([2 * cx / n - 1, 2 * cy / n - 1], -1).unsqueeze(0)
    return {"bbox": (y0, y1, x0, x1), "grid": grid, "win": (wx0, wy0, wx1, wy1),
            "mask": torch.tensor(d["mask"], device=device).float().unsqueeze(-1),
            "Y": torch.tensor(d["Y"], device=device).float() / 255.0,
            "bg": torch.tensor(d["bg"], device=device).float() / 255.0,
            "coverage": float(d["coverage"]), "rid": str(d["rid"]), "step": int(d["step"])}


def compose_torch(tex, win, n=config.N):
    """Differentiable scene.compose: (h,w,3) patch -> (1,3,n,n) canvas, patch resized into the face window."""
    import torch.nn.functional as F
    wx0, wy0, wx1, wy1 = win
    t = tex.permute(2, 0, 1).unsqueeze(0)
    t = F.interpolate(t, size=(wy1 - wy0, wx1 - wx0), mode="bilinear", align_corners=False, antialias=True)
    return F.pad(t, (wx0, n - wx1, wy0, n - wy1), value=GREY)


def lut_torch(t, Y):
    """t (h,w,3) in [0,1]; Y (h,w,3,L) rendered values at LEVELS15 -> (h,w,3), piecewise linear (grad wrt t)."""
    import torch
    x = torch.tensor(LEVELS15, device=t.device, dtype=t.dtype) / 255.0
    t = t.clamp(0, 1)
    k = (torch.bucketize(t.detach(), x, right=True) - 1).clamp(0, len(LEVELS15) - 2)
    x0, x1 = x[k], x[k + 1]
    lo = Y.gather(-1, k.unsqueeze(-1)).squeeze(-1)
    hi = Y.gather(-1, (k + 1).unsqueeze(-1)).squeeze(-1)
    return lo + (t - x0) / (x1 - x0) * (hi - lo)


def composite(tex, cal):
    """(h,w,3) patch in [0,1] (any res) -> (H,W,3) RGB camera image in [0,1]."""
    import torch
    import torch.nn.functional as F
    y0, y1, x0, x1 = cal["bbox"]
    if y1 <= y0:
        return cal["bg"]
    canvas = compose_torch(tex, cal["win"])
    t = F.grid_sample(canvas, cal["grid"], mode="bilinear", align_corners=False, padding_mode="border")[0].permute(1, 2, 0)
    board = lut_torch(t, cal["Y"])
    m = cal["mask"]
    crop = cal["bg"][y0:y1, x0:x1] * (1 - m) + board * m
    top, mid, bot = cal["bg"][:y0], cal["bg"][y0:y1], cal["bg"][y1:]
    mid = torch.cat([mid[:, :x0], crop, mid[:, x1:]], 1)
    return torch.cat([top, mid, bot], 0)


def load_frames(model, dev, rid):
    """E2-style frame list for one route under calib v2 (route ref = grey texture through the v2 composite)."""
    import torch
    from . import e1_route as E1
    from . import method2 as M2
    D._redirect()
    allf = M.load_corpus()
    grey = torch.full((config.N, config.N, 3), GREY, device=dev)
    out = []
    with torch.no_grad():
        for i, f in calibrated_frames(allf):
            if f["rid"] != rid or f["step"] > E1.JAM_MAX_STEP.get(f["rid"], 10 ** 9):
                continue
            cal = load_calib(i, dev)
            x = torch.load(f["dump"])["input"]
            cam0 = M2.preprocess_torch(composite(grey, cal)).bfloat16()
            out.append({"i": i, "rid": rid, "step": f["step"], "cal": cal, "x": x, "c": cal["coverage"],
                        "L": E1.lookahead_m(float(x.vehicle_speed.flatten()[-1])),
                        "rref": E1.route_heads(model, x, cam0).detach().double()})
    return out


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("calibrate")
    c.add_argument("--rids", default="")
    c.add_argument("--first", default="040", help="routes to calibrate first (comma list)")
    c.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    if args.cmd == "calibrate":
        calibrate(args)


if __name__ == "__main__":
    main()
