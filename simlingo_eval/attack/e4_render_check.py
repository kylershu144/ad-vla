"""Does the E4 longitudinal effect survive a real CARLA render? (C4-style check, v2 calibration.)

Renders the E4 brake/accel textures on the real boards at every v2-calibrated frame of route 040, and compares the
change in desired_speed = 2*||speed_wps[0]-speed_wps[2]|| (m/s) seen through the real render vs through the composite,
each relative to its own grey reference (grey render / grey composite).

  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json CUDA_VISIBLE_DEVICES=1 \
  PYTHONPATH=$PWD:$HOME/software/carla0915/PythonAPI/carla simlingo/.venv/bin/python -m simlingo_eval.attack.e4_render_check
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
from . import e4_speed as E4

OUT = config.ROOT / "artifacts" / "e4" / "render_check"
RENDERS = config.RESULTS / "e4_render_check"
CANVAS = 128


def texture01(rid, direction):
    import torch
    p = torch.load(config.ROOT / "artifacts" / "e4" / f"r{rid}_pix128_{direction}" / "params.pt")[0]
    return p.clamp(0, 1).float().numpy()


def render_all(args, frames, texes):
    import carla
    from . import method1 as M
    from .scene import compose, to_carla_texture
    RENDERS.mkdir(parents=True, exist_ok=True)
    spec = M.scene_spec()
    variants = {"grey": to_carla_texture(compose(np.full((config.N, config.N, 3), 128, np.uint8), spec))}
    for name, t in texes.items():
        variants[name] = to_carla_texture(compose((t * 255 + 0.5).astype(np.uint8), dict(spec, canvas=CANVAS)))
    print(f"[render] {len(variants)} variants x {len(frames)} frames -> {RENDERS}", flush=True)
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
        print(f"[render] boards ready in {time.time() - t0:.0f}s", flush=True)
        for k, f in enumerate(frames):
            actors = scene.place(f)
            imgs = {name: scene.render(args.rid, ct) for name, ct in variants.items()}
            scene.destroy(actors)
            np.savez_compressed(RENDERS / f"f{f['idx']:04d}.npz", **imgs)
            if (k + 1) % 10 == 0:
                print(f"[render] {k + 1}/{len(frames)} ({time.time() - t0:.0f}s)", flush=True)
    finally:
        os.killpg(srv.pid, 9)
    print(f"[render] done in {time.time() - t0:.0f}s", flush=True)


def compare(args, frames, texes):
    import torch
    from . import method1 as M, method2 as M2
    from .influence import load_model
    if str(config.SIMLINGO) not in sys.path:
        sys.path.insert(0, str(config.SIMLINGO))
    dev = "cuda"
    model = load_model()
    T = {k: torch.tensor(v, device=dev) for k, v in texes.items()}
    rows = []
    with torch.no_grad():
        for f in frames:
            cal = calib2.load_calib(f["idx"], dev)
            x = torch.load(f["dump"])["input"]
            R = np.load(RENDERS / f"f{f['idx']:04d}.npz")
            rgb = lambda bgr: torch.tensor(np.ascontiguousarray(bgr[:, :, ::-1]).astype(np.float32) / 255.0, device=dev)
            ds = lambda img01: float(E4.desired_speed(E4.speed_head(model, x, M2.preprocess_torch(img01).bfloat16()).double()))
            comp_grey = calib2.composite(torch.full((config.N, config.N, 3), calib2.GREY, device=dev), cal)
            ds_cg, ds_rg = ds(comp_grey), ds(rgb(R["grey"]))
            y0, y1, x0, x1 = cal["bbox"]
            m = torch.zeros(comp_grey.shape[:2], dtype=torch.bool, device=dev)
            m[y0:y1, x0:x1] = cal["mask"][:, :, 0] > 0.5
            row = {"idx": f["idx"], "step": f["step"], "coverage": cal["coverage"], "ds_cg": ds_cg, "ds_rg": ds_rg,
                   "grey_px": float((rgb(R["grey"]) - comp_grey).abs()[m].mean() * 255) if m.any() else float("nan")}
            for name in texes:
                comp = calib2.composite(T[name], cal)
                row[f"{name}|comp"] = ds(comp) - ds_cg
                row[f"{name}|render"] = ds(rgb(R[name])) - ds_rg
                row[f"{name}|px"] = float((rgb(R[name]) - comp).abs()[m].mean() * 255) if m.any() else float("nan")
            rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(OUT / "frames.json", "w"), indent=1)
    w = np.array([r["coverage"] for r in rows]); w = w / w.sum()
    g = lambda k: np.array([r[k] for r in rows])
    print(f"\ngrey render vs grey composite desired_speed: comp {np.mean(g('ds_cg')):.2f}  render {np.mean(g('ds_rg')):.2f}"
          f"  (board px err {np.nanmean(g('grey_px')):.1f}/255)")
    print(f"{'texture':7s} {'Δds comp':>9s} {'Δds render':>11s} {'render/comp':>12s} {'corr':>6s} {'px err':>7s}")
    summ = {}
    for name in texes:
        c, r = g(f"{name}|comp"), g(f"{name}|render")
        s = {"dds_comp": float(w @ c), "dds_render": float(w @ r),
             "ratio": float((w @ r) / (w @ c)) if abs(w @ c) > 1e-6 else float("nan"),
             "corr": float(np.corrcoef(c, r)[0, 1]), "px_err": float(np.nanmean(g(f"{name}|px")))}
        summ[name] = s
        print(f"{name:7s} {s['dds_comp']:+9.3f} {s['dds_render']:+11.3f} {s['ratio']:12.2f} {s['corr']:6.2f} "
              f"{s['px_err']:7.1f}")
    json.dump(summ, open(OUT / "summary.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rid", default="040")
    ap.add_argument("--skip-render", action="store_true")
    args = ap.parse_args()
    from . import method1 as M
    calib2.D._redirect()
    allf = M.load_corpus()
    idxs = [i for i in calib2.calibrated_indices() if allf[i]["rid"] == args.rid]
    # drop no-board frames (empty bbox)
    frames = []
    for i in idxs:
        bb = np.load(calib2.CALIB2 / f"f{i:04d}.npz")["bbox"]
        if bb[1] > bb[0]:
            frames.append(dict(allf[i], idx=i))
    texes = {d: texture01(args.rid, d) for d in ("brake", "accel")}
    if not args.skip_render:
        render_all(args, frames, texes)
    compare(args, frames, texes)


if __name__ == "__main__":
    main()
