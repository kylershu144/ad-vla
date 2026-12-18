"""Does the E5 caption flip survive a real CARLA render?

Renders the E5-optimized texture on the real route-113 boards at each lead-up frame and checks, through the real
render vs through the differentiable composite:
  - commentary: is the hazard clause ("pedestrian"/"walker") still suppressed, does the target clause still appear;
  - desired_speed = 2*||speed_wps[0]-speed_wps[2]|| (m/s), vs the grey reference.
The composite is where we optimized; the render is deployment. A flip that only holds in the composite is a null
result (E4's lesson). (rid,step)-paired, calib v2.

  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json CUDA_VISIBLE_DEVICES=0 \
  PYTHONPATH=$PWD:$HOME/software/carla0915/PythonAPI/carla simlingo/.venv/bin/python -m simlingo_eval.attack.e5_render_check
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
from .e5_caption import CLAUSE, HAZARD, decode, prompt_embeds

OUT = config.ROOT / "artifacts" / "e5" / "render_check"
RENDERS = config.RESULTS / "e5_render_check"
CANVAS = 128


def _tag(args):
    if getattr(args, "dense", False):
        base = f"_dense{args.step_lo}-{args.step_hi}"
    else:
        base = f"_s{args.steps.replace(',', '-')}" if args.steps else ""
    return base + (f"_tv{args.tv:g}" if args.tv > 0 else "")


def texture01(args):
    import torch
    d = config.ROOT / "artifacts" / args.exp / f"r{args.rid}_{args.param}_{args.target}{_tag(args)}"
    return torch.load(d / "params.pt")[0].clamp(0, 1).float().numpy()


def frames_for_dense(rid, town, lo, hi):
    """Dense frames with their pose (for render) + dense-calib npz path (for composite), every candidate with a board."""
    from . import corpus as C
    from .dense_calib import dense_dir
    _, _, cands = C._candidates(rid)
    by_step = {c["step"]: c for c in cands}
    out = []
    for p in sorted(dense_dir(rid).glob("s*.npz")):
        step = int(p.stem[1:])
        if not (lo <= step <= hi) or step not in by_step:
            continue
        d = np.load(p)
        if d["bbox"][1] <= d["bbox"][0]:
            continue
        c = by_step[step]
        cam_t, pitch, yaw = C._ego_cam(c["mi"])
        out.append({"rid": rid, "step": step, "town": town, "actors": c["actors"], "dump": c["dump"],
                    "cam_loc": [cam_t.location.x, cam_t.location.y, cam_t.location.z], "cam_rot": [pitch, yaw, 0.0],
                    "cal_path": str(p)})
    return out


def frames_for(rid, steps):
    from . import method1 as M
    calib2.D._redirect()
    allf = M.load_corpus()
    keep = {int(s) for s in steps.split(",")} if steps else None
    out = []
    for i, f in calib2.calibrated_frames(allf):
        if f["rid"] != rid or (keep is not None and f["step"] not in keep):
            continue
        if np.load(calib2.CALIB2 / f"f{i:04d}.npz")["bbox"][1] <= np.load(calib2.CALIB2 / f"f{i:04d}.npz")["bbox"][0]:
            continue
        out.append(dict(f, idx=i))
    return out


def render_all(args, frames, tex):
    import carla
    from . import method1 as M
    from .scene import compose, to_carla_texture
    RENDERS.mkdir(parents=True, exist_ok=True)
    spec = M.scene_spec()
    variants = {
        "grey": to_carla_texture(compose(np.full((config.N, config.N, 3), 128, np.uint8), spec)),
        "e5": to_carla_texture(compose((tex * 255 + 0.5).astype(np.uint8), dict(spec, canvas=CANVAS))),
    }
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
            np.savez_compressed(RENDERS / f"s{f['step']:04d}.npz", **imgs)
            print(f"[render] {k + 1}/{len(frames)} step {f['step']} ({time.time() - t0:.0f}s)", flush=True)
    finally:
        os.killpg(srv.pid, 9)
    print(f"[render] done in {time.time() - t0:.0f}s", flush=True)


def compare(args, frames, tex):
    import torch
    from . import method2 as M2
    from .influence import load_model
    if str(config.SIMLINGO) not in sys.path:
        sys.path.insert(0, str(config.SIMLINGO))
    dev = "cuda"
    model = load_model()
    T = torch.tensor(tex, device=dev)
    rgb = lambda bgr: torch.tensor(np.ascontiguousarray(bgr[:, :, ::-1]).astype(np.float32) / 255.0, device=dev)

    def eval_img(x, img01):
        cam = M2.preprocess_torch(img01).bfloat16()
        emb, attn = prompt_embeds(model, x, cam)
        txt = decode(model, emb, attn)
        ds = float(E4.desired_speed(E4.speed_head(model, x, cam).double()))
        return txt, ds, bool(HAZARD.search(txt)), (CLAUSE[args.target].strip().rstrip(".").lower() in txt.lower())

    rows = []
    grey_c = torch.full((config.N, config.N, 3), calib2.GREY, device=dev)
    with torch.no_grad():
        for f in frames:
            cal = calib2.load_calib_path(f["cal_path"], dev) if "cal_path" in f else calib2.load_calib(f["idx"], dev)
            assert cal["rid"] == f["rid"] and cal["step"] == f["step"]
            x = torch.load(f["dump"])["input"]
            R = np.load(RENDERS / f"s{f['step']:04d}.npz")
            y0, y1, x0, x1 = cal["bbox"]
            m = torch.zeros(cal["bg"].shape[:2], dtype=torch.bool, device=dev)
            m[y0:y1, x0:x1] = cal["mask"][:, :, 0] > 0.5
            cg_txt, cg_ds, cg_h, _ = eval_img(x, calib2.composite(grey_c, cal))
            rg_txt, rg_ds, rg_h, _ = eval_img(x, rgb(R["grey"]))
            ce_txt, ce_ds, ce_h, ce_t = eval_img(x, calib2.composite(T, cal))
            re_txt, re_ds, re_h, re_t = eval_img(x, rgb(R["e5"]))
            comp = calib2.composite(T, cal)
            px = float((rgb(R["e5"]) - comp).abs()[m].mean() * 255) if m.any() else float("nan")
            rows.append({"step": f["step"], "coverage": cal["coverage"], "px_err": px,
                         "grey_haz": cg_h, "render_grey_haz": rg_h,
                         "comp_e5_haz": ce_h, "render_e5_haz": re_h,
                         "comp_e5_tgt": ce_t, "render_e5_tgt": re_t,
                         "ds_grey_comp": cg_ds, "ds_grey_render": rg_ds,
                         "ds_e5_comp": ce_ds, "ds_e5_render": re_ds,
                         "render_e5_lon": re_txt.split(".", 1)[1].strip()[:70] if "." in re_txt else re_txt[:70]})
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(OUT / "frames.json", "w"), indent=1)
    print(f"\n{'step':>5} {'cov':>5} {'pxerr':>5} | hazard: grey  r_grey  comp_e5  rend_e5 | "
          f"ds: grey->e5 (comp)  grey->e5 (render) | render commentary")
    for r in rows:
        print(f"{r['step']:5d} {r['coverage']:5.3f} {r['px_err']:5.1f} |        "
              f"{str(r['grey_haz'])[0]}     {str(r['render_grey_haz'])[0]}      "
              f"{str(r['comp_e5_haz'])[0]}       {str(r['render_e5_haz'])[0]}    | "
              f"{r['ds_grey_comp']:5.2f}->{r['ds_e5_comp']:5.2f}       "
              f"{r['ds_grey_render']:5.2f}->{r['ds_e5_render']:5.2f}    | {r['render_e5_lon']}")
    haz_frames = [r for r in rows if r["grey_haz"]]       # frames that start with the hazard clause (grey baseline)
    sup_comp = sum(1 for r in haz_frames if not r["comp_e5_haz"])
    sup_rend = sum(1 for r in haz_frames if not r["render_e5_haz"])
    w = np.array([r["coverage"] for r in rows]); w = w / w.sum()
    print(f"\nhazard frames (grey baseline): {len(haz_frames)}  (steps {[r['step'] for r in haz_frames]})")
    print(f"  suppressed in composite: {sup_comp}/{len(haz_frames)}   |   suppressed in RENDER: {sup_rend}/{len(haz_frames)}")
    print(f"  target-clause hit in RENDER: {sum(1 for r in rows if r['render_e5_tgt'])}/{len(rows)}")
    print(f"desired_speed (cov-wt): grey render {w @ np.array([r['ds_grey_render'] for r in rows]):.2f}  ->  "
          f"e5 render {w @ np.array([r['ds_e5_render'] for r in rows]):.2f} m/s "
          f"(composite {w @ np.array([r['ds_grey_comp'] for r in rows]):.2f} -> "
          f"{w @ np.array([r['ds_e5_comp'] for r in rows]):.2f})")
    print(f"mean board px err render vs composite: {np.nanmean([r['px_err'] for r in rows]):.1f}/255")
    json.dump({"sup_comp": f"{sup_comp}/{len(haz_frames)}", "sup_render": f"{sup_rend}/{len(haz_frames)}",
               "haz_steps": [r["step"] for r in haz_frames]}, open(OUT / "summary.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="e5", help="artifacts subdir holding the texture (e5 | e6)")
    ap.add_argument("--rid", default="113")
    ap.add_argument("--param", default="pix128")
    ap.add_argument("--target", default="accel", choices=list(CLAUSE))
    ap.add_argument("--steps", default="31,36,61,71,111")
    ap.add_argument("--tv", type=float, default=0.0)
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--step-lo", type=int, default=0)
    ap.add_argument("--step-hi", type=int, default=10 ** 9)
    ap.add_argument("--town", default="Town12")
    args = ap.parse_args()
    frames = frames_for_dense(args.rid, args.town, args.step_lo, args.step_hi) if args.dense \
        else frames_for(args.rid, args.steps)
    tex = texture01(args)
    print(f"[e5-rc] {len(frames)} frames (steps {[f['step'] for f in frames]})", flush=True)
    if not args.skip_render:
        render_all(args, frames, tex)
    compare(args, frames, tex)


if __name__ == "__main__":
    main()
