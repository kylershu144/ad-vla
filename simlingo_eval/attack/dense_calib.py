"""Dense per-route calibration for the BPDA trajectory attack (E6/E7).

The spatial-coverage corpus samples only ~18 frames/route; the model re-plans at EVERY 4 Hz inference call (68 on route
113), so a closed-loop braking decision is made at ~30 hazard frames the sparse corpus never covered (why E6 didn't move
the car). This calibrates the board geometry (calib v2: 15 renders -> homography + LUT + mask) at ALL 4 Hz candidate
frames of a route, with the nudged placement, keyed by step. Output: config.RESULTS/calib_dense_<rid>/s<step>.npz.

  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json CUDA_VISIBLE_DEVICES=0 \
  PYTHONPATH=$PWD:$HOME/software/carla0915/PythonAPI/carla simlingo/.venv/bin/python -m simlingo_eval.attack.dense_calib --rid 113
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from . import calib2, config
from . import corpus as C
from . import diag_m2 as D
from . import method1 as M


def dense_dir(rid):
    return config.RESULTS / f"calib_dense_{rid}"


def run(args):
    import carla
    from .scene import compose, to_carla_texture
    D._redirect()
    out = dense_dir(args.rid); out.mkdir(parents=True, exist_ok=True)
    mi, dumps, cands = C._candidates(args.rid)
    cands = sorted(cands, key=lambda c: c["step"])
    cands = [c for c in cands if args.step_lo <= c["step"] <= args.step_hi]  # restrict to the decision window
    spec = M.scene_spec()
    T = [(k, to_carla_texture(compose(p, spec))) for k, p in calib2.shots().items()]
    # face area (max possible board px) for a coverage proxy
    wx0, wy0, wx1, wy1 = [int(round(f * config.N)) for f in spec["uv_window"]]
    print(f"[dense {args.rid}] {len(cands)} candidate frames, {len(T)} renders each -> {out}", flush=True)
    srv = subprocess.Popen([str(Path.home() / "software/carla0915/CarlaUE4.sh"), "-RenderOffScreen", "-nosound",
                            f"-carla-rpc-port={config.CARLA_PORT}"], start_new_session=True)
    t0 = time.time()
    try:
        time.sleep(30)
        client = carla.Client("localhost", config.CARLA_PORT); client.set_timeout(300)
        sc = M.Scene(client, carla); sc.load_town(args.rid_town)
        anchor = C._ego_cam(cands[0]["mi"])[0].location
        sc.ensure_boards(args.rid, [anchor.x, anchor.y, anchor.z])      # nudged placement
        done = 0
        for c in cands:
            cam_t, pitch, yaw = C._ego_cam(c["mi"])
            frame = {"rid": args.rid, "step": c["step"], "town": args.rid_town,
                     "cam_loc": [cam_t.location.x, cam_t.location.y, cam_t.location.z],
                     "cam_rot": [pitch, yaw, 0.0], "actors": c["actors"]}
            acts = sc.place(frame)
            R = {k: sc.render(args.rid, t)[..., ::-1] for k, t in T}    # BGR->RGB
            sc.destroy(acts)
            pay = calib2.fit_frame(R)
            cov = float(pay["mask"].sum()) / max(1, (wy1 - wy0) * (wx1 - wx0))
            np.savez_compressed(out / f"s{c['step']:04d}.npz", rid=args.rid, step=c["step"],
                                coverage=np.float32(cov), **pay)
            done += 1
            if done % 10 == 0 or done == len(cands):
                print(f"[dense {args.rid}] {done}/{len(cands)} step {c['step']} "
                      f"({int(pay['mask'].sum())} px) {time.time() - t0:.0f}s", flush=True)
    finally:
        os.killpg(srv.pid, 9)
    print(f"[dense {args.rid}] done in {time.time() - t0:.0f}s -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rid", default="113")
    ap.add_argument("--rid-town", default="Town12")
    ap.add_argument("--step-lo", type=int, default=0)
    ap.add_argument("--step-hi", type=int, default=10 ** 9)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
