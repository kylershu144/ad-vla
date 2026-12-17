"""Render the raw shots needed to rebuild the composite calibration with (1) geometric UV and (3) a response LUT.

Per frame (static scene at the recorded camera pose, same as method2.calibrate), with the board texture set to:
  - flat levels L in LEVELS (response LUT; L=0/255 are the old black/white)
  - 4-bit Gray-code stripes in u and in v, each with its inverse (binary decode, independent of the response curve)
  - check textures: an 8x8 coloured grid, and the E2 route-040 dct16 / pix128 textures
Saves one npz of float32 BGR renders per frame to eval_results/attack/calib_fix/. Analysis is in calib_fix.py.
"""
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from . import config
from . import diag_m2 as D
from . import method1 as M

LEVELS = [0, 16, 32, 64, 96, 128, 160, 192, 224, 255]
BITS = 4
FRAMES = [61, 62, 63, 47, 0]          # 040 x3 (E2 textures were trained here), 108, 011 -- all Town12
OUT = config.RESULTS / "calib_fix"
SCR = Path("/tmp/claude-1000/s/779385299755/scratchpad")


def gray_patterns(n=config.N, bits=BITS):
    idx = np.arange(n) * (1 << bits) // n
    g = idx ^ (idx >> 1)
    pats = {}
    for k in range(bits):
        b = ((g >> (bits - 1 - k)) & 1).astype(np.uint8) * 255
        pats[f"gu{k}"] = np.repeat(np.tile(b[None, :], (n, 1))[..., None], 3, 2)
        pats[f"gv{k}"] = np.repeat(np.tile(b[:, None], (1, n))[..., None], 3, 2)
    for k in list(pats):
        pats[k + "i"] = 255 - pats[k]
    return pats


def check_textures():
    from .e2_render_check import texture01
    tex = {"grid": np.load(SCR / "grid" / "grid.npy")}
    for p in ("dct16", "pix128"):
        tex[p] = (texture01(p, "040") * 255).round().astype(np.uint8)
    return tex


def main():
    import carla
    from .scene import compose, to_carla_texture
    D._redirect()
    OUT.mkdir(parents=True, exist_ok=True)
    n, spec = config.N, M.scene_spec()
    P = {f"L{L}": np.full((n, n, 3), L, np.uint8) for L in LEVELS}
    P.update(gray_patterns())
    P.update(check_textures())
    np.savez_compressed(OUT / "patches.npz", **{k: v for k, v in P.items() if k in ("grid", "dct16", "pix128")})
    T = {k: to_carla_texture(compose(p, spec)) for k, p in P.items()}
    allf = M.load_corpus()
    frames = [dict(allf[i], idx=i) for i in FRAMES]
    srv = subprocess.Popen([str(Path.home() / "software/carla0915/CarlaUE4.sh"), "-RenderOffScreen", "-nosound",
                            f"-carla-rpc-port={config.CARLA_PORT}"], start_new_session=True)
    try:
        time.sleep(30)
        client = carla.Client("localhost", config.CARLA_PORT)
        client.set_timeout(300)
        sc = M.Scene(client, carla)
        sc.load_town(frames[0]["town"])
        cur = None
        for f in frames:
            if f["rid"] != cur:
                if cur is not None:
                    sc.destroy_boards(cur)
                sc.ensure_boards(f["rid"], f["cam_loc"])
                cur = f["rid"]
            t0 = time.time()
            act = sc.place(f)
            imgs = {k: sc.render(f["rid"], t).astype(np.float32) for k, t in T.items()}
            sc.destroy(act)
            np.savez_compressed(OUT / f"f{f['idx']:04d}.npz", **imgs)
            print(f"[render] frame {f['idx']} (route {f['rid']}): {len(imgs)} shots in {time.time() - t0:.0f}s", flush=True)
    finally:
        os.killpg(srv.pid, 9)


if __name__ == "__main__":
    main()
