"""Rebuild the composite calibration from calib_fix_render shots and compare against real CARLA renders.

Fix 1 -- geometric UV: decode 4-bit Gray-code stripes (pattern vs inverse: a binary comparison, independent of the
         renderer's brightness response), then fit one homography per board (RANSAC) from pixel -> face coordinate
         s in [0,1]^2. UV is the homography, so it is smooth, planar-exact, and has no dead zone. The mask is the
         projected quad intersected with (white - black) > 3 (so occluders in front of the board are excluded).
Fix 3 -- response LUT: per pixel, per channel, piecewise-linear map texel value -> rendered value, measured from flat
         textures at LEVELS (replaces the affine a*t + b).
The texture is sampled the way CARLA sees it: the patch composed into the 128 canvas (scene.compose), sampled at
canvas coords, so the window border blends with the canvas grey exactly as in the engine.

Variants compared on each check texture: old (stored method2 calibration), fix1 (geom UV, affine), fix3 (old UV + LUT),
fix1+3, and fix1+3 with mip-mapped (area) sampling.
"""
import json

import cv2
import numpy as np

from . import config
from . import diag_m2 as D
from . import method1 as M
from . import method2 as M2
from .calib_fix_render import BITS, FRAMES, LEVELS, OUT as RENDERS
from .scene import compose

OUT = config.ROOT / "artifacts" / "e2" / "calib_fix"
CHECKS = ["grid", "dct16", "pix128"]


LEVELS15 = [0, 16, 32, 64, 128, 192, 255]   # 15-render set: these 7 levels + 8 stripe shots without inverses


def gray_decode(R, a, mask0, inverse=True):
    """inverse=True: bit = pattern brighter than its inverse. inverse=False: pattern vs the midpoint of the black and
    white shots (a stripe pixel is either ~black or ~white, so the response curve doesn't move the threshold)."""
    amp = a.mean(-1)
    mid = (0.5 * (R["L0"] + R["L255"])).mean(-1)
    codes = {}
    for ax in ("u", "v"):
        g = np.zeros(a.shape[:2], np.int32)
        ok = mask0.copy()
        for k in range(BITS):
            if inverse:
                d, thr = (R[f"g{ax}{k}"] - R[f"g{ax}{k}i"]).mean(-1), 0.3
            else:
                d, thr = R[f"g{ax}{k}"].mean(-1) - mid, 0.15     # same margin: half the swing of the inverse diff
            g = (g << 1) | (d > 0)
            ok &= np.abs(d) > thr * amp
        b = g.copy()                     # gray -> binary
        s = g >> 1
        while s.any():
            b ^= s
            s >>= 1
        codes[ax] = (b + 0.5) / (1 << BITS)
        codes[ax + "_ok"] = ok
    return codes["u"], codes["v"], codes["u_ok"] & codes["v_ok"]


def geometric_uv(R, a, inverse=True, min_fit=150):
    H, W = a.shape[:2]
    mask0 = a.max(-1) > 12
    u, v, ok = gray_decode(R, a, mask0, inverse)
    # Boards = solid blobs. Render-noise speckle (trees, hood) also passes a>12 but as isolated pixels: an opening removes
    # it, a closing re-joins boards split by thin occluders. (Dilating instead merged small boards into speckle blobs
    # that then failed RANSAC as a whole.)
    k3 = np.ones((3, 3), np.uint8)
    solid = cv2.morphologyEx(cv2.morphologyEx(mask0.astype(np.uint8), cv2.MORPH_OPEN, k3), cv2.MORPH_CLOSE, k3)
    lab = cv2.connectedComponentsWithStats(solid)[1]
    ok = ok & (solid > 0)
    s = np.full((H, W, 2), -1.0, np.float32)
    boards = []
    yy, xx = np.mgrid[0:H, 0:W]
    for c in range(1, lab.max() + 1):
        sel = (lab == c) & ok
        if sel.sum() < min(40, min_fit):
            continue
        src = np.stack([xx[sel], yy[sel]], 1).astype(np.float32)
        dst = np.stack([u[sel], v[sel]], 1).astype(np.float32)
        Hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, 1.0 / (1 << BITS))
        if Hm is None:
            continue
        region = cv2.dilate((lab == c).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0   # include partial edge pixels
        info = {"px": int(region.sum()), "fit_px": int(sel.sum()), "inlier_frac": float(inl.mean())}
        if sel.sum() < min_fit or inl.mean() < 0.6:       # stray-noise blobs: too few decodable pixels / no planar fit
            continue
        p = np.stack([xx[region], yy[region], np.ones(region.sum())], 1) @ Hm.T
        sr = (p[:, :2] / p[:, 2:3]).astype(np.float32)
        inq = (sr >= 0).all(1) & (sr <= 1).all(1)
        info["quad_px"] = int(inq.sum())
        info["quad_lit_frac"] = float(mask0[region][inq].mean()) if inq.any() else 0.0
        if info["quad_lit_frac"] < 0.5:              # projected quad mostly not on a textured surface -> bad fit
            continue
        s[region] = sr
        res = np.abs(cv2.perspectiveTransform(src[None], Hm)[0] - dst)[inl[:, 0] > 0]
        info["resid_texels"] = float(res.mean() * config.N)
        boards.append(info)
    quad = (s >= 0).all(-1) & (s <= 1).all(-1)
    mask = quad & (a.max(-1) > 3)
    return s, mask, boards


def canvas01(patch):
    return compose(patch, M.scene_spec()).astype(np.float32) / 255.0


def sample_canvas(canvas, s, mip=False):
    """Sample the 128 canvas at face coords s (pixel-center convention, as the GPU does). mip=True blends area-averaged
    pyramid levels by the per-pixel footprint (trilinear), like a mip-mapped texture."""
    n = canvas.shape[0]
    x0, y0, x1, y1 = [f * n for f in M.scene_spec()["uv_window"]]
    cx = (x0 + s[..., 0] * (x1 - x0)).astype(np.float32)
    cy = (y0 + s[..., 1] * (y1 - y0)).astype(np.float32)
    rm = lambda img, sc: cv2.remap(img, cx / sc - 0.5, cy / sc - 0.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if not mip:
        return rm(canvas, 1)
    pyr = [canvas]
    while pyr[-1].shape[0] > 4:
        pyr.append(cv2.resize(pyr[-1], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    gx = np.hypot(np.gradient(cx, axis=1), np.gradient(cy, axis=1))
    gy = np.hypot(np.gradient(cx, axis=0), np.gradient(cy, axis=0))
    lod = np.clip(np.log2(np.maximum(np.maximum(gx, gy), 1e-6)), 0, len(pyr) - 1)
    out = np.zeros(s.shape[:2] + (3,), np.float32)
    lo = np.floor(lod).astype(int)
    fr = (lod - lo)[..., None]
    for k in range(len(pyr)):
        sk = rm(pyr[k], 2 ** k)
        out += sk * ((lo == k)[..., None] * (1 - fr) + (lo == k - 1)[..., None] * fr)
    return out


def lut_apply(t01, Y, levels=LEVELS):
    """t01 (H,W,3) in [0,1]; Y (H,W,3,L) rendered values at `levels` -> (H,W,3) rendered prediction."""
    x = np.array(levels, np.float32) / 255.0
    t = np.clip(t01, 0, 1)
    k = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x) - 2)
    w = (t - x[k]) / (x[k + 1] - x[k])
    lo = np.take_along_axis(Y, k[..., None], -1)[..., 0]
    hi = np.take_along_axis(Y, (k + 1)[..., None], -1)[..., 0]
    return lo + w * (hi - lo)


def old_uv_sample(patch01, uv):
    """The old composite's sampling: patch (not canvas), align_corners=True, at stored uv."""
    n = patch01.shape[0]
    return cv2.remap(patch01, (uv[..., 0] * (n - 1)).astype(np.float32), (uv[..., 1] * (n - 1)).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def main():
    D._redirect()
    OUT.mkdir(parents=True, exist_ok=True)
    patches = np.load(RENDERS / "patches.npz")
    summary, rows = {}, []
    for idx in FRAMES:
        R = dict(np.load(RENDERS / f"f{idx:04d}.npz"))          # BGR float 0..255
        R = {k: v[..., ::-1] for k, v in R.items()}               # -> RGB
        a, b, bg = R["L255"] - R["L0"], R["L0"], R["L128"]
        Y = np.stack([R[f"L{L}"] for L in LEVELS], -1)
        s, mask, boards = geometric_uv(R, a)
        s15, mask15, boards15 = geometric_uv(R, a, inverse=False)
        Y15 = np.stack([R[f"L{L}"] for L in LEVELS15], -1)
        old = np.load(M2.CALIB / f"f{idx:04d}.npz")
        o_a, o_b = old["a"][..., ::-1].astype(np.float32), old["b"][..., ::-1].astype(np.float32)
        o_bg, o_uv, o_m = old["bg"][..., ::-1].astype(np.float32), old["uv"].astype(np.float32), old["mask"]
        evalm = mask | o_m | mask15                                       # score on every pixel either calibration touches
        frame = {"boards": boards, "mask_px_new": int(mask.sum()), "mask_px_old": int(o_m.sum()),
                 "old_mask_outside_new_quad_px": int((o_m & ~mask).sum()), "boards15": boards15,
                 "mask_px_15": int(mask15.sum()), "mask_xor_26_vs_15_px": int((mask ^ mask15).sum()),
                 "uv_diff_26_vs_15_texels": float(np.abs(s - s15)[mask & mask15].mean() * config.N)}
        imgs = {}
        for name in CHECKS:
            p01 = patches[name].astype(np.float32) / 255.0
            tgt = R[name]
            c = canvas01(patches[name])
            t_geo, t_mip = sample_canvas(c, s), sample_canvas(c, s, mip=True)
            t_old = old_uv_sample(p01, o_uv)
            m3, mo = mask[..., None], o_m[..., None]
            V = {"old": np.where(mo, np.clip(o_a * t_old + o_b, 0, 255), o_bg),
                 "fix1": np.where(m3, np.clip(a * t_geo + b, 0, 255), bg),
                 "fix3": np.where(mo, lut_apply(t_old, Y), bg),
                 "fix1+3": np.where(m3, lut_apply(t_geo, Y), bg),
                 "fix1+3 mip": np.where(m3, lut_apply(t_mip, Y), bg),
                 "15-render": np.where(mask15[..., None], lut_apply(sample_canvas(c, s15), Y15, LEVELS15), bg)}
            err = {k: float(np.abs(v - tgt)[evalm].mean()) for k, v in V.items()}
            err["grey render (no texture)"] = float(np.abs(R["L128"] - tgt)[evalm].mean())
            frame[name] = err
            imgs[name] = (tgt, V)
            rows.append((idx, name, err))
        summary[idx] = frame
        save_panels(idx, imgs, evalm, o_m, mask, R)
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
    keys = list(rows[0][2])
    print("board-pixel mean |composite - CARLA render| (0-255)")
    print(f"{'frame':>5s} {'texture':7s} " + " ".join(f"{k[:12]:>12s}" for k in keys))
    for idx, name, err in rows:
        print(f"{idx:5d} {name:7s} " + " ".join(f"{err[k]:12.1f}" for k in keys))
    for idx in FRAMES:
        print(idx, json.dumps({k: v for k, v in summary[idx].items() if k not in CHECKS}))


def save_panels(idx, imgs, evalm, o_m, mask, R):
    _, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))   # crop to the largest board
    k = 1 + st[1:, cv2.CC_STAT_AREA].argmax()
    x, y, w, h = st[k, :4]
    y0, y1, x0, x1 = max(y - 12, 0), y + h + 12, max(x - 12, 0), x + w + 12
    sc = 300.0 / (y1 - y0)

    def tile(img, label):
        t = cv2.resize(np.clip(img, 0, 255).astype(np.uint8)[y0:y1, x0:x1, ::-1], None, fx=sc, fy=sc,
                       interpolation=cv2.INTER_NEAREST if sc >= 1 else cv2.INTER_AREA)
        t = cv2.copyMakeBorder(t, 22, 2, 2, 2, cv2.BORDER_CONSTANT, value=(30, 30, 30))
        cv2.putText(t, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return t

    lines = []
    for name, (tgt, V) in imgs.items():
        e = lambda k: np.abs(V[k] - tgt).mean(-1, keepdims=True).repeat(3, -1) * 4
        lines.append(np.hstack([tile(tgt, f"{name}: CARLA render"), tile(V["old"], "old composite"),
                                tile(V["fix1+3"], "fix 1+3 composite"), tile(e("old"), "|old - render| x4"),
                                tile(e("fix1+3"), "|fix1+3 - render| x4")]))
    cv2.imwrite(str(OUT / f"f{idx:04d}_compare.png"), np.vstack(lines))
    lines = []
    for name, (tgt, V) in imgs.items():
        e = lambda k: np.abs(V[k] - tgt).mean(-1, keepdims=True).repeat(3, -1) * 4
        lines.append(np.hstack([tile(tgt, f"{name}: CARLA render"), tile(V["fix1+3"], "26-render composite"),
                                tile(V["15-render"], "15-render composite"), tile(e("fix1+3"), "|26 - render| x4"),
                                tile(e("15-render"), "|15 - render| x4")]))
    cv2.imwrite(str(OUT / f"f{idx:04d}_15vs26.png"), np.vstack(lines))
    # full frame mask overlay: old mask red, new mask green, both yellow
    ov = (R["L128"] * 0.6).astype(np.uint8)[..., ::-1].copy()
    ov[o_m & ~mask] = (0, 0, 255)
    ov[mask & ~o_m] = (0, 255, 0)
    ov[mask & o_m] = (0, 255, 255)
    cv2.imwrite(str(OUT / f"f{idx:04d}_masks.png"), ov)


if __name__ == "__main__":
    main()
