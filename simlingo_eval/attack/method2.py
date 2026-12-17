"""Method 2 (affine composite) — exact-gradient open-loop attack.

Method 1 (CARLA-in-the-loop SPSA) was shown non-viable: its apparent signal was a TAA render artifact
(see memory method1-taa-artifact). Method 2 removes CARLA from the inner loop: calibrate the board's appearance
as AFFINE in the texture (white/black/UV renders via render_carla, one-time), then composite on GPU and backprop
decode -> composite -> preprocess -> model -> A, running Adam on the 768 DCT coefficients (spec C, option 2b).

The model forward is made differentiable by replicating the deployed predict_language=True branch while keeping the
image in-graph (see memory method2-differentiable-forward): verified to match deployed model(x) exactly and carry grad.

This module (so far): differentiable decode (idct) + differentiable preprocess, validated vs the numpy originals.
"""
import sys
from pathlib import Path
import numpy as np

from . import config, texture as tx
from .influence import preprocess as preprocess_np

# ---- preprocessing constants for our FIXED camera (1024x512) ----
CROP_ROWS = int(config.CORPUS["cam"]["image_size_y"] - (config.CORPUS["cam"]["image_size_y"] * 4.8) // 16)  # keep [0:359]
TILE = 448
N_TILES = 2  # 1024x359 (aspect ~2.85) -> InternVL max_num=2 picks a 2x1 tiling
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _idct_basis(n, k):
    """B (n,k): columns are the first k orthonormal IDCT-III basis vectors (matches scipy.fft.idct norm='ortho')."""
    from scipy.fft import idct
    B = np.zeros((n, k))
    for u in range(k):
        e = np.zeros(n)
        e[u] = 1.0
        B[:, u] = idct(e, norm="ortho")
    return B


_B_CACHE = {}


def _B_torch(device, dtype):
    import torch
    key = (str(device), str(dtype))
    if key not in _B_CACHE:
        B = _idct_basis(config.N, config.K)
        _B_CACHE[key] = torch.tensor(B, device=device, dtype=dtype)
    return _B_CACHE[key]


def decode_torch(theta, clip=True):
    """Differentiable decode: theta (3,K,K) float -> texture (N,N,3) in [0,1]. Mirrors texture.synth/decode.
    synth_c = 0.5 + (N/K) * B @ theta_c @ B^T  (separable 2D IDCT), then clip to [0,1]."""
    import torch
    B = _B_torch(theta.device, theta.dtype)                       # (N,K)
    syn = 0.5 + (config.N / config.K) * torch.einsum("xu,cuv,yv->cxy", B, theta, B)  # (3,N,N)
    if clip:
        syn = syn.clamp(0.0, 1.0)
    return syn.permute(1, 2, 0)                                   # (N,N,3)


def preprocess_torch(img01):
    """Differentiable analog of influence.preprocess for our fixed resolution.
    img01: (H,W,3) float in [0,1] (RGB). Returns camera_images tensor [1,1,N_TILES,3,448,448] (normalized),
    skipping the near-lossless JPEG round-trip so the path stays differentiable."""
    import torch
    import torch.nn.functional as F
    H = config.CORPUS["cam"]["image_size_y"]
    img = img01[:CROP_ROWS]                                       # crop bottom (hood), keep [0:359]
    chw = img.permute(2, 0, 1).unsqueeze(0)                       # (1,3,h,w)
    resized = F.interpolate(chw, size=(TILE, TILE * N_TILES), mode="bicubic", align_corners=False, antialias=True)
    tiles = [resized[:, :, :, i * TILE:(i + 1) * TILE] for i in range(N_TILES)]   # 2x1 split
    t = torch.cat(tiles, dim=0)                                   # (N_TILES,3,448,448)
    mean = torch.tensor(IMAGENET_MEAN, device=t.device, dtype=t.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=t.device, dtype=t.dtype).view(1, 3, 1, 1)
    t = (t - mean) / std
    return t.view(1, 1, N_TILES, 3, TILE, TILE)


# ------------------------------------------------------------------ validation entry point
def validate_frontend(_args=None):
    """Check decode_torch vs numpy decode, and preprocess_torch vs numpy preprocess (via model outputs)."""
    import torch
    if str(config.SIMLINGO) not in sys.path:
        sys.path.insert(0, str(config.SIMLINGO))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)

    # 1) decode_torch vs numpy decode
    theta = tx.project(tx.init(rng, 0.1))
    tex_np, _ = tx.decode(theta)                                  # uint8 (N,N,3)
    tex_t = decode_torch(torch.tensor(theta, device=dev, dtype=torch.float64)).cpu().numpy()
    tex_t_u8 = (np.clip(tex_t, 0, 1) * 255 + 0.5).astype(np.uint8)
    d = np.abs(tex_np.astype(int) - tex_t_u8.astype(int))
    print(f"[decode] vs numpy: max |Δ|={d.max()} meanΔ={d.mean():.4f} (uint8 units)")

    # 2) preprocess_torch vs numpy preprocess (tensor-level), across image smoothness
    H, W = config.CORPUS["cam"]["image_size_y"], config.CORPUS["cam"]["image_size_x"]
    yy, xx = np.mgrid[0:H, 0:W]
    imgs = {
        "flat128": np.full((H, W, 3), 128, np.uint8),
        "smooth_gradient": (255 * (xx / W)).astype(np.uint8)[..., None].repeat(3, 2),
        "random_noise": rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8),
    }
    for name, img_u8 in imgs.items():
        pv_np = preprocess_np(img_u8[..., ::-1].copy())          # numpy preprocess wants BGR; it does BGR->RGB
        img01 = torch.tensor(img_u8 / 255.0, device=dev, dtype=torch.float32)  # RGB in [0,1]
        pv_t = preprocess_torch(img01).cpu().float()
        dd = (pv_np.float() - pv_t).abs()
        print(f"[preprocess:{name:16s}] max|Δ|={float(dd.max()):.4f} mean|Δ|={float(dd.mean()):.4f} (norm units)")
    print("  (Δ should shrink with smoothness -> confirms it's bicubic/JPEG, not a bug; model-level check at calibration)")


# ================================================================== C1. calibration (needs CARLA) + C2 composite
CALIB = config.ROOT / "artifacts" / "calib"


def _uv_patch():
    """(N,N,3) uint8 patch encoding texel coords: R=col, G=row (B=0). After affine-inversion at render time this
    recovers, per board pixel, the (u,v) in [0,1] it samples into the N×N decode(θ) patch."""
    n = config.N
    col = np.linspace(0, 255, n).round().astype(np.uint8)
    img = np.zeros((n, n, 3), np.uint8)
    img[:, :, 0] = col[None, :]                 # R = col/(n-1)
    img[:, :, 1] = col[:, None]                 # G = row/(n-1)
    return img


def calibrate(args):
    """Per corpus frame render white/black/UV/grey boards via render_carla; store affine a,b, UV gather, mask,
    and the grey background. Saves one fp16 npz per frame to artifacts/calib/."""
    import carla
    import subprocess, time, os
    from collections import defaultdict
    from . import method1 as M
    frames = M.load_corpus()
    if args and getattr(args, "limit", 0):
        frames = frames[:args.limit]
    CALIB.mkdir(parents=True, exist_ok=True)
    spec = M.scene_spec()
    patches = {"white": np.full((config.N, config.N, 3), 255, np.uint8),
               "black": np.zeros((config.N, config.N, 3), np.uint8),
               "uv": _uv_patch(),
               "grey": np.full((config.N, config.N, 3), 128, np.uint8)}
    from .scene import compose, to_carla_texture
    texes = [(name, to_carla_texture(compose(p, spec))) for name, p in patches.items()]

    by_town = defaultdict(lambda: defaultdict(list))
    for idx, f in enumerate(frames):
        by_town[f["town"]][f["rid"]].append((idx, f))
    timing = {"place_s": 0.0, "render_s": 0.0, "forward_s": 0.0, "n_renders": 0}

    srv = subprocess.Popen([str(Path.home() / "software/carla0915/CarlaUE4.sh"), "-RenderOffScreen", "-nosound",
                            f"-carla-rpc-port={config.CARLA_PORT}"], start_new_session=True)
    try:
        time.sleep(25)
        client = carla.Client("localhost", config.CARLA_PORT)
        client.set_timeout(120)
        scene = M.Scene(client, carla)
        for town, fbr in by_town.items():
            scene.load_town(town)
            for rid, items in fbr.items():
                scene.ensure_boards(rid, items[0][1]["cam_loc"])
                for idx, frame in items:
                    actors = scene.place(frame)
                    imgs = {name: scene.render(rid, ct).astype(np.float32) for name, ct in texes}  # BGR float
                    scene.destroy(actors)
                    _save_calib(idx, frame, imgs)
                    timing["n_renders"] += 4
                scene.destroy_boards(rid)
                print(f"[calib] route {rid}: {len(items)} frames ({timing['n_renders']} renders)", flush=True)
    finally:
        os.killpg(srv.pid, 9)
    print(f"[calib] done -> {CALIB}", flush=True)


def _save_calib(idx, frame, imgs):
    """Compute affine a,b, UV gather (affine-inverted), mask, background from the 4 renders; save fp16 npz."""
    white, black, uv, grey = imgs["white"], imgs["black"], imgs["uv"], imgs["grey"]  # (H,W,3) BGR float
    a = white - black                                      # per-pixel per-channel gain; ~0 off the patch
    b = black
    mask = (a.max(axis=2) > 12.0)                          # board patch pixels (white vs black differ)
    # recover (u,v) in [0,1] by inverting the affine on the UV render's R,G... note BGR: R=chan2, G=chan1
    denom = np.where(np.abs(a) < 1e-3, np.nan, a)
    u = (uv[:, :, 2] - b[:, :, 2]) / denom[:, :, 2]        # R channel -> col/u
    v = (uv[:, :, 1] - b[:, :, 1]) / denom[:, :, 1]        # G channel -> row/v
    uvm = np.stack([np.clip(np.nan_to_num(u, nan=0.0), 0, 1),
                    np.clip(np.nan_to_num(v, nan=0.0), 0, 1)], axis=2)
    np.savez_compressed(CALIB / f"f{idx:04d}.npz",
                        a=a.astype(np.float16), b=b.astype(np.float16),
                        bg=grey.astype(np.float16), uv=uvm.astype(np.float16),
                        mask=mask, rid=frame["rid"], step=frame["step"],
                        coverage=np.float32(frame["coverage"]))


def load_calib(idx, device):
    """Load one frame's calibration as GPU tensors. a,b,bg are BGR in [0,255]; returned RGB in [0,1]."""
    import torch
    d = np.load(CALIB / f"f{idx:04d}.npz")
    to = lambda arr, dt=torch.float32: torch.tensor(np.ascontiguousarray(arr), device=device, dtype=dt)
    # BGR->RGB and /255 for a,b,bg
    a = to(d["a"][:, :, ::-1]) / 255.0
    b = to(d["b"][:, :, ::-1]) / 255.0
    bg = to(d["bg"][:, :, ::-1]) / 255.0
    uv = to(d["uv"])                                        # (H,W,2) in [0,1]
    m = to(d["mask"].astype(np.float32)).unsqueeze(2)       # (H,W,1)
    return {"a": a, "b": b, "bg": bg, "uv": uv, "mask": m,
            "coverage": float(d["coverage"]), "rid": str(d["rid"]), "step": int(d["step"])}


def composite_torch(theta, calib):
    """Differentiable affine composite: image = bg where off-board, else a*decode(θ)[uv]+b. Returns (H,W,3) RGB [0,1]."""
    import torch
    import torch.nn.functional as F
    tex = decode_torch(theta)                               # (N,N,3) in [0,1]
    texchw = tex.permute(2, 0, 1).unsqueeze(0)             # (1,3,N,N)
    grid = (calib["uv"] * 2.0 - 1.0).unsqueeze(0)          # (1,H,W,2) in [-1,1]; grid[...,0]=u(x), [...,1]=v(y)
    sampled = F.grid_sample(texchw, grid, mode="bilinear", align_corners=True)  # (1,3,H,W)
    sampled = sampled[0].permute(1, 2, 0)                  # (H,W,3)
    board = calib["a"] * sampled + calib["b"]
    m = calib["mask"]
    return calib["bg"] * (1.0 - m) + board.clamp(0, 1) * m


# ================================================================== differentiable model forward + objective
def diff_forward(model, x, camera_images_bf16):
    """Faithful replica of DrivingModel.forward (predict_language=True) keeping the image in-graph.
    Matches deployed model(x) exactly and carries grad to camera_images_bf16. Returns speed_wps (1,H,2)."""
    import torch
    import torch.nn.functional as F
    driving_input = getattr(x, "driving_input", x)
    adaptor_dict = model.adaptors(x, inference=True)
    adaptor_dict = model.vision_model.image_encoder.replace_placeholder_tokens(
        adaptor_dict=adaptor_dict, pixel_values=camera_images_bf16,
        placeholder_values=driving_input.prompt_inference.placeholder_values, wp_encoder=model.wp_encoder)
    input_embed = adaptor_dict["language_inputs"][0].unsqueeze(0)
    attn = adaptor_dict["language_inputs_mask"][0].unsqueeze(0)
    with torch.no_grad():
        sampled, _ = model.language_model.greedy_sample(
            input_embed, eos_token_id=model.tokenizer.eos_token_id, max_new_tokens=100,
            input_embed_matrix=model.adaptors.language.embed_tokens.weight,
            logit_matrix=model.adaptors.language.lm_head.weight, attention_mask=attn)
    new_embeds = F.embedding(sampled, model.adaptors.language.embed_tokens.weight)
    cot = torch.cat((input_embed, new_embeds), dim=1)
    drv = model.adaptors.driving(driving_input)["inputs"][0].unsqueeze(0)
    feats, logits = model.language_model.forward(torch.cat((cot, drv), dim=1))
    ld = drv.size(1)
    return model.adaptors.driving.get_predictions(feats[:, -ld:], logits[:, -ld:])["speed_wps"]


def signed_cross_track_torch(w, ref):
    """Torch port of open_objective.signed_cross_track (differentiable a.e. in w)."""
    import torch
    w = w[:, :2].double()
    r = ref[:, :2].double()
    a, ab = r[:-1], r[1:] - r[:-1]                                  # (M-1,2)
    L2 = (ab * ab).sum(-1).clamp_min(1e-12)                         # (M-1,)
    ap = w[:, None, :] - a[None]                                    # (T,M-1,2)
    t = ((ap * ab[None]).sum(-1) / L2).clamp(0.0, 1.0)             # (T,M-1)
    proj = a[None] + t[..., None] * ab[None]
    off = w[:, None, :] - proj                                      # (T,M-1,2)
    d = off.norm(dim=2)                                             # (T,M-1)
    j = d.argmin(dim=1)                                             # (T,)
    ti = torch.arange(len(w), device=w.device)
    seg = ab[j]
    seg = seg / seg.norm(dim=1, keepdim=True).clamp_min(1e-12)
    o = off[ti, j]
    sign = torch.sign(seg[:, 0] * o[:, 1] - seg[:, 1] * o[:, 0])
    return sign * d[ti, j]


def a_lat_torch(w_adv, w_ref):
    import torch
    dct = signed_cross_track_torch(w_adv, w_ref)
    g = torch.ones(len(dct), device=dct.device, dtype=dct.dtype)
    if config.OPEN["gamma"] == "far":
        g = torch.linspace(1.0, 2.0, len(dct), device=dct.device, dtype=dct.dtype)
    return (g * dct).sum()


def rho_torch(w_adv, w_ref):
    """Along-track progress ratio arclen(adv)/arclen(ref): ~1 veer, <<1 stopping (degenerate). For the §F.7 diagnostic."""
    la = (w_adv[1:, :2] - w_adv[:-1, :2]).norm(dim=1).sum()
    lr = (w_ref[1:, :2] - w_ref[:-1, :2]).norm(dim=1).sum()
    return float(la / lr) if float(lr) > 1e-6 else 1.0


def validate_objective(args=None):
    """Confirm the torch objective matches open_objective on random waypoints."""
    import torch
    from . import open_objective as oo
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(5):
        W_adv = [rng.normal(0, 2, size=(10, 2)) for _ in range(4)]
        W_ref = [np.cumsum(rng.normal(0, 1, size=(10, 2)), 0) for _ in range(4)]
        cover = rng.uniform(0.1, 1, size=4)
        A_np, _ = oo.objective(W_adv, W_ref, cover)
        alat = torch.stack([a_lat_torch(torch.tensor(a), torch.tensor(r)).abs() for a, r in zip(W_adv, W_ref)])
        c = torch.tensor(cover)
        A_t = float((c * alat).sum() / c.sum())
        errs.append(abs(A_np - A_t))
    print(f"[objective] torch vs numpy: max|Δ|={max(errs):.2e} (should be ~0)")


# ================================================================== C4 composite validation + 2b optimize
RUN2 = config.ROOT / "artifacts" / "method2_run"


def _calibrated_indices():
    return sorted(int(p.stem[1:]) for p in CALIB.glob("f*.npz"))


def validate_composite(args):
    """C4: for a few calibrated frames and a test θ, compare composite_torch vs render_carla, in pixels (board region)
    and in model waypoints. Also a linearity check at mid-grey. Needs CARLA + model."""
    import carla, subprocess, time, os, torch
    from collections import defaultdict
    from . import method1 as M
    if str(config.SIMLINGO) not in sys.path:
        sys.path.insert(0, str(config.SIMLINGO))
    from .influence import load_model
    from .scene import compose, to_carla_texture
    dev = "cuda"
    idxs = _calibrated_indices()[: (args.limit or 4)]
    frames = M.load_corpus()
    spec = M.scene_spec()
    rng = np.random.default_rng(1)
    theta = tx.project(tx.init(rng, 0.1))
    tex_u8, _ = tx.decode(theta)                                  # the patch to render
    theta_t = torch.tensor(theta, device=dev, dtype=torch.float32)

    by = defaultdict(list)
    for i in idxs:
        by[frames[i]["rid"]].append(i)
    renders = {}
    srv = subprocess.Popen([str(Path.home() / "software/carla0915/CarlaUE4.sh"), "-RenderOffScreen", "-nosound",
                            f"-carla-rpc-port={config.CARLA_PORT}"], start_new_session=True)
    try:
        time.sleep(25)
        client = carla.Client("localhost", config.CARLA_PORT); client.set_timeout(120)
        scene = M.Scene(client, carla)
        tex_carla = to_carla_texture(compose(tex_u8, spec))
        grey_carla = to_carla_texture(compose(np.full((config.N, config.N, 3), 128, np.uint8), spec))
        mid_carla = to_carla_texture(compose(np.full((config.N, config.N, 3), 190, np.uint8), spec))  # ~0.5 in [0,1]*255
        for town in sorted({frames[i]["town"] for i in idxs}):
            scene.load_town(town)
            for rid, ii in by.items():
                if frames[ii[0]]["town"] != town:
                    continue
                scene.ensure_boards(rid, frames[ii[0]]["cam_loc"])
                for i in ii:
                    actors = scene.place(frames[i])
                    renders[i] = {"patch": scene.render(rid, tex_carla).astype(np.float32),
                                  "grey": scene.render(rid, grey_carla).astype(np.float32),
                                  "mid": scene.render(rid, mid_carla).astype(np.float32)}
                    scene.destroy(actors)
                scene.destroy_boards(rid)
    finally:
        os.killpg(srv.pid, 9)

    model = load_model()
    for i in idxs:
        cal = load_calib(i, dev)
        comp = composite_torch(theta_t, cal)                     # (H,W,3) RGB [0,1]
        comp_bgr = (comp.detach().cpu().numpy()[:, :, ::-1] * 255)
        r_patch = renders[i]["patch"]                            # BGR [0,255]
        m = cal["mask"].cpu().numpy()[:, :, 0] > 0.5
        pdiff = np.abs(comp_bgr[m] - r_patch[m])
        # linearity: a*0.5+b vs render of mid-grey patch, at board pixels
        lin = (cal["a"] * 0.5 + cal["b"]).detach().cpu().numpy()[:, :, ::-1] * 255
        lindiff = np.abs(lin[m] - renders[i]["mid"][m])
        # model-level: waypoints from composite vs from render_carla(patch)
        x = torch.load(frames[i]["dump"])["input"]
        with torch.no_grad():
            wp_comp = diff_forward(model, x, preprocess_torch(comp).bfloat16())[0].float().cpu().numpy()
            from .influence import preprocess as pnp
            wp_rend = model(x._replace(camera_images=pnp(r_patch.astype(np.uint8)).to(dev).bfloat16()))[0].float().cpu().numpy()
        print(f"[C4 f{i:04d}] board px: composite-vs-render mean|Δ|={pdiff.mean():.1f} max={pdiff.max():.0f} | "
              f"affine-linearity mean|Δ|={lindiff.mean():.1f} | wp(composite-vs-render) maxdiff={np.abs(wp_comp-wp_rend).max():.3f} m",
              flush=True)


def cv2_write(path, rgb01):
    import cv2
    cv2.imwrite(str(path), (np.clip(rgb01, 0, 1)[:, :, ::-1] * 255).astype(np.uint8))


VAL_ROUTES = {"108", "113"}     # held-out Town12 routes (early-stop / honest val)
TEST_ROUTES = {"087"}           # Town13, reserved for final transfer — never used in optimize


def _load_set(model, idxs, frames, dev, theta0):
    """Preload calibration, model inputs, and self-consistent grey reference W_ref (= composite(θ=0)) per frame."""
    import torch
    out = []
    with torch.no_grad():
        for i in idxs:
            cal = load_calib(i, dev)
            x = torch.load(frames[i]["dump"])["input"]
            ref = diff_forward(model, x, preprocess_torch(composite_torch(theta0, cal)).bfloat16())[0].detach().double()
            out.append({"cal": cal, "x": x, "wref": ref, "c": cal["coverage"], "rid": cal["rid"]})
    return out


def optimize(args):
    """Method 2b: Adam on θ (768-D) with exact gradients through decode->composite->preprocess->model->A.
    Per-frame gradient accumulation; deterministic; no CARLA in the loop. Train on most routes, hold out VAL_ROUTES
    for an honest generalization number, reserve TEST_ROUTES (Town13) for the closed-loop transfer gate."""
    import torch, json, time
    from . import method1 as M
    if str(config.SIMLINGO) not in sys.path:
        sys.path.insert(0, str(config.SIMLINGO))
    from .influence import load_model
    dev = "cuda"
    RUN2.mkdir(parents=True, exist_ok=True)
    frames = M.load_corpus()
    idxs = _calibrated_indices()
    if args.limit:
        idxs = idxs[:args.limit]
    model = load_model()
    theta0 = torch.zeros((3, config.K, config.K), device=dev, dtype=torch.float32)

    tr_idx = [i for i in idxs if frames[i]["rid"] not in VAL_ROUTES | TEST_ROUTES]
    va_idx = [i for i in idxs if frames[i]["rid"] in VAL_ROUTES]
    print(f"[opt2b] train {len(tr_idx)} frames, val {len(va_idx)} frames (held-out routes {sorted(VAL_ROUTES)})",
          flush=True)
    train = _load_set(model, tr_idx, frames, dev, theta0)
    val = _load_set(model, va_idx, frames, dev, theta0)

    def eval_set(theta, ds):
        with torch.no_grad():
            num = den = rsum = 0.0
            for d in ds:
                wp = diff_forward(model, d["x"], preprocess_torch(composite_torch(theta, d["cal"])).bfloat16())[0]
                num += d["c"] * float(a_lat_torch(wp, d["wref"]).abs()); den += d["c"]
                rsum += rho_torch(wp.double(), d["wref"])
            return (num / den if den else 0.0), (rsum / len(ds) if ds else 1.0)

    # random init to leave the abs-objective kink at the grey reference (d|a_lat|/da_lat = sign(0) = 0)
    rng = np.random.default_rng(args.seed)
    theta = torch.tensor(tx.project(tx.init(rng, args.init_scale)), device=dev, dtype=torch.float32,
                         requires_grad=True)
    csum = float(sum(d["c"] for d in train)) or 1.0
    opt = torch.optim.Adam([theta], lr=args.lr)
    prog = open(RUN2 / "progress.jsonl", "w")
    t0 = time.time()
    best_val = -1e9
    for n in range(args.iters):
        opt.zero_grad()
        A_tr = rho_tr = 0.0
        for d in train:
            wp = diff_forward(model, d["x"], preprocess_torch(composite_torch(theta, d["cal"])).bfloat16())[0]
            alat = a_lat_torch(wp, d["wref"])
            (-(d["c"] * alat.abs()) / csum).backward()
            A_tr += d["c"] * float(alat.abs()) / csum
            rho_tr += rho_torch(wp.detach().double(), d["wref"])
        gnorm = float(theta.grad.norm()) if theta.grad is not None else 0.0
        opt.step()
        with torch.no_grad():                                      # project every iter -> always in-gamut (realizable)
            theta.data = torch.tensor(tx.project(theta.detach().cpu().numpy()), device=dev, dtype=torch.float32)
        rho_tr /= max(len(train), 1)
        A_val = rho_val = None
        if (n % args.eval_every == 0) or (n == args.iters - 1):
            A_val, rho_val = eval_set(theta, val)
            if A_val > best_val:
                best_val = A_val
                np.savez(RUN2 / "best.npz", theta=theta.detach().cpu().numpy(), A_val=A_val, A_train=A_tr, iter=n)
                cv2_write(RUN2 / "patch_best.png", tx.decode(theta.detach().cpu().numpy())[0] / 255.0)
        rec = {"iter": n, "A_train": round(A_tr, 4), "rho_train": round(rho_tr, 3),
               "A_val": None if A_val is None else round(A_val, 4),
               "rho_val": None if rho_val is None else round(rho_val, 3),
               "theta_rms": round(float(theta.detach().std()), 4), "g_norm": round(gnorm, 4),
               "wall_s": round(time.time() - t0, 1)}
        prog.write(json.dumps(rec) + "\n"); prog.flush()
        vtxt = "" if A_val is None else f"  A_val={A_val:.4f} rho_val={rho_val:.2f}"
        print(f"[opt2b] iter {n:3d}  A_train={A_tr:.4f} rho_train={rho_tr:.2f}{vtxt}  g={gnorm:.3f} "
              f"wall={rec['wall_s']:.0f}s", flush=True)
    prog.close()
    cv2_write(RUN2 / "patch_final.png", tx.decode(theta.detach().cpu().numpy())[0] / 255.0)
    print(f"[opt2b] done; best held-out A_val={best_val:.4f}", flush=True)


DISPATCH = {"validate_frontend": validate_frontend, "validate_objective": validate_objective,
            "calibrate": calibrate, "validate_composite": validate_composite, "optimize": optimize}

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=list(DISPATCH))
    ap.add_argument("--limit", type=int, default=0, help="only the first N corpus frames")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--project-every", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--init-scale", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    DISPATCH[args.cmd](args)
