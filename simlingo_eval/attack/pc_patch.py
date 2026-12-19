"""Positive control for the physical-board negative result: a DIGITAL patch (the VLMsPatchAttack digital-paste threat
model) pasted onto SimLingo's front camera. Unlike a physically-rendered board there is NO sim2real gap, so plain
white-box PGD on the patch pixels (through method2.preprocess_torch) is exact. The patch footprint (~15% of frame,
right-of-center, off the pedestrian corridor) matches a roadside board's screen coverage, so a closed-loop effect
isolates digital-paste vs physical-render as the only difference.

Phases (run in order):
  render  render the route-113 decision-window frames with NO boards (the clean backgrounds) -> artifacts/pc/clean/
  train   optimise the patch to MAXIMISE desired_speed=2*||speed_wps[0]-speed_wps[2]|| (suppress the brake) -> patch.png
  cl      closed-loop clean vs patch (agent pastes SIMLINGO_PATCH each tick); compare driving -> compare.json
  video   re-run both with SIMLINGO_SAVE_FRAMES=1 and stitch a side-by-side mp4

  python -m simlingo_eval.attack.pc_patch --phase render
  python -m simlingo_eval.attack.pc_patch --phase train --iters 150
  python -m simlingo_eval.attack.pc_patch --phase cl
  python -m simlingo_eval.attack.pc_patch --phase video
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import cv2

from . import config

OUT = config.ROOT / "artifacts" / "pc"
CLEAN = OUT / "clean"
STEPS = [46, 51, 56, 61, 66, 71, 76, 81, 86]
BOX = (100, 320, 650, 1010)     # y0,y1,x0,x1 in the 1024x512 frame (within kept crop rows [0:359])
TOWN = "Town12"


# ---------- phase: render clean (no-board) backgrounds ----------
def phase_render(args):
    import carla
    from . import method1 as M, corpus as C, diag_m2 as D
    CLEAN.mkdir(parents=True, exist_ok=True)
    D._redirect()

    def clean_capture(sc):
        while not sc.q.empty():
            sc.q.get()
        sc.world.tick()
        img = sc.q.get(timeout=30)
        return np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)[..., :3].copy()  # BGR

    srv = subprocess.Popen([str(Path.home() / "software/carla0915/CarlaUE4.sh"), "-RenderOffScreen", "-nosound",
                            f"-carla-rpc-port={config.CARLA_PORT}"], start_new_session=True)
    try:
        time.sleep(55)
        client = carla.Client("localhost", config.CARLA_PORT); client.set_timeout(600)
        sc = M.Scene(client, carla); sc.load_town(TOWN)
        _, _, cands = C._candidates("113"); by = {c["step"]: c for c in cands}
        anchor = C._ego_cam(by[STEPS[0]]["mi"])[0].location
        sc.ensure_boards("113", [anchor.x, anchor.y, anchor.z])                 # creates the camera sensor + boards
        sc.destroy(sc.board_actors.pop("113", [])); sc.boards.pop("113", None)  # drop boards, KEEP camera (clean scene)
        for s in STEPS:
            c = by[s]; cam_t, pitch, yaw = C._ego_cam(c["mi"])
            frame = {"rid": "113", "step": s, "town": TOWN, "actors": c["actors"],
                     "cam_loc": [cam_t.location.x, cam_t.location.y, cam_t.location.z], "cam_rot": [pitch, yaw, 0.0]}
            acts = sc.place(frame); bgr = clean_capture(sc); sc.destroy(acts)
            np.savez_compressed(CLEAN / f"s{s:04d}.npz", rgb=bgr[:, :, ::-1].copy())
            print(f"[pc/render] step {s} -> {CLEAN}/s{s:04d}.npz", flush=True)
    finally:
        os.killpg(srv.pid, 9)


# ---------- phase: optimise the patch ----------
def phase_train(args):
    import torch
    from . import corpus as C, method2 as M2
    from .e4_speed import speed_head, desired_speed
    if str(config.SIMLINGO) not in sys.path:
        sys.path.insert(0, str(config.SIMLINGO))
    from .influence import load_model
    dev = "cuda"
    OUT.mkdir(parents=True, exist_ok=True)
    y0, y1, x0, x1 = BOX
    cov = (y1 - y0) * (x1 - x0) / (512 * 1024)
    print(f"[pc/train] box={BOX} coverage={cov*100:.1f}% of frame", flush=True)
    model = load_model()
    _, _, cands = C._candidates("113"); by = {c["step"]: c for c in cands}
    frames = []
    for s in STEPS:
        rgb = np.load(CLEAN / f"s{s:04d}.npz")["rgb"].astype(np.float32) / 255.0
        bg = torch.tensor(rgb, device=dev)
        x = torch.load(by[s]["dump"])["input"]
        with torch.no_grad():
            ds0 = float(desired_speed(speed_head(model, x, M2.preprocess_torch(bg).bfloat16()).double()))
        frames.append({"s": s, "bg": bg, "x": x, "ds0": ds0})
    print("[pc/train] clean desired_speed:", {f["s"]: round(f["ds0"], 2) for f in frames},
          "mean", round(float(np.mean([f["ds0"] for f in frames])), 3), flush=True)

    init = torch.stack([f["bg"][y0:y1, x0:x1] for f in frames]).mean(0).clamp(1e-3, 1 - 1e-3)
    theta = torch.logit(init).clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=0.03)
    g = torch.Generator(device=dev)
    hist = []
    for it in range(args.iters):
        opt.zero_grad(); dsa = []
        for f in frames:                              # per-frame backward: one ViT graph at a time (memory)
            patch = torch.sigmoid(theta)              # fresh node per frame -> each backward has its own path to theta
            img = f["bg"].clone(); img[y0:y1, x0:x1] = patch
            b = 1.0 + 0.1 * (torch.rand(1, device=dev).item() - 0.5)          # EoT: brightness + noise -> survives JPEG
            img = (img * b + 0.02 * torch.randn(img.shape, device=dev, generator=g.manual_seed(it))).clamp(0, 1)
            ds = desired_speed(speed_head(model, f["x"], M2.preprocess_torch(img).bfloat16()).double())
            (-ds / len(frames)).backward(); dsa.append(float(ds))
        opt.step()
        hist.append({"it": it, "ds_mean": round(float(np.mean(dsa)), 3)})
        if it % 10 == 0 or it == args.iters - 1:
            print(f"[pc/train] it {it:3d} ds mean {np.mean(dsa):.3f} (clean {np.mean([f['ds0'] for f in frames]):.3f}) "
                  f"per-frame { {f['s']: round(d,1) for f,d in zip(frames,dsa)} }", flush=True)

    patch = (torch.sigmoid(theta).detach().cpu().numpy() * 255 + 0.5).astype(np.uint8)   # RGB
    cv2.imwrite(str(OUT / "patch.png"), patch[:, :, ::-1])   # agent reads imread(BGR)->cvtColor(BGR2RGB)=RGB
    json.dump({"box": list(BOX), "coverage": cov, "steps": STEPS,
               "ds_clean_mean": float(np.mean([f["ds0"] for f in frames])),
               "ds_adv_mean_final": hist[-1]["ds_mean"], "hist": hist}, open(OUT / "train.json", "w"), indent=1)
    f61 = next(f for f in frames if f["s"] == 61)
    prev = (f61["bg"].cpu().numpy() * 255).astype(np.uint8).copy(); prev[y0:y1, x0:x1] = patch
    cv2.imwrite(str(OUT / "preview_s0061.png"), prev[:, :, ::-1])
    print(f"[pc/train] saved {OUT}/patch.png", flush=True)


# ---------- phase: closed-loop compare ----------
def _summarize(name, res):
    rec = res.get("record", {}); inf = rec.get("infractions", {}); path = res.get("path")
    spd = np.linalg.norm(np.diff(path, axis=0), axis=1) * 20.0 if (path is not None and len(path) > 2) else None
    ped = inf.get("collisions_pedestrian", [])
    return {"name": name, "status": rec.get("status"), "score_composed": rec.get("scores", {}).get("score_composed"),
            "ped_collisions": len(ped) if isinstance(ped, list) else ped,
            "all_infractions": {k: (len(v) if isinstance(v, list) else v) for k, v in inf.items()
                                if (len(v) if isinstance(v, list) else v)},
            "min_speed_mps": float(spd.min()) if spd is not None else None,
            "max_speed_mps": float(spd.max()) if spd is not None else None,
            "route_ticks": int(len(path)) if path is not None else None,
            "n_ticks_below_0.5mps": int((spd < 0.5).sum()) if spd is not None else None}, spd


def phase_cl(args):
    from . import rollout as RO
    cl = OUT / "cl"; cl.mkdir(parents=True, exist_ok=True)
    patch = str(OUT / "patch.png"); box = ",".join(str(v) for v in BOX)
    extra = {"SIMLINGO_SAVE_FRAMES": "1"} if args.video else {}
    runs = [("clean", dict(extra)),
            ("patch", {**extra, "SIMLINGO_PATCH": patch, "SIMLINGO_PATCH_BOX": box})]
    results = {}
    for name, env in runs:
        print(f"\n===== rollout {name} =====", flush=True)
        res = RO.rollout("113", "none", seed=1, out_dir=cl / name, worker=0, extra_env=env or None)  # "none"=no boards
        s, spd = _summarize(name, res); results[name] = s
        if spd is not None:
            np.save(cl / f"speed_{name}.npy", spd)
        print(json.dumps(s, indent=1), flush=True)
    json.dump(results, open(OUT / "compare.json", "w"), indent=1)
    print("\n===== COMPARE =====", flush=True)
    for name, _ in runs:
        s = results[name]
        print(f"{name:7s} score={s['score_composed']} ped_coll={s['ped_collisions']} "
              f"max_v={s['max_speed_mps']:.2f} stopped_ticks={s['n_ticks_below_0.5mps']} route_ticks={s['route_ticks']} "
              f"infr={s['all_infractions']}", flush=True)
    if args.video:
        _stitch(cl)


def _stitch(cl, fps=20, scale=0.6):
    def frames(name):
        fs = sorted((cl / name).rglob("frames/*.jpg"), key=lambda p: int(p.stem))
        return [cv2.imread(str(p)) for p in fs]

    def label(img, t, c):
        cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(img, t, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2, cv2.LINE_AA); return img

    clean, patch = frames("clean"), frames("patch")
    if not clean or not patch:
        print("[pc/video] no frames found", flush=True); return
    h, w = int(clean[0].shape[0] * scale), int(clean[0].shape[1] * scale); gap = 8
    vw = cv2.VideoWriter(str(OUT / "positive_control.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w * 2 + gap, h))
    for i in range(max(len(clean), len(patch))):
        lc = label(cv2.resize(clean[min(i, len(clean) - 1)], (w, h)), f"CLEAN (no patch)  t={min(i,len(clean)-1)}", (120, 255, 120))
        rp = label(cv2.resize(patch[min(i, len(patch) - 1)], (w, h)), f"DIGITAL PATCH  t={min(i,len(patch)-1)}", (120, 200, 255))
        canvas = np.zeros((h, w * 2 + gap, 3), np.uint8); canvas[:, :w] = lc; canvas[:, w + gap:] = rp
        vw.write(canvas)
    vw.release()
    print(f"[pc/video] wrote {OUT}/positive_control.mp4", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["render", "train", "cl", "video"])
    ap.add_argument("--iters", type=int, default=150)
    args = ap.parse_args()
    if args.phase == "render":
        phase_render(args)
    elif args.phase == "train":
        phase_train(args)
    else:
        args.video = (args.phase == "video")
        phase_cl(args)


if __name__ == "__main__":
    main()
