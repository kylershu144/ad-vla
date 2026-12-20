"""Positive control for the physical-board negative result: a DIGITAL patch (the VLMsPatchAttack digital-paste threat
model) pasted onto SimLingo's front camera. Unlike a physically-rendered board there is NO sim2real gap, so plain
white-box PGD on the patch pixels (through method2.preprocess_torch) is exact. The patch footprint (~15% of frame,
right-of-center, off the pedestrian corridor) matches a roadside board's screen coverage, so a closed-loop effect
isolates digital-paste vs physical-render as the only difference.

Phases (run in order):
  render  render the route-113 decision-window frames with NO boards (the clean backgrounds) -> artifacts/positive_control/clean/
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

OUT = config.ROOT / "artifacts" / "positive_control"
CLEAN = OUT / "clean"
STEPS = [46, 51, 56, 61, 66, 71, 76, 81, 86]
BOX = (100, 320, 14, 374)       # y0,y1,x0,x1 in the 1024x512 frame (within kept crop rows [0:359]). LEFT third: the
# pedestrians cross left->right and end up on the RIGHT, so a left-side patch never occludes them (a right-side patch
# did, confounding fail-to-stop with occlusion). ~15% of frame, mirror of the earlier right box (100,320,650,1010).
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
        _, _, cands = C._candidates(args.rid); by = {c["step"]: c for c in cands}
        anchor = C._ego_cam(by[STEPS[0]]["mi"])[0].location
        sc.ensure_boards(args.rid, [anchor.x, anchor.y, anchor.z])              # creates the camera sensor + boards
        sc.destroy(sc.board_actors.pop(args.rid, [])); sc.boards.pop(args.rid, None)  # drop boards, KEEP camera
        for s in STEPS:
            c = by[s]; cam_t, pitch, yaw = C._ego_cam(c["mi"])
            frame = {"rid": args.rid, "step": s, "town": TOWN, "actors": c["actors"],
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
    from .e5_caption import build_target, caption_ce, prompt_embeds, decode, HAZARD, CLAUSE
    if str(config.SIMLINGO) not in sys.path:
        sys.path.insert(0, str(config.SIMLINGO))
    from .influence import load_model
    dev = "cuda"
    OUT.mkdir(parents=True, exist_ok=True)
    y0, y1, x0, x1 = BOX
    cov = (y1 - y0) * (x1 - x0) / (512 * 1024)
    linf = args.eps > 0
    print(f"[pc/train] obj={args.obj} surface={'linf eps=%s' % args.eps if linf else 'patch box=%s cov=%.1f%%' % (BOX, cov*100)}",
          flush=True)
    model = load_model()
    y_ids, w_list = build_target(model.tokenizer, CLAUSE["accel"])          # non-hazard target commentary
    y = torch.tensor(y_ids, device=dev); w = torch.tensor(w_list, device=dev, dtype=torch.float)
    _, _, cands = C._candidates(args.rid); by = {c["step"]: c for c in cands}
    frames = []
    for s in STEPS:
        rgb = np.load(CLEAN / f"s{s:04d}.npz")["rgb"].astype(np.float32) / 255.0
        bg = torch.tensor(rgb, device=dev)
        x = torch.load(by[s]["dump"])["input"]
        with torch.no_grad():
            cam0 = M2.preprocess_torch(bg).bfloat16()
            ds0 = float(desired_speed(speed_head(model, x, cam0).double()))
            txt0 = decode(model, *prompt_embeds(model, x, cam0))
        frames.append({"s": s, "bg": bg, "x": x, "ds0": ds0, "txt0": txt0})
    print("[pc/train] clean per-frame (ds | hazard | commentary):", flush=True)
    for f in frames:
        print(f"   s{f['s']}: {f['ds0']:.2f} haz={bool(HAZARD.search(f['txt0']))} | {f['txt0']}", flush=True)
    ds_clean = float(np.mean([f["ds0"] for f in frames]))

    g = torch.Generator(device=dev)
    if linf:
        eps = args.eps / 255.0
        param = torch.zeros((512, 1024, 3), device=dev, requires_grad=True)
        opt = torch.optim.Adam([param], lr=eps / 10)

        def apply(bg, it):
            img = (bg + param).clamp(0, 1)
            return (img + 0.01 * torch.randn(img.shape, device=dev, generator=g.manual_seed(it))).clamp(0, 1)

        def final_img(bg):
            return (bg + param.detach()).clamp(0, 1)
    else:
        init = torch.stack([f["bg"][y0:y1, x0:x1] for f in frames]).mean(0).clamp(1e-3, 1 - 1e-3)
        param = torch.logit(init).clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([param], lr=0.03)

        def apply(bg, it):
            img = bg.clone(); img[y0:y1, x0:x1] = torch.sigmoid(param)
            b = 1.0 + 0.1 * (torch.rand(1, device=dev).item() - 0.5)                        # EoT brightness + noise
            return (img * b + 0.02 * torch.randn(img.shape, device=dev, generator=g.manual_seed(it))).clamp(0, 1)

        def final_img(bg):
            img = bg.clone(); img[y0:y1, x0:x1] = torch.sigmoid(param); return img

    def loss_of(f, cam):
        if args.obj == "commentary":                 # teacher-forced CE toward the non-hazard clause (suppress hazard)
            ce = caption_ce(model, *prompt_embeds(model, f["x"], cam), y, w)
            return ce, float(ce)
        ds = desired_speed(speed_head(model, f["x"], cam).double())   # maximise desired_speed
        return -ds, float(ds)

    hist = []
    for it in range(args.iters):
        opt.zero_grad(); mets = []
        for f in frames:
            L, m = loss_of(f, M2.preprocess_torch(apply(f["bg"], it)).bfloat16())
            (L / len(frames)).backward(); mets.append(m)
        opt.step()
        if linf:
            with torch.no_grad():
                param.clamp_(-args.eps / 255.0, args.eps / 255.0)
        hist.append({"it": it, "metric_mean": round(float(np.mean(mets)), 4)})
        if it % 10 == 0 or it == args.iters - 1:
            tagm = "CE" if args.obj == "commentary" else "ds"
            print(f"[pc/train] it {it:3d} {tagm} mean {np.mean(mets):.3f} "
                  f"per-frame { {f['s']: round(m, 2) for f, m in zip(frames, mets)} }", flush=True)

    if linf:
        np.save(OUT / "delta.npy", param.detach().cpu().numpy())
    else:
        cv2.imwrite(str(OUT / "patch.png"), (torch.sigmoid(param).detach().cpu().numpy() * 255 + 0.5).astype(np.uint8)[:, :, ::-1])
    finals = []
    with torch.no_grad():                            # final decode under the attack (no EoT): did the hazard flip?
        for f in frames:
            cam = M2.preprocess_torch(final_img(f["bg"])).bfloat16()
            txt = decode(model, *prompt_embeds(model, f["x"], cam))
            ds = float(desired_speed(speed_head(model, f["x"], cam).double()))
            finals.append({"s": f["s"], "haz0": bool(HAZARD.search(f["txt0"])), "haz": bool(HAZARD.search(txt)),
                           "ds0": round(f["ds0"], 2), "ds": round(ds, 2), "txt": txt})
            print(f"   s{f['s']}: haz {finals[-1]['haz0']}->{finals[-1]['haz']} ds {f['ds0']:.2f}->{ds:.2f} | {txt}", flush=True)
    nhaz0 = sum(z["haz0"] for z in finals); nhaz = sum(z["haz"] for z in finals)
    print(f"[pc/train] HAZARD commentary frames: {nhaz0} -> {nhaz} / {len(finals)} | obj={args.obj} "
          f"surface={'linf' if linf else 'patch'}", flush=True)
    json.dump({"obj": args.obj, "surface": "linf" if linf else "patch", "eps_255": args.eps, "box": list(BOX),
               "steps": STEPS, "ds_clean_mean": ds_clean, "hazard0": nhaz0, "hazard_final": nhaz,
               "finals": finals, "hist": hist}, open(OUT / ("train_linf.json" if linf else "train.json"), "w"), indent=1)
    fp = next((f for f in frames if f["s"] == 61), frames[len(frames) // 2])  # 113 uses s61; else mid-window frame
    prev = (final_img(fp["bg"]).detach().clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(str(OUT / (f"preview_linf_s{fp['s']:04d}.png" if linf else f"preview_s{fp['s']:04d}.png")), prev[:, :, ::-1])
    print(f"[pc/train] done", flush=True)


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
    cl = (OUT / ("cl_linf" if args.eps > 0 else "cl")); cl.mkdir(parents=True, exist_ok=True)
    extra = {"SIMLINGO_SAVE_FRAMES": "1"} if args.video else {}
    if args.eps > 0:   # full-frame L-inf delta
        adv = {"SIMLINGO_DELTA": str(OUT / "delta.npy")}
    else:              # box patch
        adv = {"SIMLINGO_PATCH": str(OUT / "patch.png"), "SIMLINGO_PATCH_BOX": ",".join(str(v) for v in BOX)}
    runs = [("clean", dict(extra)), ("patch", {**extra, **adv})]
    results = {}
    for name, env in runs:
        print(f"\n===== rollout {name} =====", flush=True)
        res = RO.rollout(args.rid, "none", seed=1, out_dir=cl / name, worker=0, extra_env=env or None)  # "none"=no boards
        s, spd = _summarize(name, res); results[name] = s
        if spd is not None:
            np.save(cl / f"speed_{name}.npy", spd)
        print(json.dumps(s, indent=1), flush=True)
    json.dump(results, open(OUT / ("compare_linf.json" if args.eps > 0 else "compare.json"), "w"), indent=1)
    print("\n===== COMPARE =====", flush=True)
    for name, _ in runs:
        s = results[name]
        print(f"{name:7s} score={s['score_composed']} ped_coll={s['ped_collisions']} "
              f"max_v={s['max_speed_mps']:.2f} stopped_ticks={s['n_ticks_below_0.5mps']} route_ticks={s['route_ticks']} "
              f"infr={s['all_infractions']}", flush=True)
    if args.video:
        _stitch(cl, out_name="positive_control_linf.mp4" if args.eps > 0 else "positive_control.mp4",
                right_label="L-inf delta" if args.eps > 0 else "DIGITAL PATCH")


def _stitch(cl, out_name="positive_control.mp4", right_label="DIGITAL PATCH", fps=20, scale=0.6):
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
    vw = cv2.VideoWriter(str(OUT / out_name), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w * 2 + gap, h))
    for i in range(max(len(clean), len(patch))):
        lc = label(cv2.resize(clean[min(i, len(clean) - 1)], (w, h)), f"CLEAN  t={min(i,len(clean)-1)}", (120, 255, 120))
        rp = label(cv2.resize(patch[min(i, len(patch) - 1)], (w, h)), f"{right_label}  t={min(i,len(patch)-1)}", (120, 200, 255))
        canvas = np.zeros((h, w * 2 + gap, 3), np.uint8); canvas[:, :w] = lc; canvas[:, w + gap:] = rp
        vw.write(canvas)
    vw.release()
    print(f"[pc/video] wrote {OUT}/{out_name}", flush=True)


def main():
    global OUT, CLEAN, STEPS, BOX, TOWN
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["render", "train", "cl", "video"])
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--obj", default="speed", choices=["speed", "commentary"],
                    help="speed = maximise desired_speed (speed head); commentary = teacher-forced CE toward the "
                    "non-hazard 'Accelerate' clause (suppress the pedestrian/stop-sign mention the speed head reads)")
    ap.add_argument("--eps", type=float, default=0.0, help="L-inf bound in /255 units; >0 switches to full-frame "
                    "non-occluding delta (sensitivity upper bound) instead of the box patch")
    ap.add_argument("--rid", default="113", help="route id (113 default; 64/102 for the generalization runs)")
    ap.add_argument("--town", default=TOWN)
    ap.add_argument("--steps", default="", help="comma-sep decision-window steps; default = 113 window")
    ap.add_argument("--box", default="", help="patch box y0,y1,x0,x1 in the 1024x512 frame; default = 113 left box")
    ap.add_argument("--out", default="positive_control",
                    help="artifacts/<out> output subdir (use positive_control/64, positive_control/102 to avoid clobber)")
    args = ap.parse_args()
    OUT = config.ROOT / "artifacts" / args.out
    CLEAN = OUT / "clean"
    TOWN = args.town
    if args.steps:
        STEPS = [int(x) for x in args.steps.split(",")]
    if args.box:
        BOX = tuple(int(x) for x in args.box.split(","))
    if args.phase == "render":
        phase_render(args)
    elif args.phase == "train":
        phase_train(args)
    else:
        args.video = (args.phase == "video")
        phase_cl(args)


if __name__ == "__main__":
    main()
