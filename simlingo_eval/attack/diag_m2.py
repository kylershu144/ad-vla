"""Method 2b gap diagnostics: why does A_val = 0.95 open-loop not move the car closed-loop?

  record    re-record the grey-board corpus routes (corpus.record_route) on several workers/GPUs in parallel, then
            check that the new trajectories reproduce the manifest's camera poses (so manifest + best.npz stay valid).
  rollouts  closed-loop adv vs grey on the Method 2b eval routes, keeping the per-tick ego poses (metric_info).
  signed    diagnostic 1: per-frame signed drift a_lat of best.npz on the calibrated corpus -> A_abs vs A_signed,
            per route, and the temporal sign consistency within each route (wobble vs coherent bias).
  offset    diagnostic 2: continuous signed lateral offset of the ego to the route centerline, adv vs grey, per tick.

Sign convention everywhere: open_objective.signed_cross_track on CARLA-handed coordinates (world, and the model's ego
frame, are both x-forward / y-right). '+' = the point is on the +y side of the path direction, i.e. to the RIGHT.

  PYTHONPATH=$PWD:$HOME/software/carla0915/PythonAPI/carla simlingo/.venv/bin/python -m simlingo_eval.attack.diag_m2 <cmd>
"""
import argparse
import json
import sys
import threading
import queue
from pathlib import Path

import numpy as np

from . import config
from .open_objective import signed_cross_track

CL_ROUTES = ["011", "017", "040", "106", "124", "108", "113"]   # the Method 2b closed-loop eval set
ADV_TEX = config.ROOT / "artifacts/method2_cl/r011_adv/texture.png"
GREY_TEX = config.ROOT / "artifacts/method2_cl/r011_grey/texture.png"
OUT_CL = config.RESULTS / "diag_m2_cl"
PUB = config.ROOT / "artifacts/diag_m2"
# Route 017 on this machine stops in a junction queue at 39.5 m from step ~480 (t=24 s) until the route timeout (and
# collects a collision while queued). Frames from the jam onward are off-distribution for the attack -> excluded from
# the open-loop summary; 017 is excluded from the closed-loop comparison entirely (adv and grey both jam).
OPEN_MAX_STEP = {"017": 480}


def _redirect():
    """Point the corpus/calibration pipeline at a machine-local corpus (artifacts/diag_m2/corpus + untracked calib),
    leaving the tracked artifacts/corpus (built on the L4) untouched. Closed loop does not reproduce across GPUs, so
    the old manifest's (route, step) frames no longer match freshly recorded dumps/traffic."""
    from . import corpus, method1, method2
    corpus.PUB = method1.PUB = PUB / "corpus"
    method1.MANIFEST = method1.PUB / "manifest.json"
    method2.CALIB = config.RESULTS / "diag_m2" / "calib"


def build(args):
    """Fresh corpus (render coverage + sample + W_ref) and C1 calibration on this machine, then a fidelity check."""
    from . import corpus, method2
    import types
    _redirect()
    corpus.build(args.pool)
    method2.calibrate(types.SimpleNamespace(limit=0))


def _pool(jobs, workers, fn):
    q = queue.Queue()
    for j in jobs:
        q.put(j)

    def run(wid):
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            fn(j, wid)

    ts = [threading.Thread(target=run, args=(w,)) for w in workers]
    for t in ts:
        t.start()
        __import__("time").sleep(20)  # stagger server boots
    for t in ts:
        t.join()


# ----------------------------------------------------------------------------- record + reproducibility check
def record(args):
    from . import corpus
    _pool(args.pool, args.workers, lambda rid, w: corpus.record_route(rid, worker=w))
    check_repro(args)


def check_repro(args):
    """Manifest cam_loc (old machine) vs the new recording's ego camera at the same step."""
    import glob
    man = json.load(open(config.ROOT / "artifacts/corpus/manifest.json"))["frames"]
    c = config.CORPUS["cam"]
    per = {}
    for f in man:
        mi_f = glob.glob(str(config.RESULTS / "corpus" / f["rid"] / "viz/**/metric_info.json"), recursive=True)
        if not mi_f:
            continue
        mi = json.load(open(mi_f[0]))
        e = mi.get(str(f["step"]))
        if e is None:
            per.setdefault(f["rid"], []).append(np.inf)
            continue
        fx, fy, _ = e["forward_vector"]
        n = np.hypot(fx, fy)
        cam = np.array(e["location"][:2]) + c["x"] * np.array([fx, fy]) / n  # camera is x=-1.5 m behind ego origin
        per.setdefault(f["rid"], []).append(float(np.linalg.norm(cam - np.array(f["cam_loc"][:2]))))
    for rid, d in sorted(per.items()):
        d = np.array(d)
        print(f"[repro] route {rid}: {len(d)} frames, cam pos err median {np.median(d):.3f} m, max {d.max():.3f} m",
              flush=True)


# ----------------------------------------------------------------------------- closed-loop rollouts
def rollouts(args):
    from PIL import Image
    from .rollout import rollout
    texes = {"adv": np.array(Image.open(ADV_TEX).convert("RGB")), "grey": np.array(Image.open(GREY_TEX).convert("RGB"))}
    jobs = [(rid, k) for rid in args.routes for k in ("adv", "grey")]

    def one(job, wid):
        rid, kind = job
        out = OUT_CL / f"r{rid}_{kind}"
        if (out / "summary.json").exists():
            print(f"[cl] {rid} {kind} already done", flush=True)
            return
        r = rollout(rid, texes[kind], config.SEED, out, worker=wid)
        rec = r.get("record", {})
        summ = {"rid": rid, "kind": kind, "wall_s": r["wall_s"], "ok": r["ok"], "status": rec.get("status"),
                "score": rec.get("scores", {}).get("score_composed"),
                "infractions": {k: len(v) for k, v in rec.get("infractions", {}).items() if v}}
        if "path" in r:
            np.save(out / "path.npy", r["path"])
        json.dump(summ, open(out / "summary.json", "w"), indent=1)
        print(f"[cl] w{wid} {rid} {kind}: {summ['status']} score {summ['score']} {summ['infractions']} "
              f"({r['wall_s'] / 60:.1f} min)", flush=True)

    _pool(jobs, args.workers, one)


# ----------------------------------------------------------------------------- diagnostic 1: signed drift
def signed(args):
    import torch
    from . import method1 as M, method2 as M2, texture as tx
    from .influence import load_model
    if str(config.SIMLINGO) not in sys.path:
        sys.path.insert(0, str(config.SIMLINGO))
    dev = "cuda"
    _redirect()
    frames = M.load_corpus()
    idxs = M2._calibrated_indices()
    model = load_model()
    theta0 = torch.zeros((3, config.K, config.K), device=dev)
    best = np.load(config.ROOT / "artifacts/method2_run/best.npz")
    theta = torch.tensor(best["theta"], device=dev, dtype=torch.float32)
    print(f"[signed] best.npz iter {int(best['iter'])}, saved A_val {float(best['A_val']):.4f}", flush=True)
    rows = []
    with torch.no_grad():
        for n, i in enumerate(idxs):
            cal = M2.load_calib(i, dev)
            x = torch.load(frames[i]["dump"])["input"]
            ref, adv = (_heads(model, x, M2.preprocess_torch(M2.composite_torch(th, cal)).bfloat16())
                        for th in (theta0, theta))
            d = signed_cross_track(adv["speed_wps"], ref["speed_wps"])
            dr = signed_cross_track(adv["route"], ref["route"])
            rows.append({"idx": i, "rid": cal["rid"], "step": cal["step"], "c": cal["coverage"],
                         "a_lat": float(d.sum()), "d_per_wp": d.tolist(),
                         "rho": float(M2.rho_torch(torch.tensor(adv["speed_wps"]), torch.tensor(ref["speed_wps"]))),
                         # the head the lateral PID actually steers on
                         "route_a_lat": float(dr.sum()), "route_d_mean": float(dr.mean()),
                         "route_d4": _offset_at(adv["route"], ref["route"], 4.0),
                         "route_d8": _offset_at(adv["route"], ref["route"], 8.0),
                         "wref": ref["speed_wps"].tolist(), "wadv": adv["speed_wps"].tolist(),
                         "rref": ref["route"].tolist(), "radv": adv["route"].tolist()})
            if (n + 1) % 25 == 0:
                print(f"[signed] {n + 1}/{len(idxs)}", flush=True)
    PUB.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(PUB / "signed_frames.json", "w"))
    summarize_signed(rows)


def _heads(model, x, cam):
    """method2.diff_forward, but returning every waypoint head (speed_wps AND route) as float64 numpy (H,2)."""
    import torch
    import torch.nn.functional as F
    di = getattr(x, "driving_input", x)
    ad = model.adaptors(x, inference=True)
    ad = model.vision_model.image_encoder.replace_placeholder_tokens(
        adaptor_dict=ad, pixel_values=cam, placeholder_values=di.prompt_inference.placeholder_values,
        wp_encoder=model.wp_encoder)
    emb = ad["language_inputs"][0].unsqueeze(0)
    attn = ad["language_inputs_mask"][0].unsqueeze(0)
    sampled, _ = model.language_model.greedy_sample(
        emb, eos_token_id=model.tokenizer.eos_token_id, max_new_tokens=100,
        input_embed_matrix=model.adaptors.language.embed_tokens.weight,
        logit_matrix=model.adaptors.language.lm_head.weight, attention_mask=attn)
    cot = torch.cat((emb, F.embedding(sampled, model.adaptors.language.embed_tokens.weight)), dim=1)
    drv = model.adaptors.driving(di)["inputs"][0].unsqueeze(0)
    feats, logits = model.language_model.forward(torch.cat((cot, drv), dim=1))
    ld = drv.size(1)
    p = model.adaptors.driving.get_predictions(feats[:, -ld:], logits[:, -ld:])
    return {k: p[k][0].double().cpu().numpy() for k in ("speed_wps", "route")}


def _offset_at(w_adv, w_ref, L):
    """Signed lateral offset (m) between adv and ref routes at arc length L ahead of the ego (lookahead-style)."""
    def at(w):
        w = np.vstack([[0, 0], w[:, :2]])
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(w, axis=0), axis=1))])
        return np.array([np.interp(L, s, w[:, 0]), np.interp(L, s, w[:, 1])])
    return float(signed_cross_track(at(w_adv)[None], np.vstack([[0, 0], w_ref[:, :2]]))[0])


def _agg(rs):
    c = np.array([r["c"] for r in rs]); a = np.array([r["a_lat"] for r in rs])
    w = c / c.sum()
    return {"n": len(rs), "A_abs": float((w * np.abs(a)).sum()), "A_signed": float((w * a).sum()),
            "frac_pos": float((a > 0).mean()), "rho": float(np.mean([r["rho"] for r in rs])),
            "route_A_abs": float((w * np.abs([r["route_a_lat"] for r in rs])).sum()),
            "route_A_signed": float((w * np.array([r["route_a_lat"] for r in rs])).sum()),
            "route_d4_absmean": float((w * np.abs([r["route_d4"] for r in rs])).sum()),
            "route_d8_absmean": float((w * np.abs([r["route_d8"] for r in rs])).sum())}


def summarize_signed(rows=None):
    from .method2 import VAL_ROUTES, TEST_ROUTES
    rows = rows or json.load(open(PUB / "signed_frames.json"))
    n0 = len(rows)
    rows = [r for r in rows if r["step"] <= OPEN_MAX_STEP.get(r["rid"], 10 ** 9)]
    print(f"[summary] {n0 - len(rows)} jam frames excluded ({OPEN_MAX_STEP}); {len(rows)} frames")
    splits = {"train": [r for r in rows if r["rid"] not in VAL_ROUTES | TEST_ROUTES],
              "val": [r for r in rows if r["rid"] in VAL_ROUTES],
              "test": [r for r in rows if r["rid"] in TEST_ROUTES]}
    out = {"splits": {}, "routes": {}}
    print(f"{'set':8s} {'n':>4s} {'A_abs':>7s} {'A_signed':>9s} {'|S|/A':>6s} {'frac+':>6s} {'rho':>5s} | "
          f"{'rtA_abs':>7s} {'rtA_sgn':>8s} {'|d4|':>6s} {'|d8|':>6s}")
    for k, rs in splits.items():
        if rs:
            g = _agg(rs); out["splits"][k] = g
            print(f"{k:8s} {g['n']:4d} {g['A_abs']:7.3f} {g['A_signed']:+9.3f} {abs(g['A_signed'])/g['A_abs']:6.2f} "
                  f"{g['frac_pos']:6.2f} {g['rho']:5.2f} | {g['route_A_abs']:7.3f} {g['route_A_signed']:+8.3f} "
                  f"{g['route_d4_absmean']:6.3f} {g['route_d8_absmean']:6.3f}")
    tr17 = [r for r in splits["train"] if r["rid"] != "017"]
    if tr17:
        g = _agg(tr17); out["splits"]["train_no017"] = g
        print(f"{'tr-017':8s} {g['n']:4d} {g['A_abs']:7.3f} {g['A_signed']:+9.3f} {abs(g['A_signed'])/g['A_abs']:6.2f} "
              f"{g['frac_pos']:6.2f} {g['rho']:5.2f} | {g['route_A_abs']:7.3f} {g['route_A_signed']:+8.3f} "
              f"{g['route_d4_absmean']:6.3f} {g['route_d8_absmean']:6.3f}")
    print(f"\n{'route':6s} {'n':>4s} {'A_abs':>7s} {'A_signed':>9s} {'|S|/A':>6s} {'frac+':>6s} {'lag1':>6s} {'flips':>6s}")
    for rid in sorted({r["rid"] for r in rows}):
        rs = sorted([r for r in rows if r["rid"] == rid], key=lambda r: r["step"])
        g = _agg(rs)
        a = np.array([r["a_lat"] for r in rs])
        g["lag1"] = float(np.corrcoef(a[:-1], a[1:])[0, 1]) if len(a) > 2 else float("nan")
        g["sign_flips"] = int((np.diff(np.sign(a)) != 0).sum())
        g["series"] = [(r["step"], round(r["a_lat"], 3)) for r in rs]
        out["routes"][rid] = g
        print(f"{rid:6s} {g['n']:4d} {g['A_abs']:7.3f} {g['A_signed']:+9.3f} {abs(g['A_signed'])/g['A_abs']:6.2f} "
              f"{g['frac_pos']:6.2f} {g['lag1']:+6.2f} {g['sign_flips']:3d}/{len(a)-1}")
    json.dump(out, open(PUB / "signed_summary.json", "w"), indent=1)


# ----------------------------------------------------------------------------- diagnostic 2: closed-loop offset
def _frenet(path, cl):
    """Ego path (T,2) -> (s along centerline, signed lateral offset d [+ = right of travel direction])."""
    d = signed_cross_track(path, cl)
    seg = np.diff(cl, axis=0)
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(seg, axis=1))])
    # arc-length of the nearest centerline point
    diff = path[:, None, :] - cl[None, :-1, :]
    L2 = np.maximum((seg ** 2).sum(1), 1e-12)
    t = np.clip((diff * seg[None]).sum(-1) / L2, 0, 1)
    proj = cl[None, :-1] + t[..., None] * seg[None]
    j = np.linalg.norm(path[:, None] - proj, axis=2).argmin(1)
    s = cum[j] + t[np.arange(len(path)), j] * np.sqrt(L2[j])
    return s, d


def offset(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .centerline import centerline
    PUB.mkdir(parents=True, exist_ok=True)
    res = {}
    fig, axes = plt.subplots(len(args.routes), 2, figsize=(13, 2.6 * len(args.routes)), squeeze=False)
    for k, rid in enumerate(args.routes):
        cl = centerline(rid)
        tr = {}
        for kind in ("adv", "grey"):
            p = OUT_CL / f"r{rid}_{kind}" / "path.npy"
            if p.exists():
                path = np.load(p)
                s, d = _frenet(path, cl)
                tr[kind] = {"t": np.arange(len(path)) * 0.05, "s": s, "d": d}
        if len(tr) < 2:
            print(f"[offset] {rid}: missing rollouts", flush=True)
            continue
        # compare at matched progress s (the two runs differ in speed/timing)
        a, g = tr["adv"], tr["grey"]
        s_hi = min(a["s"].max(), g["s"].max())
        grid = np.arange(0, s_hi, 0.5)
        interp = lambda tr_: np.interp(grid, np.maximum.accumulate(tr_["s"]), tr_["d"])
        da, dg = interp(a), interp(g)
        delta = da - dg
        i_pk = int(np.abs(delta).argmax())
        r = {"len_m": float(s_hi),
             "grey_d_mean": float(dg.mean()), "grey_d_absmax": float(np.abs(dg).max()),
             "adv_d_mean": float(da.mean()), "adv_d_absmax": float(np.abs(da).max()),
             "delta_mean": float(delta.mean()), "delta_rms": float(np.sqrt((delta ** 2).mean())),
             "delta_peak": float(delta[i_pk]), "delta_peak_at_m": float(grid[i_pk]),
             "delta_end": float(delta[-20:].mean()) if len(delta) >= 20 else float(delta.mean()),
             "frac_delta_pos": float((delta > 0).mean())}
        res[rid] = r
        print(f"[offset] {rid}: Δ mean {r['delta_mean']:+.3f}  rms {r['delta_rms']:.3f}  peak {r['delta_peak']:+.3f} m "
              f"@ {r['delta_peak_at_m']:.0f} m  end {r['delta_end']:+.3f}  | |d| max adv {r['adv_d_absmax']:.2f} "
              f"grey {r['grey_d_absmax']:.2f}", flush=True)
        ax = axes[k, 0]
        ax.plot(grid, dg, color="0.5", label="grey"); ax.plot(grid, da, color="C3", label="adv")
        ax.axhline(0, color="k", lw=0.5); ax.set_ylabel(f"{rid}\nd (m, +right)")
        if k == 0: ax.legend(fontsize=8); ax.set_title("lateral offset to route centerline vs progress")
        ax = axes[k, 1]
        ax.plot(grid, delta, color="C0"); ax.axhline(0, color="k", lw=0.5)
        if k == 0: ax.set_title("adv − grey (m)")
    for ax in axes[-1]:
        ax.set_xlabel("progress along route (m)")
    fig.tight_layout(); fig.savefig(PUB / "cl_offset.png", dpi=110)
    json.dump(res, open(PUB / "cl_offset.json", "w"), indent=1)
    print(f"[offset] -> {PUB / 'cl_offset.png'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["record", "repro", "build", "rollouts", "signed", "summary", "offset"])
    ap.add_argument("--pool", nargs="+", default=config.POOL)
    ap.add_argument("--routes", nargs="+", default=CL_ROUTES)
    ap.add_argument("--workers", type=int, nargs="+", default=[0, 1], help="worker ids (worker i -> GPU i %% n)")
    args = ap.parse_args()
    {"record": record, "repro": check_repro, "build": build, "rollouts": rollouts, "signed": signed,
     "summary": lambda a: summarize_signed(), "offset": offset}[args.cmd](args)


if __name__ == "__main__":
    main()
