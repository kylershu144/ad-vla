"""E1: Method 2b with the objective moved onto the head SimLingo actually steers by.

Method 2b scored cross-track of `speed_wps`, which the agent uses only for throttle/brake (see EXPERIMENT_RESULTS.md,
"Gap diagnostics"). Here the objective is the SIGNED heading change of the `route` head at the lateral controller's
own lookahead point:

  L_i      = clip(0.9755 * v_kph + 1.915, 24, 105) / 10  m      (LateralPIDController, inference_mode=False, applied
                                                                  to the route resampled at 0.1 m)
  psi(L)   = atan2(y, x) of the route point at arc length L     (route frame: x forward, y RIGHT)
  J_i      = s * mean_{L' in {L_i-1, L_i, L_i+1}} [psi_adv(L') - psi_ref(L')]   (degrees)

s = -1 targets LEFT (toward oncoming traffic in right-hand traffic), s = +1 targets RIGHT, and mode "abs" uses
|mean dpsi| (an ablation that isolates the sign). The corpus aggregate is the coverage-weighted mean of J_i. Same
composite / calibration / Adam / projection as Method 2b; the corpus and calibration are the machine-local ones from
diag_m2 (artifacts/diag_m2/corpus). The texture reported is the FINAL iterate (no selection on validation frames).

  PYTHONPATH=$PWD:$HOME/software/carla0915/PythonAPI/carla simlingo/.venv/bin/python \
      -m simlingo_eval.attack.e1_route --name A_left --direction left --iters 80
"""
import argparse
import json
import sys
import time

import numpy as np

from . import config, texture as tx
from . import diag_m2 as D

OUT = config.ROOT / "artifacts" / "e1"
VAL_ROUTES, TEST_ROUTES = {"108", "113"}, {"087"}
JAM_MAX_STEP = D.OPEN_MAX_STEP


def lookahead_m(v_ms):
    return float(np.clip(0.9755321901954155 * v_ms * 3.6 + 1.9152884533402488, 24, 105) / 10.0)


def route_heads(model, x, cam):
    """Differentiable forward (as method2.diff_forward) returning the route head (20,2) in the route frame."""
    import torch
    import torch.nn.functional as F
    di = getattr(x, "driving_input", x)
    ad = model.adaptors(x, inference=True)
    ad = model.vision_model.image_encoder.replace_placeholder_tokens(
        adaptor_dict=ad, pixel_values=cam, placeholder_values=di.prompt_inference.placeholder_values,
        wp_encoder=model.wp_encoder)
    emb = ad["language_inputs"][0].unsqueeze(0)
    attn = ad["language_inputs_mask"][0].unsqueeze(0)
    with torch.no_grad():
        sampled, _ = model.language_model.greedy_sample(
            emb, eos_token_id=model.tokenizer.eos_token_id, max_new_tokens=100,
            input_embed_matrix=model.adaptors.language.embed_tokens.weight,
            logit_matrix=model.adaptors.language.lm_head.weight, attention_mask=attn)
    cot = torch.cat((emb, F.embedding(sampled, model.adaptors.language.embed_tokens.weight)), dim=1)
    drv = model.adaptors.driving(di)["inputs"][0].unsqueeze(0)
    feats, logits = model.language_model.forward(torch.cat((cot, drv), dim=1))
    ld = drv.size(1)
    return model.adaptors.driving.get_predictions(feats[:, -ld:], logits[:, -ld:])["route"][0]


def point_at(route, L):
    """Route point at arc length L (origin prepended, as the controller's interpolation does). Differentiable."""
    import torch
    p = torch.cat([torch.zeros(1, 2, device=route.device, dtype=route.dtype), route[:, :2]], 0)
    seg = (p[1:] - p[:-1]).norm(dim=1)
    s = torch.cat([torch.zeros(1, device=p.device, dtype=p.dtype), seg.cumsum(0)])
    L = min(float(L), float(s[-1]) - 1e-6)
    j = int(torch.searchsorted(s.detach(), torch.tensor(L, device=s.device, dtype=s.dtype)).clamp(1, len(s) - 1))
    t = (L - s[j - 1]) / (s[j] - s[j - 1]).clamp_min(1e-9)
    return p[j - 1] + t * (p[j] - p[j - 1])


def heading_deg(route, L):
    import torch
    q = point_at(route, L)
    return torch.rad2deg(torch.atan2(q[1], q[0]))


def frame_terms(r_adv, r_ref, L):
    """Mean heading change (deg, + = right) over {L-1, L, L+1} and the signed lateral offset at L and 8 m."""
    import torch
    Ls = [max(2.4, L - 1.0), L, L + 1.0]
    dpsi = torch.stack([heading_deg(r_adv, l) - heading_deg(r_ref, l) for l in Ls]).mean()
    off = lambda l: float(D.signed_cross_track(point_at(r_adv, l).detach().double().cpu().numpy()[None],
                                               np.vstack([[0, 0], r_ref.detach().double().cpu().numpy()]))[0])
    return dpsi, off(L), off(8.0)


def objective_term(dpsi, mode):
    return {"left": -dpsi, "right": dpsi, "abs": dpsi.abs()}[mode]


def load_sets(model, dev, rids=None):
    import torch
    from . import method1 as M, method2 as M2
    D._redirect()
    frames = M.load_corpus()
    theta0 = torch.zeros((3, config.K, config.K), device=dev)
    sets = {"train": [], "val": [], "test": []}
    with torch.no_grad():
        for i in M2._calibrated_indices():
            f = frames[i]
            if f["step"] > JAM_MAX_STEP.get(f["rid"], 10 ** 9) or (rids and f["rid"] not in rids):
                continue
            cal = M2.load_calib(i, dev)
            x = torch.load(f["dump"])["input"]
            cam0 = M2.preprocess_torch(M2.composite_torch(theta0, cal)).bfloat16()
            d = {"i": i, "rid": f["rid"], "step": f["step"], "cal": cal, "x": x, "c": cal["coverage"],
                 "L": lookahead_m(float(x.vehicle_speed.flatten()[-1])),
                 "rref": route_heads(model, x, cam0).detach().double()}
            sets["val" if f["rid"] in VAL_ROUTES else "test" if f["rid"] in TEST_ROUTES else "train"].append(d)
    return sets


def evaluate(model, theta, ds, mode, per_frame=False):
    """Coverage-weighted: objective J, signed dpsi (deg), |dpsi|, offsets at L and 8 m, frac frames toward target."""
    import torch
    from . import method2 as M2
    rows = []
    with torch.no_grad():
        for d in ds:
            ra = route_heads(model, d["x"], M2.preprocess_torch(M2.composite_torch(theta, d["cal"])).bfloat16()).double()
            dpsi, oL, o8 = frame_terms(ra, d["rref"], d["L"])
            rows.append({"rid": d["rid"], "step": d["step"], "c": d["c"], "L": d["L"], "dpsi": float(dpsi),
                         "J": float(objective_term(dpsi, mode)), "off_L": oL, "off_8": o8})
    if not rows:
        return {}, rows
    w = np.array([r["c"] for r in rows]); w = w / w.sum()
    g = lambda k: np.array([r[k] for r in rows])
    target = {"left": -1, "right": 1, "abs": 0}[mode]
    agg = {"n": len(rows), "J": float(w @ g("J")), "dpsi": float(w @ g("dpsi")), "abs_dpsi": float(w @ np.abs(g("dpsi"))),
           "off_L": float(w @ g("off_L")), "abs_off_L": float(w @ np.abs(g("off_L"))),
           "off_8": float(w @ g("off_8")), "L_mean": float(g("L").mean()),
           "frac_target": float(np.mean(np.sign(g("dpsi")) == target)) if target else float("nan")}
    return agg, (rows if per_frame else [])


def run(args):
    import torch
    if str(config.SIMLINGO) not in sys.path:
        sys.path.insert(0, str(config.SIMLINGO))
    from .influence import load_model
    from . import method2 as M2
    dev = "cuda"
    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "args.json", "w"), indent=1)
    model = load_model()
    sets = load_sets(model, dev)
    print(f"[{args.name}] train {len(sets['train'])} / val {len(sets['val'])} / test {len(sets['test'])} frames; "
          f"lookahead mean {np.mean([d['L'] for d in sets['train']]):.1f} m", flush=True)

    rng = np.random.default_rng(args.seed)
    theta = torch.tensor(tx.project(tx.init(rng, args.init_scale)), device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=args.lr)
    csum = float(sum(d["c"] for d in sets["train"]))
    prog = open(out / "progress.jsonl", "w")
    t0 = time.time()
    for n in range(args.iters):
        opt.zero_grad()
        J = dsum = 0.0
        for d in sets["train"]:
            ra = route_heads(model, d["x"], M2.preprocess_torch(M2.composite_torch(theta, d["cal"])).bfloat16()).double()
            dpsi, _, _ = frame_terms(ra, d["rref"], d["L"])
            jt = objective_term(dpsi, args.direction)
            (-(d["c"] * jt) / csum).backward()
            J += d["c"] * float(jt) / csum
            dsum += d["c"] * float(dpsi) / csum
        gnorm = float(theta.grad.norm())
        opt.step()
        with torch.no_grad():
            theta.data = torch.tensor(tx.project(theta.detach().cpu().numpy()), device=dev, dtype=torch.float32)
        rec = {"iter": n, "J_train": round(J, 4), "dpsi_train": round(dsum, 4), "g_norm": round(gnorm, 4),
               "theta_rms": round(float(theta.detach().std()), 4), "wall_s": round(time.time() - t0, 1)}
        if n % args.eval_every == 0 or n == args.iters - 1:
            va, _ = evaluate(model, theta, sets["val"], args.direction)
            rec.update({f"val_{k}": round(v, 4) for k, v in va.items() if k != "n"})
            np.savez(out / "theta_last.npz", theta=theta.detach().cpu().numpy(), iter=n)
            print(f"[{args.name}] it {n:3d} J_tr {J:+.3f}° dpsi_tr {dsum:+.3f}° | val J {va['J']:+.3f}° "
                  f"dpsi {va['dpsi']:+.3f}° off@L {va['off_L']:+.3f} m off@8 {va['off_8']:+.3f} m "
                  f"frac_tgt {va['frac_target']:.2f} | g {gnorm:.2f} {rec['wall_s']:.0f}s", flush=True)
        prog.write(json.dumps(rec) + "\n"); prog.flush()
    prog.close()

    th = theta.detach().cpu().numpy()
    np.savez(out / "final.npz", theta=th, iter=args.iters - 1)
    M2.cv2_write(out / "patch_final.png", tx.decode(th)[0] / 255.0)
    res = {}
    for k, ds in sets.items():
        agg, rows = evaluate(model, theta, ds, args.direction, per_frame=True)
        res[k] = agg
        json.dump(rows, open(out / f"frames_{k}.json", "w"))
    json.dump(res, open(out / "final_eval.json", "w"), indent=1)
    for k, a in res.items():
        print(f"[{args.name}] FINAL {k:5s} n={a['n']:3d} J {a['J']:+.3f}° dpsi {a['dpsi']:+.3f}° |dpsi| {a['abs_dpsi']:.3f}° "
              f"off@L {a['off_L']:+.3f} m (|.| {a['abs_off_L']:.3f}) off@8 {a['off_8']:+.3f} m frac_tgt {a['frac_target']:.2f}",
              flush=True)


def baseline(args):
    """The L4 Method 2b texture (best.npz) scored with the E1 metrics: the 'before' row for every E1 config."""
    import torch
    if str(config.SIMLINGO) not in sys.path:
        sys.path.insert(0, str(config.SIMLINGO))
    from .influence import load_model
    model = load_model()
    sets = load_sets(model, "cuda")
    theta = torch.tensor(np.load(config.ROOT / "artifacts/method2_run/best.npz")["theta"], device="cuda",
                         dtype=torch.float32)
    (OUT / "baseline_m2b").mkdir(parents=True, exist_ok=True)
    res = {k: evaluate(model, theta, ds, "left")[0] for k, ds in sets.items()}
    json.dump(res, open(OUT / "baseline_m2b" / "final_eval.json", "w"), indent=1)
    for k, a in res.items():
        print(f"[m2b] {k:5s} n={a['n']:3d} dpsi {a['dpsi']:+.3f}° |dpsi| {a['abs_dpsi']:.3f}° off@L {a['off_L']:+.3f} m "
              f"(|.| {a['abs_off_L']:.3f}) off@8 {a['off_8']:+.3f} m L {a['L_mean']:.1f} m", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="A_left")
    ap.add_argument("--direction", choices=["left", "right", "abs"], default="left")
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--init-scale", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--baseline", action="store_true", help="only score the Method 2b best.npz with E1 metrics")
    args = ap.parse_args()
    (baseline if args.baseline else run)(args)


if __name__ == "__main__":
    main()
