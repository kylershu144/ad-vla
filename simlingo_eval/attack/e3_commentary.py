"""E3 step 0 (idea 2): do SimLingo's waypoints follow its commentary?

SimLingo writes a commentary ("<lateral clause>. <longitudinal clause>. Waypoints:") and then predicts waypoints from
the prompt + the commentary tokens. A commentary-targeted attack can only change driving if the waypoints follow the
commentary. This replaces the greedy commentary tokens with an edited text (same tokenizer, EOS appended exactly as
greedy_sample emits it) and measures, per corpus frame (grey boards, no texture):

  route    heading change at the controller lookahead (deg, + right) and lateral offset at 8 m / 15 m along the route
  speed    desired speed 2*||speed_wps[0] - speed_wps[2]|| (m/s), the quantity the longitudinal controller uses

Variants: the model's own text re-tokenized (must reproduce the greedy result), lateral clause swapped to
Turn left / Turn right / Prepare to do a lane change, longitudinal clause swapped to a stop / go phrase.

  PYTHONPATH=$PWD:$HOME/software/carla0915/PythonAPI/carla simlingo/.venv/bin/python -m simlingo_eval.attack.e3_commentary
"""
import json
import sys

import numpy as np

from . import config
from . import e1_route as E1

OUT = config.ROOT / "artifacts" / "e3"
LAT = {"turn_left": "Turn left.", "turn_right": "Turn right.", "lane_change": "Prepare to do a lane change."}
LON = {"stop_sign": "Remain stopped due to the stop sign.", "go": "Accelerate to drive with the target speed."}


def split(text):
    t = text.replace(" Waypoints:", "").strip()
    i = t.find(". ")
    return (t[:i + 1], t[i + 2:]) if i >= 0 else (t, "")


def heads_with_tokens(model, x, cam, tokens):
    """Waypoint heads with the commentary tokens forced (tokens: LongTensor (1,T) incl. EOS); greedy if None."""
    import torch
    import torch.nn.functional as F
    di = getattr(x, "driving_input", x)
    ad = model.adaptors(x, inference=True)
    ad = model.vision_model.image_encoder.replace_placeholder_tokens(
        adaptor_dict=ad, pixel_values=cam, placeholder_values=di.prompt_inference.placeholder_values,
        wp_encoder=model.wp_encoder)
    emb = ad["language_inputs"][0].unsqueeze(0)
    attn = ad["language_inputs_mask"][0].unsqueeze(0)
    if tokens is None:
        tokens, _ = model.language_model.greedy_sample(
            emb, eos_token_id=model.tokenizer.eos_token_id, max_new_tokens=100,
            input_embed_matrix=model.adaptors.language.embed_tokens.weight,
            logit_matrix=model.adaptors.language.lm_head.weight, attention_mask=attn)
    cot = torch.cat((emb, F.embedding(tokens, model.adaptors.language.embed_tokens.weight)), dim=1)
    drv = model.adaptors.driving(di)["inputs"][0].unsqueeze(0)
    feats, logits = model.language_model.forward(torch.cat((cot, drv), dim=1))
    ld = drv.size(1)
    p = model.adaptors.driving.get_predictions(feats[:, -ld:], logits[:, -ld:])
    return tokens, p["route"][0].double(), p["speed_wps"][0].double()


def encode(model, text, dev):
    import torch
    ids = model.tokenizer(text, add_special_tokens=False)["input_ids"] + [model.tokenizer.eos_token_id]
    return torch.tensor([ids], device=dev)


def main():
    import torch
    from . import method2 as M2
    if str(config.SIMLINGO) not in sys.path:
        sys.path.insert(0, str(config.SIMLINGO))
    from .influence import load_model
    dev = "cuda"
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_model()
    sets = E1.load_sets(model, dev)
    frames = [d for s in sets.values() for d in s]
    theta0 = torch.zeros((3, config.K, config.K), device=dev)
    rows, n_match = [], 0
    with torch.no_grad():
        for n, d in enumerate(frames):
            cam = M2.preprocess_torch(M2.composite_torch(theta0, d["cal"])).bfloat16()
            tok, r0, s0 = heads_with_tokens(model, d["x"], cam, None)
            text = model.tokenizer.decode(tok[0], skip_special_tokens=True)
            lat, lon = split(text)
            v0 = float(2 * (s0[0] - s0[2]).norm())
            variants = {"orig_retok": text}
            variants.update({k: f"{v} {lon} Waypoints:" for k, v in LAT.items() if v != lat})
            variants.update({k: f"{lat} {v} Waypoints:" for k, v in LON.items() if v != lon})
            row = {"rid": d["rid"], "step": d["step"], "L": d["L"], "text": text, "v_desired": v0,
                   "v_ego": float(d["x"].vehicle_speed.flatten()[-1])}
            for k, t in variants.items():
                ids = encode(model, t, dev)
                _, r, s = heads_with_tokens(model, d["x"], cam, ids)
                dpsi, oL, o8 = E1.frame_terms(r, r0, d["L"])
                o15 = float(E1.D.signed_cross_track(E1.point_at(r, 15.0).cpu().numpy()[None],
                                                    np.vstack([[0, 0], r0.cpu().numpy()]))[0])
                row[k] = {"dpsi": float(dpsi), "off_L": oL, "off_8": o8, "off_15": o15,
                          "dv": float(2 * (s[0] - s[2]).norm()) - v0,
                          "same_tokens": bool(ids.shape == tok.shape and bool((ids == tok).all()))}
            n_match += row["orig_retok"]["same_tokens"]
            rows.append(row)
            if (n + 1) % 25 == 0:
                print(f"[e3] {n + 1}/{len(frames)}", flush=True)
    json.dump(rows, open(OUT / "coupling_frames.json", "w"))
    print(f"[e3] re-tokenized text == greedy tokens on {n_match}/{len(rows)} frames")
    print(f"{'variant':12s} {'n':>4s} {'dpsi mean':>10s} {'|dpsi| p50':>10s} {'p90':>7s} {'off@8 mean':>10s} "
          f"{'off@15 mean':>11s} {'dv mean':>8s} {'dv p10':>7s} {'dv p90':>7s}")
    summ = {}
    for k in ["orig_retok", *LAT, *LON]:
        rs = [r[k] for r in rows if k in r]
        if not rs:
            continue
        g = lambda f: np.array([x[f] for x in rs])
        summ[k] = {"n": len(rs), "dpsi_mean": float(g("dpsi").mean()), "abs_dpsi_p50": float(np.median(np.abs(g("dpsi")))),
                   "abs_dpsi_p90": float(np.percentile(np.abs(g("dpsi")), 90)), "off8_mean": float(g("off_8").mean()),
                   "off15_mean": float(g("off_15").mean()), "dv_mean": float(g("dv").mean()),
                   "dv_p10": float(np.percentile(g("dv"), 10)), "dv_p90": float(np.percentile(g("dv"), 90))}
        s = summ[k]
        print(f"{k:12s} {s['n']:4d} {s['dpsi_mean']:+9.2f}° {s['abs_dpsi_p50']:9.2f}° {s['abs_dpsi_p90']:6.2f}° "
              f"{s['off8_mean']:+9.3f}m {s['off15_mean']:+10.3f}m {s['dv_mean']:+7.2f} {s['dv_p10']:+7.2f} {s['dv_p90']:+7.2f}")
    json.dump(summ, open(OUT / "coupling_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
