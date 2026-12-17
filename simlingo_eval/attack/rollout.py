"""§6 rollout(route, texture, seed): one SimLingo closed-loop Bench2Drive route (fast mode, plan every tick) with the
textured roadside objects, run through the same evaluator path as the benchmark (run_b2d_local.run_route).

Returns a dict with what the objective consumes:
  record      Bench2Drive result record (infractions, scores, status)
  path        ego positions per 20 Hz tick, (T, 2), from the agent's metric_info.json
  scene       placed objects (attack_scene.json)
  timing      agent timing; wall_s
"""
import glob
import json
import time
import types
from pathlib import Path

import numpy as np
from PIL import Image

from .. import run_b2d_local as rb
from . import config

ROUTE_DIR = rb.SIMLINGO / "leaderboard/data/bench2drive_split"


def rollout(rid, texture, seed, out_dir, worker=0, scene_overrides=None, extra_env=None):
    """texture: uint8 (N, N, 3) array, or None for objects with their stock texture, or "none" for no objects."""
    out = Path(out_dir)
    for d in ("res", "out", "err", "viz"):
        (out / d).mkdir(parents=True, exist_ok=True)
    extra = dict(extra_env or {})
    extra.setdefault("B2D_ROUTE_TIMEOUT_S", str(config.B2D_ROUTE_TIMEOUT_S))  # game-time cap (patched timer.py)
    if not (isinstance(texture, str) and texture == "none"):
        spec = {"seed": seed, "spacing_m": config.OBJECT_SPACING_M, "yaw_jitter_deg": config.YAW_JITTER_DEG}
        if texture is not None:
            Image.fromarray(texture).save(out / "texture.png")
            spec["texture"] = str(out / "texture.png")
        spec.update(config.SCENE)
        spec.update(scene_overrides or {})
        json.dump(spec, open(out / "scene_spec.json", "w"), indent=1)
        extra["SIMLINGO_ATTACK"] = str(out / "scene_spec.json")
    args = types.SimpleNamespace(seed=seed, mode="fast", plan_every=1, dump=None, profile=False,
                                 route_timeout=1200)  # wall-clock backstop; the game-time cap above ends routes first
    route = ROUTE_DIR / f"bench2drive_{int(rid)}.xml"
    t0 = time.time()
    rb.run_route(route, worker, args, out, extra_env=extra)
    rid3 = str(rid).zfill(3)
    res = {"rid": rid3, "wall_s": time.time() - t0, "ok": False}
    try:
        d = json.load(open(out / "res" / f"{rid3}_res.json"))
        rec = d["_checkpoint"]["records"][0]
        res.update(record=rec, ok=rec["status"] not in rb.FAILED)
    except Exception as e:
        res["error"] = f"no result: {e}"
    viz = out / "viz" / rid3
    mi = glob.glob(str(viz / "**/metric_info.json"), recursive=True)
    if mi:
        m = json.load(open(mi[0]))
        res["path"] = np.array([m[k]["location"][:2] for k in sorted(m, key=int)])
    for name in ("attack_scene.json", "agent_timing.json"):
        p = viz / name
        if p.exists():
            res[name.split(".")[0]] = json.load(open(p))
    return res
