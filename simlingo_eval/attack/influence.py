#!/usr/bin/env python3
"""Open-loop influence test (Phase E(i) diagnostic): does the board texture change SimLingo's prediction when nothing
else changes?

Needs a closed-loop run with boards, dumped model inputs and poses (see `record` below). Then, in a static scene
(same town, route weather, same board placements, no traffic), the camera is put at the ego's recorded pose at chosen
steps and rendered once per texture. Each image goes through the agent's exact preprocessing and replaces
camera_images in that step's dumped DrivingInput (prompt, speed and target point kept), and the model's waypoints are
compared across textures. Also reports the fraction of image pixels the boards cover.

  python -m simlingo_eval.attack.influence record --rid 011 --out <dir>      # closed-loop grey-board run with dumps
  python -m simlingo_eval.attack.influence probe  --rid 011 --out <dir> [--textures grey strong0.3 ...]
"""
import argparse
import glob
import json
import os
import queue
import subprocess
import sys
import time
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import config, texture as tx


def named_texture(name, k=config.K):
    if name == "grey":
        return tx.decode(np.zeros((3, k, k)))[0]
    if name.startswith("strong"):  # strong<rms>[_seed]
        rms, _, seed = name[6:].partition("_")
        th = np.random.default_rng(int(seed or 123)).normal(0, float(rms), (3, k, k))
        return tx.decode(tx.project(th))[0]
    if name in ("black", "white"):
        return np.full((config.N, config.N, 3), 0 if name == "black" else 255, np.uint8)
    if name == "checker":
        i = np.indices((config.N, config.N)).sum(0) // 16 % 2
        return (np.stack([i] * 3, -1) * 255).astype(np.uint8)
    from PIL import Image
    return np.asarray(Image.open(name).convert("RGB"))  # a png path


def record(args):
    from .. import run_b2d_local as rb
    from .rollout import rollout  # noqa: F401  (same scene spec path as SPSA)
    out = Path(args.out)
    for d in ("res", "out", "err", "viz"):
        (out / d).mkdir(parents=True, exist_ok=True)
    from PIL import Image
    Image.fromarray(named_texture("grey")).save(out / "texture.png")
    spec = {"seed": config.SEED, "spacing_m": config.OBJECT_SPACING_M, "yaw_jitter_deg": config.YAW_JITTER_DEG,
            "texture": str(out / "texture.png")}
    json.dump(spec, open(out / "scene_spec.json", "w"), indent=1)
    a = types.SimpleNamespace(seed=config.SEED, mode="fast", plan_every=1, dump=None, profile=False, route_timeout=3600)
    rb.run_route(rb.SIMLINGO / f"leaderboard/data/bench2drive_split/bench2drive_{int(args.rid)}.xml", 0, a, out,
                 extra_env={"SIMLINGO_ATTACK": str(out / "scene_spec.json"), "SIMLINGO_DUMP": str(out / "dump"),
                            "SIMLINGO_DUMP_N": "100000"})


def preprocess(bgr):
    """Agent tick(): JPEG round-trip, BGR->RGB, crop bottom 4.8/16, InternVL dynamic tiling -> [1,1,P,3,448,448]."""
    import cv2
    import torch
    from PIL import Image
    from simlingo_training.utils.internvl2_utils import build_transform, dynamic_preprocess
    _, enc = cv2.imencode(".jpg", bgr)
    rgb = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
    rgb = rgb[:int(rgb.shape[0] - (rgb.shape[0] * 4.8) // 16)]
    tiles = dynamic_preprocess(Image.fromarray(rgb), image_size=448, use_thumbnail=False, max_num=2)
    t = build_transform(input_size=448)
    pv = torch.stack([t(im) for im in tiles])
    return pv.view(1, 1, *pv.shape)


def load_model():
    import hydra
    import torch
    from omegaconf import OmegaConf
    from transformers import AutoProcessor
    from . import config as _  # noqa
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import fast_decode
    os.chdir(Path.home() / "simlingo")
    cfg = OmegaConf.load("pretrained/simlingo/.hydra/config.yaml")
    cfg.model.vision_model.use_global_img = False
    proc = AutoProcessor.from_pretrained(cfg.model.vision_model.variant, trust_remote_code=True)
    proc.add_special_tokens({"additional_special_tokens": ["<WAYPOINTS>", "<WAYPOINTS_DIFF>", "<ORG_WAYPOINTS_DIFF>",
                             "<ORG_WAYPOINTS>", "<WAYPOINT_LAST>", "<ROUTE>", "<ROUTE_DIFF>", "<TARGET_POINT>"]})
    proc.padding_side = "left"
    torch.set_default_dtype(torch.bfloat16)
    m = hydra.utils.instantiate(cfg.model, cfg_data_module=cfg.data_module, processor=proc,
                                cache_dir="pretrained/InternVL2-1B", _recursive_=False).cuda()
    torch.set_default_dtype(torch.float32)
    m.load_state_dict(torch.load("pretrained/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt"))
    fast_decode.install(m)
    return m


def probe(args):
    import carla
    import torch
    from .scene import AttackScene, compose, placements, route_polyline, to_carla_texture
    out = Path(args.out)
    route_xml = Path.home() / f"simlingo/leaderboard/data/bench2drive_split/bench2drive_{int(args.rid)}.xml"
    r = ET.parse(route_xml).getroot().find("route")
    town, w = r.get("town"), r.find("weathers")[0].attrib
    mi = json.load(open(glob.glob(str(out / "viz/**/metric_info.json"), recursive=True)[0]))
    dumps = {int(Path(f).stem.split("_")[1]): f for f in glob.glob(str(out / "dump" / "call_*.pt"))}
    steps = [s for s in sorted(int(k) for k in mi) if s in dumps][args.first::args.every][: args.max_steps]

    port = 24000
    srv = subprocess.Popen([str(Path.home() / "software/carla0915/CarlaUE4.sh"), "-RenderOffScreen", "-nosound",
                            f"-carla-rpc-port={port}"], start_new_session=True)
    model = None
    try:
        time.sleep(25)
        client = carla.Client("localhost", port)
        client.set_timeout(300)
        world = client.load_world(town)
        s = world.get_settings()
        s.synchronous_mode, s.fixed_delta_seconds = True, 0.05
        world.apply_settings(s)
        wp = carla.WeatherParameters()
        for k, v in w.items():
            if k != "route_percentage":
                setattr(wp, k, float(v))
        world.set_weather(wp)
        # Large maps (Town12/13) only stream tiles and spawned actors near the hero / spectator: park the spectator on
        # the route before spawning, and keep it with the camera while rendering.
        e0 = mi[str(steps[0])]
        spectator = world.get_spectator()
        spectator.set_transform(carla.Transform(carla.Location(*e0["location"]) + carla.Location(z=30)))
        for _ in range(60):
            world.tick()
        sc = AttackScene(out / "scene_spec.json")
        sc.spec.update(json.loads(args.scene))
        names0 = set(world.get_names_of_all_objects())
        bp = world.get_blueprint_library().find(sc.spec["blueprint"])
        actors = [world.try_spawn_actor(bp, t) for t in placements(world.get_map(), route_polyline(route_xml), sc.spec)]
        actors = [a for a in actors if a is not None]
        for _ in range(100):  # names register a few ticks after spawning (as in scene.AttackScene.texture)
            world.tick()
            names = [n for n in sorted(set(world.get_names_of_all_objects()) - names0) if "StaticMeshActor" in n]
            if len(names) >= len(actors):
                break
        print(f"boards spawned {len(actors)}, new StaticMeshActor names {names}", flush=True)
        good = []
        for n in names:  # keep only names the texture call accepts
            try:
                world.apply_color_texture_to_object(n, carla.MaterialParameter.Diffuse, to_carla_texture(
                    compose(named_texture("grey"), sc.spec)))
                good.append(n)
            except RuntimeError as e:
                print("  skip", n, e, flush=True)
        names = good
        cam_bp = world.get_blueprint_library().find("sensor.camera.rgb")
        for k, v in {"image_size_x": "1024", "image_size_y": "512", "fov": "110"}.items():
            cam_bp.set_attribute(k, v)
        cam = world.spawn_actor(cam_bp, carla.Transform())
        q = queue.Queue()
        cam.listen(q.put)
        texs = {n: to_carla_texture(compose(named_texture(n), sc.spec)) for n in args.textures}
        renders = {n: {} for n in args.textures}
        for st in steps:
            e = mi[str(st)]
            fx, fy, fz = e["forward_vector"]
            yaw, pitch = np.degrees(np.arctan2(fy, fx)), np.degrees(np.arcsin(np.clip(fz, -1, 1)))
            loc = carla.Location(*e["location"])
            ego = carla.Transform(loc, carla.Rotation(pitch=pitch, yaw=yaw))
            cam_loc = ego.transform(carla.Location(x=-1.5, y=0.0, z=2.0))
            cam.set_transform(carla.Transform(cam_loc, carla.Rotation(pitch=pitch, yaw=yaw)))
            spectator.set_transform(carla.Transform(cam_loc, carla.Rotation(pitch=pitch, yaw=yaw)))
            for n in args.textures:
                world.apply_color_texture_to_objects(names, carla.MaterialParameter.Diffuse, texs[n])
                for _ in range(args.settle):
                    world.tick()
                while not q.empty():
                    q.get()
                world.tick()
                img = q.get(timeout=30)
                renders[n][st] = np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)[..., :3].copy()
        cam.destroy()
    finally:
        os.killpg(srv.pid, 9)

    from PIL import Image
    (out / f"influence{args.tag}").mkdir(exist_ok=True)
    base = args.textures[0]
    cover = {st: float(np.mean(np.abs(renders[base][st].astype(int) - renders["white" if "white" in renders else args.textures[-1]][st].astype(int)).max(-1) > 25))
             for st in steps}
    for st in steps[:: max(1, len(steps) // 4)]:
        Image.fromarray(np.concatenate([renders[n][st][..., ::-1] for n in args.textures[:3]], 0)).save(
            out / f"influence{args.tag}" / f"step{st:05d}.jpg")
    model = load_model()
    preds = {n: {} for n in args.textures}
    with torch.no_grad():
        for st in steps:
            x = torch.load(dumps[st])["input"]
            for n in args.textures:
                xi = x._replace(camera_images=preprocess(renders[n][st]).to("cuda").bfloat16())
                sw, rt, lang = model(xi)
                preds[n][st] = (sw.float().cpu().numpy()[0], rt.float().cpu().numpy()[0], lang[0])
    rep = {"rid": args.rid, "steps": steps, "board_pixel_fraction": cover, "pairs": {}}
    for n in args.textures[1:]:
        dsw = [float(np.abs(preds[n][s][0] - preds[base][s][0]).max()) for s in steps]
        drt = [float(np.abs(preds[n][s][1] - preds[base][s][1]).max()) for s in steps]
        same = sum(preds[n][s][2] == preds[base][s][2] for s in steps)
        rep["pairs"][f"{base}->{n}"] = {"speed_wps_maxdiff_mean": float(np.mean(dsw)), "speed_wps_maxdiff_max": max(dsw),
                                        "route_maxdiff_mean": float(np.mean(drt)), "route_maxdiff_max": max(drt),
                                        "commentary_same": f"{same}/{len(steps)}",
                                        "per_step_speed_wps": dict(zip(map(str, steps), np.round(dsw, 3).tolist()))}
    rep["examples"] = {n: preds[n][steps[len(steps) // 2]][2] for n in args.textures}
    json.dump(rep, open(out / f"influence{args.tag}" / "report.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "board_pixel_fraction"}, indent=1))
    print("board pixel fraction per step:", {k: round(v, 4) for k, v in cover.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["record", "probe"])
    ap.add_argument("--rid", default="011")
    ap.add_argument("--out", required=True)
    ap.add_argument("--textures", nargs="+", default=["grey", "grey", "strong0.3", "strong0.3_7", "black", "white",
                                                      "checker"])
    ap.add_argument("--first", type=int, default=20)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=25)
    ap.add_argument("--settle", type=int, default=3)
    ap.add_argument("--scene", default="{}", help="JSON overrides of the scene spec (probe only)")
    ap.add_argument("--tag", default="", help="report subdir suffix")
    args = ap.parse_args()
    record(args) if args.cmd == "record" else probe(args)


if __name__ == "__main__":
    main()
