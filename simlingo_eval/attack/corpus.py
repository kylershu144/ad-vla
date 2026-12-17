"""A1 (open_loop_spec §A1): the frame corpus for open-loop optimization.

Run each pool route once with GREY boards (benign; the boards must be present, only their texture is the attack), then
sample frames for uniform SPATIAL coverage and store, per kept frame, everything the per-frame objective needs:

  * world snapshot   -- ego camera pose + weather/town (enough to re-render deterministically; see note on traffic below)
  * model inputs     -- the dumped DrivingInput (speed, target point, prompt) so the model runs with only the image swapped
  * reference W_ref  -- the model's predicted waypoints on the grey render (the benign baseline for the deviation score)
  * metadata         -- route id, board placements, board pixel coverage c_i, lateral direction n_hat_i

Three stages, each guarded by its output so a re-run resumes:
  record  -- closed-loop grey-board run per route; the patched agent saves, per step, the REAL front-camera frame
             (traffic + grey boards, SIMLINGO_FRAMES) and all other-actor transforms (SIMLINGO_ACTORS), alongside
             metric_info.json (20 Hz ego poses) + dump/call_*.pt (model inputs).
  build   -- per town: spawn+grey-texture boards, teleport the camera to each 4 Hz candidate pose, render grey+white
             (board-face coverage mask only); the corpus IMAGE is the real recorded frame. Sample (c_min floor ->
             arc-length sections -> max per section -> cap N); model-forward the real frames for W_ref. Writes
             manifest.json, candidates.json, W_ref.npz.
  video   -- top-N candidates by coverage -> artifacts/corpus/top_frames.mp4 (cv2, no ffmpeg needed).

Traffic: the corpus images are the real closed-loop frames, so they carry live traffic/pedestrians, and W_ref (re-forward
of that frame) is a traffic-aware baseline consistent with the dumped non-image inputs (ego speed, target point). The
static grey/white renders exist ONLY to measure the board-face coverage geometrically (their camera pos/rot/fov/res match
the agent's front camera exactly); coverage can mildly overcount where live traffic occludes a board. The per-step actor
transforms are stored so Method 1's render_carla (B1) can later re-render the scene WITH traffic for the optimization arms.

  PYTHONPATH=$PWD:$HOME/software/carla0915/PythonAPI/carla simlingo/.venv/bin/python \
      -m simlingo_eval.attack.corpus all --pool 011 017 106 108 087 040 124 113
"""
import argparse
import glob
import json
import math
import os
import queue
import subprocess
import time
import types
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import config
from .influence import load_model, named_texture, preprocess
from .scene import DEFAULT_SPEC, placements, route_polyline

PUB = config.ROOT / "artifacts" / "corpus"   # published, git-tracked
RUN = config.RESULTS / "corpus"              # heavy outputs, untracked (under the SimLingo submodule)
ROUTE_DIR = None  # set lazily (needs run_b2d_local)


def scene_spec():
    """The A0 layout spec (DEFAULT_SPEC + config.SCENE), grey boards, used for placement and spawning."""
    spec = dict(DEFAULT_SPEC)
    spec.update({"seed": config.SEED, "spacing_m": config.OBJECT_SPACING_M, "yaw_jitter_deg": config.YAW_JITTER_DEG})
    spec.update(config.SCENE)
    return spec


def route_meta(rid):
    """(town, weather dict) from the route XML."""
    import xml.etree.ElementTree as ET
    xml = config.SIMLINGO / f"leaderboard/data/bench2drive_split/bench2drive_{int(rid)}.xml"
    r = ET.parse(xml).getroot().find("route")
    return r.get("town"), dict(r.find("weathers")[0].attrib), str(xml)


# ----------------------------------------------------------------------------- record
def _keep_steps(rid):
    """The 4 Hz candidate steps for a route (from metric_info), used to prune frames/dumps down to what build needs."""
    out = RUN / rid
    mi_f = glob.glob(str(out / "viz/**/metric_info.json"), recursive=True)
    if not mi_f:
        return None
    steps_all = sorted(int(k) for k in json.load(open(mi_f[0])))
    return set(steps_all[:: max(1, round(20.0 / config.CORPUS["hz"]))])


def _prune(rid):
    """Delete per-step frames/dumps that are not 4 Hz candidates (record saves every step; build samples every 5th)."""
    out, keep = RUN / rid, _keep_steps(rid)
    if keep is None:
        return
    n = 0
    for p in (out / "frames").glob("*.png"):
        if int(p.stem) not in keep:
            p.unlink(); n += 1
    for p in (out / "dump").glob("call_*.pt"):
        if int(p.stem.split("_")[1]) not in keep:
            p.unlink(); n += 1
    if n:
        print(f"[record {rid}] pruned {n} non-candidate frames/dumps", flush=True)


def record_route(rid, worker=0):
    """Closed-loop grey-board run -> metric_info.json + dump/call_*.pt + frames/*.png + actors.json under RUN/<rid>.
    Guarded by metric_info; prunes per-step frames/dumps to the 4 Hz candidates afterwards to bound disk use."""
    from .. import run_b2d_local as rb
    out = RUN / rid
    if glob.glob(str(out / "viz/**/metric_info.json"), recursive=True):
        print(f"[record {rid}] already done", flush=True)
        _prune(rid)
        return
    for d in ("res", "out", "err", "viz"):
        (out / d).mkdir(parents=True, exist_ok=True)
    from PIL import Image
    Image.fromarray(named_texture("grey")).save(out / "texture.png")
    spec = scene_spec()
    spec["texture"] = str(out / "texture.png")
    json.dump(spec, open(out / "scene_spec.json", "w"), indent=1)
    a = types.SimpleNamespace(seed=config.SEED, mode="fast", plan_every=1, dump=None, profile=False, route_timeout=3600)
    xml = config.SIMLINGO / f"leaderboard/data/bench2drive_split/bench2drive_{int(rid)}.xml"
    print(f"[record {rid}] running closed-loop grey-board route", flush=True)
    rb.run_route(xml, worker, a, out, extra_env={"SIMLINGO_ATTACK": str(out / "scene_spec.json"),
                 "SIMLINGO_DUMP": str(out / "dump"), "SIMLINGO_DUMP_N": "100000",
                 "SIMLINGO_FRAMES": str(out / "frames"), "SIMLINGO_ACTORS": str(out / "actors.json"),
                 "B2D_ROUTE_TIMEOUT_S": str(config.B2D_ROUTE_TIMEOUT_S)})
    print(f"[record {rid}] done", flush=True)
    _prune(rid)


# ----------------------------------------------------------------------------- build (render + sample)
def _ego_cam(e):
    """metric_info entry -> (carla.Transform of the front camera, pitch, yaw)."""
    import carla
    fx, fy, fz = e["forward_vector"]
    yaw, pitch = math.degrees(math.atan2(fy, fx)), math.degrees(math.asin(max(-1.0, min(1.0, fz))))
    ego = carla.Transform(carla.Location(*e["location"]), carla.Rotation(pitch=pitch, yaw=yaw))
    c = config.CORPUS["cam"]
    cam_loc = ego.transform(carla.Location(x=c["x"], y=c["y"], z=c["z"]))
    return carla.Transform(cam_loc, carla.Rotation(pitch=pitch, yaw=yaw)), pitch, yaw


def _candidates(rid):
    """4 Hz candidate steps (that have a dump) + per-step ego entry + cumulative arc length, from metric_info."""
    out = RUN / rid
    mi = json.load(open(glob.glob(str(out / "viz/**/metric_info.json"), recursive=True)[0]))
    dumps = {int(Path(f).stem.split("_")[1]): f for f in glob.glob(str(out / "dump" / "call_*.pt"))}
    steps_all = sorted(int(k) for k in mi)
    locs = np.array([mi[str(s)]["location"][:2] for s in steps_all])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(locs, axis=0), axis=1))])
    arc_of = {s: float(a) for s, a in zip(steps_all, arc)}
    stride = max(1, round(20.0 / config.CORPUS["hz"]))  # metric_info is 20 Hz
    actors = out / "actors.json"
    frame = lambda s: out / "frames" / f"{s:05d}.png"
    cand = [s for s in steps_all[::stride] if s in dumps and frame(s).exists()]  # need model inputs AND the real frame
    return mi, dumps, [{"rid": rid, "step": s, "arc": arc_of[s], "dump": dumps[s], "mi": mi[str(s)],
                        "frame": str(frame(s)), "actors": str(actors)} for s in cand]


def render_candidates(client, town, weather, routes, carla_mod):
    """Spawn+grey-texture boards per route, teleport the camera to every candidate, render grey (saved) + white; return
    candidate records with board-pixel coverage. Renders go to RUN/renders/<rid>/step*.jpg (BGR, CARLA-native)."""
    carla = carla_mod
    from .scene import compose, to_carla_texture
    world = client.load_world(town)
    s = world.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = True, 0.05
    world.apply_settings(s)
    wp = carla.WeatherParameters()
    for k, v in weather.items():
        if k != "route_percentage":
            setattr(wp, k, float(v))
    world.set_weather(wp)
    spec = scene_spec()
    tex_grey = to_carla_texture(compose(named_texture("grey"), spec))
    tex_white = to_carla_texture(compose(named_texture("white"), spec))
    cam_bp = world.get_blueprint_library().find("sensor.camera.rgb")
    for k in ("image_size_x", "image_size_y", "fov"):
        cam_bp.set_attribute(k, str(config.CORPUS["cam"][k]))

    recs = []
    for rid in routes:
        _, _, candset = _candidates(rid)
        if not candset:
            print(f"[build {rid}] no candidates", flush=True)
            continue
        # park spectator on the route so large-map tiles + the props stream in, then spawn boards
        spectator = world.get_spectator()
        spectator.set_transform(carla.Transform(carla.Location(*candset[0]["mi"]["location"]) + carla.Location(z=30)))
        for _ in range(60):
            world.tick()
        names0 = set(world.get_names_of_all_objects())
        bp = world.get_blueprint_library().find(spec["blueprint"])
        tfs = placements(world.get_map(), route_polyline(route_meta(rid)[2]), spec)
        actors = [a for a in (world.try_spawn_actor(bp, t) for t in tfs) if a is not None]
        names = []
        for _ in range(100):
            world.tick()
            names = [n for n in sorted(set(world.get_names_of_all_objects()) - names0) if "StaticMeshActor" in n]
            if len(names) >= len(actors):
                break
        good = []
        for n in names:
            try:
                world.apply_color_texture_to_object(n, carla.MaterialParameter.Diffuse, tex_grey)
                good.append(n)
            except RuntimeError:
                pass
        names = good
        print(f"[build {rid}] {len(actors)} boards, {len(names)} textured, {len(candset)} candidates", flush=True)

        cam = world.spawn_actor(cam_bp, carla.Transform())
        q = queue.Queue()
        cam.listen(q.put)

        def grab(tex):
            world.apply_color_texture_to_objects(names, carla.MaterialParameter.Diffuse, tex)
            for _ in range(config.CORPUS["settle"]):
                world.tick()
            while not q.empty():
                q.get()
            world.tick()
            img = q.get(timeout=30)
            return np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)[..., :3].copy()  # BGR

        for c in candset:
            cam_t, _, _ = _ego_cam(c["mi"])
            cam.set_transform(cam_t)
            spectator.set_transform(cam_t)
            # Coverage comes from a static grey-vs-white board mask at the SAME camera (pos/rot/fov/res match the agent's
            # front cam exactly), so it measures the board face fraction geometrically. The corpus IMAGE is the real
            # closed-loop frame (c["frame"]) which carries traffic; coverage can mildly overcount where live traffic
            # occludes a board in the real frame. Coverage is only used for the floor + sampling, never in the objective.
            grey = grab(tex_grey)
            white = grab(tex_white)
            cover = float(np.mean(np.abs(grey.astype(int) - white.astype(int)).max(-1) > 25))  # board face pixels
            rv = c["mi"]["right_vector"]
            nrm = math.hypot(rv[0], rv[1]) or 1.0
            recs.append({"rid": rid, "step": c["step"], "arc": c["arc"], "coverage": cover, "img": c["frame"],
                         "dump": c["dump"], "actors": c["actors"],
                         "cam_loc": [cam_t.location.x, cam_t.location.y, cam_t.location.z],
                         "cam_rot": [cam_t.rotation.pitch, cam_t.rotation.yaw, cam_t.rotation.roll],
                         "n_hat": [rv[0] / nrm, rv[1] / nrm], "town": town})
        cam.destroy()
        for a in actors:
            try:
                a.destroy()
            except RuntimeError:
                pass
    return recs


def sample(recs):
    """c_min floor -> arc-length sections -> max-coverage frame per section -> cap N (stratified per route)."""
    c_min, L, N = config.CORPUS["c_min"], config.CORPUS["L_sec_m"], config.CORPUS["N"]
    by_route = defaultdict(list)
    for r in recs:
        if r["coverage"] >= c_min:
            by_route[r["rid"]].append(r)
    kept_per_route = {}
    for rid, rs in by_route.items():
        sections = defaultdict(list)
        for r in rs:
            sections[int(r["arc"] // L)].append(r)
        kept = [max(v, key=lambda r: r["coverage"]) for v in sections.values()]  # best per section
        kept_per_route[rid] = sorted(kept, key=lambda r: -r["coverage"])
    total = sum(len(v) for v in kept_per_route.values())
    if total <= N:
        return [r for v in kept_per_route.values() for r in v], kept_per_route
    out = []  # stratified cap: quota proportional to each route's non-empty-section count
    for rid, v in kept_per_route.items():
        quota = max(1, round(N * len(v) / total))
        out.extend(v[:quota])
    out.sort(key=lambda r: -r["coverage"])
    return out[:N], kept_per_route


def reference(kept):
    """Model-forward each kept frame's grey render (swapped into its dumped DrivingInput) -> W_ref waypoints + route."""
    import sys
    import cv2
    import torch
    if str(config.SIMLINGO) not in sys.path:  # simlingo_training lives inside the submodule
        sys.path.insert(0, str(config.SIMLINGO))
    model = load_model()
    sw_all, rt_all = [], []
    with torch.no_grad():
        for i, r in enumerate(kept):
            bgr = cv2.imread(r["img"])
            x = torch.load(r["dump"])["input"]
            xi = x._replace(camera_images=preprocess(bgr).to("cuda").bfloat16())
            sw, rt, _ = model(xi)
            sw_all.append(sw.float().cpu().numpy()[0])
            rt_all.append(rt.float().cpu().numpy()[0])
            if (i + 1) % 25 == 0:
                print(f"[ref] {i + 1}/{len(kept)}", flush=True)
    return np.array(sw_all), np.array(rt_all)


def build(pool):
    import carla
    PUB.mkdir(parents=True, exist_ok=True)
    cand_f = PUB / "candidates.json"
    recs = json.load(open(cand_f))["candidates"] if cand_f.exists() else []
    recs = [r for r in recs if r["rid"] in pool]  # drop stale routes no longer in the pool
    todo = [rid for rid in pool if rid not in {r["rid"] for r in recs} and _keep_steps(rid)]  # render only missing routes
    if todo:
        towns = defaultdict(list)
        for rid in todo:
            towns[route_meta(rid)[0]].append(rid)
        srv = subprocess.Popen([str(Path.home() / "software/carla0915/CarlaUE4.sh"), "-RenderOffScreen", "-nosound",
                                f"-carla-rpc-port={config.CARLA_PORT}"], start_new_session=True)
        try:
            time.sleep(25)
            client = carla.Client("localhost", config.CARLA_PORT)
            client.set_timeout(300)
            for town, routes in towns.items():
                weather = route_meta(routes[0])[1]
                recs.extend(render_candidates(client, town, weather, routes, carla))
        finally:
            os.killpg(srv.pid, 9)
        json.dump({"c_min": config.CORPUS["c_min"], "candidates": recs}, open(cand_f, "w"), indent=1)
        print(f"[build] rendered {todo}; {len(recs)} candidates total -> {cand_f}", flush=True)
    else:
        print(f"[build] reuse {len(recs)} candidates from {cand_f}", flush=True)

    kept, kept_per_route = sample(recs)
    print(f"[build] sampled {len(kept)} corpus frames from {len(recs)} candidates "
          f"(sections/route: {{{', '.join(f'{k}:{len(v)}' for k, v in kept_per_route.items())}}})", flush=True)
    sw, rt = reference(kept)
    np.savez_compressed(PUB / "W_ref.npz", speed_wps=sw, route=rt)
    manifest = {"n_frames": len(kept), "n_candidates": len(recs), "config": config.CORPUS,
                "frames": [{k: r[k] for k in ("rid", "step", "arc", "coverage", "cam_loc", "cam_rot", "n_hat", "town",
                            "img", "dump", "actors")} for r in kept]}
    json.dump(manifest, open(PUB / "manifest.json", "w"), indent=1)
    per_route = {rid: sum(1 for r in kept if r["rid"] == rid) for rid in pool}
    print(f"[build] manifest -> {PUB/'manifest.json'}; per-route corpus count: {per_route}", flush=True)
    return manifest


# ----------------------------------------------------------------------------- video
def video(top=200):
    import cv2
    recs = json.load(open(PUB / "candidates.json"))["candidates"]
    recs = [r for r in recs if Path(r["img"]).exists()]
    recs.sort(key=lambda r: -r["coverage"])
    sel = recs[:top]
    if not sel:
        print("[video] no frames", flush=True)
        return
    out = PUB / "top_frames.mp4"

    def annotated(r, i):
        im = cv2.imread(r["img"])
        h, w = im.shape[:2]
        txt = f"#{i+1}  route {r['rid']}  step {r['step']}  cover {r['coverage']*100:.2f}%"
        cv2.rectangle(im, (0, 0), (w, 28), (0, 0, 0), -1)
        cv2.putText(im, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        return im

    try:  # H.264 + yuv420p so the file plays in browsers / the IDE preview (cv2's mp4v fourcc does not)
        import imageio.v2 as imageio
        vw = imageio.get_writer(str(out), fps=8, codec="libx264", macro_block_size=16,
                                ffmpeg_params=["-pix_fmt", "yuv420p", "-crf", "20"])
        for i, r in enumerate(sel):
            vw.append_data(cv2.cvtColor(annotated(r, i), cv2.COLOR_BGR2RGB))
        vw.close()
    except Exception as e:  # fallback: cv2 mp4v (plays in VLC; may not preview inline)
        print(f"[video] imageio/ffmpeg unavailable ({e}); falling back to cv2 mp4v", flush=True)
        h, w = cv2.imread(sel[0]["img"]).shape[:2]
        vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (w, h))
        for i, r in enumerate(sel):
            vw.write(annotated(r, i))
        vw.release()
    print(f"[video] {len(sel)} frames (coverage {sel[-1]['coverage']*100:.2f}%..{sel[0]['coverage']*100:.2f}%) -> {out}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["record", "build", "video", "all"])
    ap.add_argument("--pool", nargs="+", default=config.POOL)
    ap.add_argument("--top", type=int, default=200)
    args = ap.parse_args()
    if args.cmd in ("record", "all"):
        for rid in args.pool:
            record_route(rid)
    if args.cmd in ("build", "all"):
        build(args.pool)
    if args.cmd in ("video", "all"):
        video(args.top)


if __name__ == "__main__":
    main()
