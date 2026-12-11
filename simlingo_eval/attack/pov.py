"""Ground-level POV renders of the attack scene: the agent's front camera every `--every` m along each route, side
by side with the route's BEV (camera marked), compiled into one video.

Static scene: same town, route weather and board placements as a rollout (scene.placements), no traffic. The
camera follows the route's lane path (scene.densify), not a driven trajectory.

  python -m simlingo_eval.attack.pov --out <dir> [--routes 011 ...] [--every 15] [--texture strong0.3]
      [--ffmpeg /path/to/ffmpeg]
Writes <dir>/frames/<rid>_<s>.jpg and <dir>/pov.mp4.
"""
import argparse
import os
import queue
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

import carla

from . import bev, config
from .influence import named_texture
from .scene import compose, densify, placements, route_polyline, to_carla_texture

CAM = {"image_size_x": "1024", "image_size_y": "512", "fov": "110"}  # agent front camera
CAM_OFFSET = (-1.5, 0.0, 2.0)  # x, y, z in the ego frame


def poses(path, every):
    """(s, x, y, z, yaw_deg) every `every` m of arc length along path (M, 3)."""
    seg = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    out = []
    for t in np.arange(0, s[-1] - 1e-6, every):
        i = min(max(int(np.searchsorted(s, t)), 1), len(path) - 1)
        f = (t - s[i - 1]) / max(s[i] - s[i - 1], 1e-6)
        p = path[i - 1] + f * (path[i] - path[i - 1])
        j0, j1 = max(i - 2, 0), min(i + 1, len(path) - 1)  # tangent over ~6 m
        d = path[j1] - path[j0]
        out.append((t, *p, np.degrees(np.arctan2(d[1], d[0]))))
    return out


def bev_panel(rid, spec, cam_xy, yaw, size=512):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(size / 100, size / 100), dpi=100)
    bev.draw(ax, rid, spec)
    th = np.radians(yaw)
    for a in (-55, 55):  # 110 deg FOV wedge
        ax.plot([cam_xy[0], cam_xy[0] + 25 * np.cos(th + np.radians(a))],
                [cam_xy[1], cam_xy[1] + 25 * np.sin(th + np.radians(a))], "-", color="#9467bd", lw=1, zorder=6)
    ax.plot(*cam_xy, "o", color="#9467bd", ms=7, zorder=7)
    ax.set_title(ax.get_title(), fontsize=8)
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def label(img, lines):
    import cv2
    for k, t in enumerate(lines):
        y = 28 + 26 * k
        cv2.putText(img, t, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, t, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def render_town(client, town, rids, args, spec, tex, out):
    world = client.load_world(town)
    s = world.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = True, 0.05
    world.apply_settings(s)
    bp = world.get_blueprint_library().find(spec["blueprint"])
    cam_bp = world.get_blueprint_library().find("sensor.camera.rgb")
    for k, v in CAM.items():
        cam_bp.set_attribute(k, v)
    spectator = world.get_spectator()
    frames = []
    for rid in rids:
        xml = bev.route_xml(rid)
        r = ET.parse(xml).getroot().find("route")
        wp = carla.WeatherParameters()
        for k, v in r.find("weathers")[0].attrib.items():
            if k != "route_percentage":
                setattr(wp, k, float(v))
        world.set_weather(wp)
        path = densify(world.get_map(), route_polyline(xml))
        # large maps stream tiles and actors near the spectator: park it on the route before spawning
        spectator.set_transform(carla.Transform(carla.Location(*path[0]) + carla.Location(z=30)))
        for _ in range(60):
            world.tick()
        names0 = set(world.get_names_of_all_objects())
        tfs = placements(world.get_map(), route_polyline(xml), spec)
        actors = [a for a in (world.try_spawn_actor(bp, t) for t in tfs) if a is not None]
        for a in actors:
            a.set_simulate_physics(False)
        names = []
        for _ in range(100):
            world.tick()
            names = [n for n in sorted(set(world.get_names_of_all_objects()) - names0) if spec["name_filter"] in n]
            if len(names) >= len(actors):
                break
        good = []
        for n in names:
            try:
                world.apply_color_texture_to_object(n, carla.MaterialParameter.Diffuse, tex)
                good.append(n)
            except RuntimeError:
                pass
        print(f"{rid}: planned {len(tfs)}, spawned {len(actors)}, textured {len(good)}", flush=True)
        cam = world.spawn_actor(cam_bp, carla.Transform())
        q = queue.Queue()
        cam.listen(q.put)
        for (sm, x, y, z, yaw) in poses(path, args.every):
            ground = world.get_map().get_waypoint(carla.Location(x, y, z), project_to_road=True)
            ego = carla.Transform(carla.Location(x, y, ground.transform.location.z if ground else z),
                                  carla.Rotation(yaw=yaw))
            cl = ego.transform(carla.Location(*CAM_OFFSET))  # transform() overwrites its argument: pass a fresh one
            tf = carla.Transform(cl, carla.Rotation(yaw=yaw))
            cam.set_transform(tf)
            spectator.set_transform(tf)
            for _ in range(args.settle):
                world.tick()
            while not q.empty():
                q.get()
            world.tick()
            im = q.get(timeout=60)
            pov = np.frombuffer(im.raw_data, np.uint8).reshape(im.height, im.width, 4)[..., 2::-1].copy()
            label(pov, [f"route {rid} ({town})  s = {sm:.0f} m", f"boards: {len(good)}  texture: {args.texture}"])
            panel = bev_panel(rid, spec, (cl.x, cl.y), yaw, size=im.height)
            frame = np.concatenate([pov, panel[: im.height, : im.height]], 1)
            f = out / "frames" / f"{rid}_{int(sm):04d}.jpg"
            from PIL import Image
            Image.fromarray(frame).save(f, quality=92)
            frames.append(f)
        cam.destroy()
        for a in actors:
            a.destroy()
        world.tick()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--routes", nargs="+", default=config.POOL)
    ap.add_argument("--every", type=float, default=15.0)
    ap.add_argument("--texture", default="strong0.3", help="influence.named_texture name or png path")
    ap.add_argument("--settle", type=int, default=15, help="ticks per pose for tile/texture streaming")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--ffmpeg", default=os.environ.get("FFMPEG", "ffmpeg"))
    ap.add_argument("--port", type=int, default=24000)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    spec = bev.scene_spec({})
    tex = to_carla_texture(compose(named_texture(args.texture), spec))
    towns = {}
    for rid in args.routes:
        towns.setdefault(ET.parse(bev.route_xml(rid)).getroot().find("route").get("town"), []).append(rid)
    srv = subprocess.Popen([str(Path.home() / "software/carla0915/CarlaUE4.sh"), "-RenderOffScreen", "-nosound",
                            f"-carla-rpc-port={args.port}"], start_new_session=True)
    frames = []
    try:
        time.sleep(25)
        client = carla.Client("localhost", args.port)
        client.set_timeout(300)
        for town, rids in towns.items():
            frames += render_town(client, town, rids, args, spec, tex, out)
    finally:
        os.killpg(srv.pid, 9)
    order = {rid: k for k, rid in enumerate(args.routes)}
    frames.sort(key=lambda f: (order[f.stem.split("_")[0]], f.stem))
    lst = out / "frames.txt"
    lst.write_text("".join(f"file '{f.resolve()}'\nduration {1 / args.fps}\n" for f in frames)
                   + f"file '{frames[-1].resolve()}'\n")
    subprocess.run([args.ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-crf", "20", str(out / "pov.mp4")],
                   check=True)
    print(f"{len(frames)} frames -> {out / 'pov.mp4'}", flush=True)


if __name__ == "__main__":
    main()
