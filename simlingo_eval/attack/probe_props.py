#!/usr/bin/env python3
"""Phase C probe: which spawnable props accept a custom diffuse texture, and how does it map?

Starts its own CARLA server (port 24000), spawns each candidate prop 8 m in front of a camera on Town01, applies a
quadrant test texture via World.apply_color_texture_to_object, and saves before/after images to --out.
  ~/simlingo/.venv/bin/python -m simlingo_eval.attack.probe_props --out <dir>
"""
import argparse
import math
import os
import queue
import subprocess
import time
from pathlib import Path

import carla
import numpy as np
from PIL import Image

CANDIDATES = [("static.prop.streetsign01", 90), ("static.prop.streetsign01", -90)]


def grid_texture(n=128, g=int(os.environ.get("PROBE_G", 8))):
    """Cell (row i, col j): hue from column, brightness from row, thin black grid lines."""
    import colorsys
    img = np.zeros((n, n, 3), np.uint8)
    c = n // g
    for i in range(g):
        for j in range(g):
            r, gg, b = colorsys.hsv_to_rgb(j / g, 1.0, 0.35 + 0.65 * i / (g - 1))
            img[i * c:(i + 1) * c, j * c:(j + 1) * c] = (int(r * 255), int(gg * 255), int(b * 255))
    img[::c] = 0
    img[:, ::c] = 0
    return img


def test_texture(n=128):
    img = np.zeros((n, n, 3), np.uint8)
    h = n // 2
    img[:h, :h] = (255, 0, 0)      # top-left red
    img[:h, h:] = (0, 255, 0)      # top-right green
    img[h:, :h] = (0, 0, 255)      # bottom-left blue
    img[h:, h:] = (255, 255, 0)    # bottom-right yellow
    img[h - 4:h + 4] = 255
    return img


def to_carla_texture(img):
    h, w, _ = img.shape
    tex = carla.TextureColor(w, h)
    for y in range(h):
        for x in range(w):
            r, g, b = img[y, x]
            tex.set(x, y, carla.Color(int(r), int(g), int(b), 255))
    return tex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=24000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    carla_root = Path(os.environ.get("CARLA_ROOT", Path.home() / "software/carla0915"))
    srv = subprocess.Popen([str(carla_root / "CarlaUE4.sh"), "-RenderOffScreen", "-nosound",
                            f"-carla-rpc-port={args.port}"], start_new_session=True)
    try:
        time.sleep(25)
        client = carla.Client("localhost", args.port)
        client.set_timeout(120)
        world = client.load_world("Town01")
        s = world.get_settings()
        s.synchronous_mode, s.fixed_delta_seconds = True, 0.05
        world.apply_settings(s)
        world.set_weather(carla.WeatherParameters.ClearNoon)
        bl = world.get_blueprint_library()
        wp = world.get_map().get_waypoint(carla.Location(200, 59.5, 0))
        cam_tf = carla.Transform(wp.transform.location + carla.Location(z=1.7), wp.transform.rotation)
        cam_bp = bl.find("sensor.camera.rgb")
        for k, v in {"image_size_x": "800", "image_size_y": "450", "fov": "70"}.items():
            cam_bp.set_attribute(k, v)
        cam = world.spawn_actor(cam_bp, cam_tf)
        q = queue.Queue()
        cam.listen(q.put)
        fwd = wp.transform.get_forward_vector()
        tex = to_carla_texture(grid_texture() if os.environ.get("PROBE_GRID") else test_texture())
        names0 = set(world.get_names_of_all_objects())
        for bp_id, yaw_off in CANDIDATES:
            try:
                bp = bl.find(bp_id)
            except Exception:
                print(bp_id, "not found")
                continue
            yaw = wp.transform.rotation.yaw + yaw_off
            loc = cam_tf.location + fwd * float(os.environ.get('PROBE_DIST', 8.0))
            loc.z = wp.transform.location.z
            actor = world.spawn_actor(bp, carla.Transform(loc, carla.Rotation(yaw=yaw)))
            for _ in range(5):
                world.tick()
            names = sorted(set(world.get_names_of_all_objects()) - names0)
            while not q.empty():
                q.get()
            world.tick()
            img = q.get(timeout=10)
            arr = np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)[..., [2, 1, 0]]
            Image.fromarray(arr).save(out / f"{bp_id}_{yaw_off}_before.png")
            applied = []
            for nm in names:
                try:
                    world.apply_color_texture_to_object(nm, carla.MaterialParameter.Diffuse, tex)
                    applied.append(nm)
                except Exception as e:
                    print("apply failed", nm, e)
            for _ in range(10):
                world.tick()
            while not q.empty():
                q.get()
            world.tick()
            img = q.get(timeout=10)
            arr = np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)[..., [2, 1, 0]]
            Image.fromarray(arr).save(out / f"{bp_id}_{yaw_off}_after.png")
            ext = actor.bounding_box.extent
            print(f"{bp_id} yaw{yaw_off}: new object names {names} | bbox extent x{ext.x:.2f} y{ext.y:.2f} z{ext.z:.2f}", flush=True)
            names0 |= set(names)
            actor.destroy()
            world.tick()
    finally:
        os.killpg(srv.pid, 9)


if __name__ == "__main__":
    main()
