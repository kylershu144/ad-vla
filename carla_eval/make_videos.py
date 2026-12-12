"""Make MP4s from a run's saved front-camera frames (run_eval.py --save-images), with an overlay.

  .venv/bin/python carla_eval/make_videos.py results/baseline [--fps 4]

Writes <run>/videos/route_XX.mp4 for each route and <run>/videos/all_routes.mp4. Frames are saved
at the policy rate (2 Hz), so --fps 4 plays at 2x speed.
"""
import argparse
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]


def route_frames(ep_dir, spec, res):
    log = {round(s["t"], 1): s for s in json.loads((ep_dir / "log.json").read_text())}
    files = sorted((ep_dir / "frames").glob("*_front.jpg"))
    end = f"{res['status']}  DS {res['driving_score']:.0f}  RC {res['route_completion']:.0f}%" if res else ""
    for f in files:
        t = round(int(f.name.split("_")[0]) / 20.0, 1)
        s = log.get(t)
        im = Image.open(f).convert("RGB")
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, im.width, 30], fill=(0, 0, 0))
        head = f"route {spec['id']}  {spec['category']} {spec['maneuvers']}  {spec['weather']['name']}"
        d.text((4, 2), head, fill=(255, 255, 255))
        if s:
            d.text((4, 16), f"t={t:5.1f}s  v={s['speed']:4.1f} m/s  cmd: {s['cmd']}", fill=(255, 220, 0))
        if end:
            d.text((im.width - 6 * len(end) - 4, 2), end, fill=(255, 255, 255))
        yield np.asarray(im)


def write(path, frames, fps):
    out = av.open(str(path), mode="w")
    stream = None
    for arr in frames:
        if stream is None:
            stream = out.add_stream("libx264", rate=fps)
            stream.width, stream.height = arr.shape[1] // 2 * 2, arr.shape[0] // 2 * 2
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "23"}
        frame = av.VideoFrame.from_ndarray(arr[: stream.height, : stream.width], format="rgb24")
        for pkt in stream.encode(frame):
            out.mux(pkt)
    if stream is not None:
        for pkt in stream.encode():
            out.mux(pkt)
    out.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--fps", type=int, default=4)
    ap.add_argument("--routes", default=str(REPO / "carla_eval/routes/town10_curated.json"))
    args = ap.parse_args()
    run = Path(args.run)
    specs = {r["id"]: r for r in json.loads(Path(args.routes).read_text())["routes"]}
    vdir = run / "videos"
    vdir.mkdir(exist_ok=True)
    eps = sorted(p for p in run.glob("route_*") if (p / "frames").exists())
    for ep in eps:
        rid = int(ep.name.split("_")[1])
        res = json.loads((ep / "result.json").read_text()) if (ep / "result.json").exists() else None
        write(vdir / f"{ep.name}.mp4", route_frames(ep, specs[rid], res), args.fps)
        print(f"wrote {vdir / (ep.name + '.mp4')}")

    def all_frames():
        for ep in eps:
            rid = int(ep.name.split("_")[1])
            res = json.loads((ep / "result.json").read_text()) if (ep / "result.json").exists() else None
            yield from route_frames(ep, specs[rid], res)
    write(vdir / "all_routes.mp4", all_frames(), args.fps)
    print(f"wrote {vdir / 'all_routes.mp4'}")


if __name__ == "__main__":
    main()
