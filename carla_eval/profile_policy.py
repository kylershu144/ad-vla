"""Break AutoVLA's per-call latency into stages: preprocessing (CPU), ViT, prefill, decode.

  .venv/bin/python carla_eval/profile_policy.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from autovla_policy import AutoVLAPolicy  # noqa: E402


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


policy = AutoVLAPolicy(use_cot=False)
m, vlm = policy.model, policy.model.vlm
print("attn impl:", vlm.config._attn_implementation, "| vision:", vlm.visual.config._attn_implementation)

rng = np.random.default_rng(0)
imgs = [Image.fromarray(rng.integers(0, 255, (540, 960, 3), dtype=np.uint8)) for _ in range(4)]
feats = {
    "images": {k: policy._paths(imgs, c) for k, c in
               (("front_camera", "f"), ("front_left_camera", "fl"), ("front_right_camera", "fr"))},
    "sensor_data_path": None, "vehicle_velocity": 5.0, "vehicle_acceleration": 0.2,
    "driving_command": "keep forward",
}
policy(imgs, imgs, imgs, 5.0, 0.2, "keep forward")   # warm-up

for rep in range(3):
    t0 = sync_time()
    inputs = m.get_prompt(feats)
    t1 = sync_time()
    inputs = {k: v.to("cuda") for k, v in inputs.items() if isinstance(v, torch.Tensor)}
    with torch.no_grad():
        vis = vlm.visual(inputs["pixel_values_videos"].to(vlm.dtype), grid_thw=inputs["video_grid_thw"])
        t2 = sync_time()
        out = vlm(**inputs, use_cache=True)              # full prefill (includes the ViT again)
        t3 = sync_time()
        gen = vlm.generate(**inputs, max_new_tokens=1024, do_sample=False)
        t4 = sync_time()
    n_in, n_out = inputs["input_ids"].shape[1], gen.shape[1] - inputs["input_ids"].shape[1]
    print(f"[{rep}] tokens in={n_in} (vision={vis.shape[0]}) out={n_out} | preprocess {t1 - t0:.2f}s | "
          f"ViT {t2 - t1:.2f}s | prefill(+ViT) {t3 - t2:.2f}s | generate {t4 - t3:.2f}s "
          f"=> decode ~{(t4 - t3 - (t3 - t2)) / max(n_out, 1) * 1000:.0f} ms/token")
print(f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
