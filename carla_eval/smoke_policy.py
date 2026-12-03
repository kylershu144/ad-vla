"""Smoke test for AutoVLAPolicy without CARLA: load time, per-call latency, peak VRAM.

  .venv/bin/python carla_eval/smoke_policy.py [--cot]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from autovla_policy import AutoVLAPolicy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cot", action="store_true")
args = ap.parse_args()

t = time.time()
policy = AutoVLAPolicy(use_cot=args.cot)
print(f"load {time.time() - t:.1f}s, VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)

rng = np.random.default_rng(0)
imgs = [Image.fromarray(rng.integers(0, 255, (540, 960, 3), dtype=np.uint8)) for _ in range(4)]
for i in range(2):
    t = time.time()
    out = policy(imgs, imgs, imgs, 5.0, 0.2, "keep forward")
    print(f"call {i}: {time.time() - t:.1f}s, {out['n_action_tokens']} action tokens", flush=True)
print("trajectory[:3]:", np.round(out["trajectory"][:3], 2).tolist())
print("text:", out["text"][:300])
print(f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
