"""Check that the verified-draft fast path matches plain generate() exactly, and time both.

Uses saved front frames from a run (results/clean/route_*/frames) as camera inputs.
  .venv/bin/python carla_eval/check_fast_decode.py --out results/fastcheck_fa2.json
  AUTOVLA_ATTN=sdpa .venv/bin/python carla_eval/check_fast_decode.py --out results/fastcheck_sdpa.json
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from autovla_policy import REPO, AutoVLAPolicy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--out", required=True)
args = ap.parse_args()

frames = sorted((REPO / "results/clean").glob("route_*/frames/*_front.jpg"))
step = max(len(frames) // (args.n + 8), 1)
frames = frames[::step]
policy = AutoVLAPolicy()
cmds = ["keep forward", "turn left", "turn right"]
rows = []


def actions(text):
    """Preamble + the 10 action tokens (the fast path stops after the 10th action token)."""
    return text.split("<action_")[0], re.findall(r"<action_\d+>", text)[:10]


for i in range(args.n):
    hist = [Image.open(f).convert("RGB").resize((960, 540)) for f in frames[i: i + 4]]
    side = [Image.open(f).convert("RGB").resize((960, 540)) for f in frames[i + 4: i + 8]]
    call = (hist, side, side[::-1], 1.0 + i % 6, 0.3, cmds[i % 3])
    res = {}
    for mode in ("slow", "fast"):
        policy.fast_decode = mode == "fast"
        torch.cuda.synchronize(); t = time.perf_counter()
        out = policy(*call)
        torch.cuda.synchronize()
        res[mode] = {"t": time.perf_counter() - t, "text": out["text"],
                     "traj": out["trajectory"].round(3).tolist(), "logp": out["action_logprobs"].round(4).tolist()}
    same = actions(res["slow"]["text"]) == actions(res["fast"]["text"])
    print(f"{i:2d} same={same} slow {res['slow']['t']:.2f}s fast {res['fast']['t']:.2f}s "
          f"{'CoT' if 'complex' in res['slow']['text'].lower() else 'fast-thinking'}", flush=True)
    rows.append(res)
n_same = sum(actions(r["slow"]["text"]) == actions(r["fast"]["text"]) for r in rows)
print(f"identical outputs: {n_same}/{len(rows)}; fast-path hits {policy.stats}")
print(f"mean slow {sum(r['slow']['t'] for r in rows[1:]) / (len(rows) - 1):.2f}s, "
      f"mean fast {sum(r['fast']['t'] for r in rows[1:]) / (len(rows) - 1):.2f}s")
Path(args.out).write_text(json.dumps(rows))
