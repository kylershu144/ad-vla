#!/usr/bin/env python3
"""Offline check of fast_decode on dumped real agent inputs (from run_b2d_local.py --dump).

Compares upstream inference (train mode, dropout live), upstream in eval mode (reference), and fast_decode
(eval + merged LoRA + static KV cache + CUDA graph): commentary equality, waypoint deviation and latency.
  cd ~/simlingo && PYTHONPATH=. .venv/bin/python ~/ad-vla/simlingo_eval/bench_fast_decode.py <dump_dir>
"""
import glob, sys, time, json
import numpy as np, torch, hydra
from omegaconf import OmegaConf
from transformers import AutoProcessor
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import fast_decode

files = sorted(glob.glob(f"{sys.argv[1]}/call_*.pt"))
cfg = OmegaConf.load('pretrained/simlingo/.hydra/config.yaml'); cfg.model.vision_model.use_global_img = False
proc = AutoProcessor.from_pretrained(cfg.model.vision_model.variant, trust_remote_code=True)
proc.add_special_tokens({'additional_special_tokens': ['<WAYPOINTS>', '<WAYPOINTS_DIFF>', '<ORG_WAYPOINTS_DIFF>', '<ORG_WAYPOINTS>', '<WAYPOINT_LAST>', '<ROUTE>', '<ROUTE_DIFF>', '<TARGET_POINT>']})
proc.padding_side = "left"
torch.set_default_dtype(torch.bfloat16)
m = hydra.utils.instantiate(cfg.model, cfg_data_module=cfg.data_module, processor=proc, cache_dir='pretrained/InternVL2-1B', _recursive_=False).cuda()
torch.set_default_dtype(torch.float32)
m.load_state_dict(torch.load('pretrained/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt'))
inputs = [torch.load(f)["input"] for f in files]

def run_all(tag):
    outs, ts = [], []
    for x in inputs:
        torch.cuda.synchronize(); t = time.time()
        with torch.no_grad():
            sw, rt, lang = m(x)
        torch.cuda.synchronize(); ts.append(time.time() - t)
        outs.append((sw.float().cpu().numpy()[0], rt.float().cpu().numpy()[0], lang[0]))
    ts = ts[3:]
    print(f"{tag:28s} {1000*np.mean(ts):7.1f} ms/call (median {1000*np.median(ts):.1f})", flush=True)
    return outs, float(np.mean(ts))

def compare(a, b, tag):
    same = sum(x[2] == y[2] for x, y in zip(a, b))
    dsw = [np.abs(x[0] - y[0]).max() for x, y in zip(a, b)]; drt = [np.abs(x[1] - y[1]).max() for x, y in zip(a, b)]
    print(f"  {tag:40s} commentary identical {same}/{len(a)} | max |Δ| speed-wps mean {np.mean(dsw):.3f} m "
          f"(max {np.max(dsw):.3f}) | route mean {np.mean(drt):.3f} m (max {np.max(drt):.3f})")

m.train()
tr1, t_train = run_all("upstream (train mode)")
tr2, _ = run_all("upstream (train mode) again")
m.eval()
ev, t_eval = run_all("upstream, eval mode")
ev2, _ = run_all("upstream, eval mode again")
dec = fast_decode.install(m)
fa, t_fast = run_all("fast (KV + CUDA graph)")
print("\nagreement:")
compare(tr1, tr2, "train vs train (dropout noise)")
compare(tr1, ev, "train vs eval")
compare(ev, ev2, "eval vs eval")
compare(ev, fa, "eval vs fast")
print(f"\nspeedup per model call: fast vs upstream {t_train / t_fast:.1f}x, fast vs eval-mode upstream {t_eval / t_fast:.1f}x")
print("example commentary:", repr(ev[10][2]), "|", repr(fa[10][2]))
print("tokens per commentary (approx words):", np.mean([len(x[2].split()) for x in ev]))
