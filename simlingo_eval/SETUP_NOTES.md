# SimLingo on Bench2Drive (CARLA 0.9.15): setup notes

Started 2026-12-03. This replaces the AutoVLA / CARLA 1.0 stack (see `../carla_eval/SETUP_NOTES.md`) as the target model.
Goal of the first step: reproduce SimLingo's Bench2Drive closed-loop results with the released HF checkpoint.

## Reference numbers (Bench2Drive, 220 routes)

| Source | DS | SR |
|---|---|---|
| Paper, Table 2 (SimLingo) | 85.07 | 67.27 |
| Authors, released checkpoint, eval seed 0 ([issue #43](https://github.com/RenzKa/simlingo/issues/43)) | 87.40 | 67.74 |
| Authors, released checkpoint, eval seed 1 (same issue) | 87.67 | 70.64 |
| Third parties, released checkpoint (same issue) | 86.53 (219 routes), 88.7 | 67.12, 71.8 |

Our run uses traffic-manager seed 1, so the closest reference is **DS 87.67 / SR 70.64**. Eval variance in CARLA is a
couple of DS points.

## Layout

| What | Where |
|---|---|
| SimLingo repo (submodule, commit `743b243`) | `simlingo/` in this repo (`~/simlingo` is a symlink to it) |
| Python env (uv, Python 3.8.20) | `simlingo/.venv` |
| CARLA 0.9.15 + AdditionalMaps (Town11/12/13/15) | `~/software/carla0915` (30 GB) |
| Checkpoint | `simlingo/pretrained/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt` + `pretrained/simlingo/.hydra/config.yaml` |
| InternVL2-1B base (processor and architecture) | HF cache, plus `simlingo/pretrained/InternVL2-1B` (the agent downloads it there on first run) |
| Local runner, progress script, these notes | `simlingo_eval/` in this repo |
| Results | `simlingo/eval_results/` (untracked; Bench2Drive runs under `Bench2Drive/<name>`, attack under `attack/`) |

## Rebuild

1. CARLA (streamed, so the tarballs never hit disk):
   ```
   mkdir -p ~/software/carla0915 && cd ~/software/carla0915
   curl -sSfL https://carla-releases.s3.us-east-005.backblazeb2.com/Linux/CARLA_0.9.15.tar.gz | tar -xz
   curl -sSfL https://carla-releases.s3.us-east-005.backblazeb2.com/Linux/AdditionalMaps_0.9.15.tar.gz | tar -xz
   ```
   Extracting AdditionalMaps into the root does the same thing as `ImportAssets.sh`.
2. `git submodule update --init simlingo`, then `cd simlingo && git apply ../simlingo_eval/patches/simlingo_local.patch`
3. Env: there is no conda on this VM, so uv is used with the pip section of `environment.yaml` verbatim, plus:
   - `uv venv --python 3.8 .venv`, then `uv pip install -r <pip list from environment.yaml> "setuptools<70"`
   - flash-attn 2.7.0.post2 prebuilt wheel: `flash_attn-2.7.0.post2+cu12torch2.2cxx11abiFALSE-cp38-cp38-linux_x86_64.whl`
   - `opencv-python==4.2.0.32` needs `libSM.so.6` (not installed, and there's no sudo). It was replaced with
     `opencv-python-headless==4.2.0.34`, the same OpenCV 4.2.0 (4.2.0.32 never shipped headless). The agent
     JPEG-encodes every frame, so keeping the same codec version matters.
4. Checkpoint: only `pytorch_model.pt` (2.6 GB) and `.hydra/config.yaml` are needed. Skip the 3.9 GB of DeepSpeed
   optimizer shards.
   ```
   cd simlingo/pretrained && for f in simlingo/.hydra/config.yaml "simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt"; do
     mkdir -p "$(dirname "$f")"; curl -sSfL -o "$f" "https://huggingface.co/RenzKa/simlingo/resolve/main/$f"; done
   ```
   It loads with `All keys matched successfully` and uses ~2 GB VRAM.

### Second machine: 2x RTX 4090 workstation (rebuilt 2026-12-17)
Same steps 1-4 (uv from `astral.sh/uv/install.sh`; opencv-headless kept for parity even though libSM exists here).
Differences:
- Don't boot CARLA while AdditionalMaps is still extracting: it overwrites shared assets and the server dies with
  `Serial size mismatch`. Run the two tarballs one after the other.
- Mesa Vulkan ICDs (lavapipe, intel, radeon) are installed, so Vulkan adapter indices don't map to the GPUs and
  `-graphicsadapter=1` hung the render thread (`GameThread timed out waiting for RenderThread`). Fix:
  `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json`, which `run_b2d_local.py` now sets.
- `run_b2d_local.py --gpus` (default: all GPUs): worker i puts its CARLA server (`--gpu-rank`) and agent
  (`CUDA_VISIBLE_DEVICES`) on `gpus[i % n]`. Per card: CARLA ~6.7 GB + agent ~2.9 GB, so 2 workers per 4090 should fit.
- `--out` is now resolved to an absolute path (the evaluator runs with cwd=`simlingo/`, so relative paths failed).
- Smoke test (`--mode fast --workers 2 --only 029 102`, one worker per GPU): both DS 100, **0.22x real time per
  worker** (L4: 0.118x), 4.2 / 6.6 min wall.

## Running

```
# baseline used for experiments: fast inference, plan every tick, the 32 clean easy routes
python simlingo_eval/run_b2d_local.py --mode fast --seed 1 \
    --only $(python3 -c "import json;print(' '.join(json.load(open('simlingo_eval/routes/b2d_easy_clean.json'))['rids']))") \
    --out simlingo/eval_results/Bench2Drive/<name>
python simlingo_eval/run_b2d_local.py --workers 2 --seed 1     # upstream inference, all 220 routes (~1 week on L4)
python3 simlingo_eval/tools/b2d_progress.py <out>/1/res          # DS / SR so far
python3 simlingo_eval/tools/compare_runs.py <resA> <resB> --per-route   # paired comparison of two runs
python3 simlingo_eval/tools/route_catalog.py                     # rebuild routes/b2d_catalog.csv + easy candidates
simlingo_eval/stop_all.sh                                      # stop runner, evaluators and CARLA servers
```
`run_b2d_local.py` always uses `agent_simlingo_fast.py` (a subclass of the upstream agent); `--mode orig` (default)
leaves inference exactly as upstream, `--mode fast` and `--plan-every N` are described below.
Run `stop_all.sh` as its own command. It uses `pkill -f`, which also kills any shell whose command line mentions the
runner's file name.

`run_b2d_local.py` replaces the SLURM launcher `start_eval_simlingo.py`. It uses the same per-route evaluator call
(`Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py`, one route XML from
`leaderboard/data/bench2drive_split` per process, `--timeout=600`, traffic-manager seed), the same resume rule (redo a
route if its result is missing, incomplete or has a Failed status) and 2 tries per route. Routes run in a fixed
shuffled order (Random(0)) so partial results are a representative sample. Each worker gets its own CARLA server
(RPC 20000+100·i, TM 30000+100·i), which the evaluator starts itself.

### Local changes to the SimLingo repo (`patches/simlingo_local.patch`, apply with `git apply` in `simlingo/`)
- `Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py`: after a crash, the upstream code kills every
  process matching `-graphicsadapter=0`, which with parallel workers on one GPU means all the other workers' servers.
  It now kills only its own `-carla-rpc-port=<port>`.
- `Bench2Drive/scenario_runner/srunner/scenariomanager/timer.py`: `RouteTimeoutBehavior.MIN_TIMEOUT` (the 300 game-s
  floor on the route timeout) now reads env `B2D_ROUTE_TIMEOUT_S`. An adversarial texture can make the ego *wander*
  (not stop), which never trips `ActorBlockedTest` (needs speed < 0.1 m/s), so the route would otherwise run the full
  300 s (~44 min wall at 0.11x). The attack rollout sets it to `config.B2D_ROUTE_TIMEOUT_S` (75 s) so the route ends
  with a valid record and its path still scores. Default (unset) is unchanged at 300.
- `PYTHONPATH` puts the repo root first. `Bench2Drive/leaderboard/team_code` is a stale copy without
  `config_simlingo.py` and would otherwise shadow `team_code`.
- `team_code/agent_simlingo.py`: open-loop corpus capture (A1), env-gated, no effect on driving. In `tick()` the raw
  front-camera BGR is stashed (`_attack_front_bgr`); alongside the `metric_info` write, if `SIMLINGO_FRAMES` is set it
  saves that frame to `<dir>/<step>.png`, and if `SIMLINGO_ACTORS` is set it dumps all non-hero vehicle/walker
  transforms (+extent) for that step to a JSON. Both keyed by the same `self.step` as `metric_info`, so frames/actors
  align with the recorded poses. Used by `attack/corpus.py` to build a traffic-present frame corpus. The model and the
  driving loop are otherwise unchanged.

## Findings

- **The agent runs the model in training mode.** `model.eval()` is never called, so LoRA dropout (p=0.1, all linear
  layers of the LLM) is active while driving, and outputs are stochastic. Two runs on identical inputs give different
  commentary and waypoints (also reported in issue #93). The published numbers were produced this way, so it is kept
  for the reproduction. For the UQ work this matters twice: the baseline policy is already a
  single-sample MC-dropout policy, and any detector must be compared against that run-to-run noise.
- **Speed: about 0.02x real time on the L4** (~2-2.5 s wall per 50 ms tick). py-spy: 86 % of the time goes to
  `greedy_sample`. Every tick generates ~23 commentary tokens (chain of thought) with no KV cache, re-running the full
  ~600-token sequence for each token. CARLA rendering is ~3 %. Speedups tried and rejected:
  - KV cache: barely faster (1.68 vs 1.83 s per tick, so per-step overhead dominates), and not equivalent under
    live dropout.
  - Last-position-only logits: bitwise identical to upstream (seed-matched, dropout on), but no reliable speedup.
- **VRAM:** each CARLA 0.9.15 server holds ~6.6 GB and each agent ~2.5 GB. Three workers OOM on the 22 GB L4. Two
  workers fit (~19-21 GB), saturate the GPU, and scale about linearly.
- Known upstream issue: route 111 (RouteScenario_11715) often crashes the server or times out (issue #42).
- `TickRuntimeError` (4000-tick cap) is commented out upstream, as the authors ran it (issue #44).

## Fast inference (`--mode fast`, `agent_simlingo_fast.py` + `fast_decode.py`)
Subclass agent; upstream code untouched. Changes: `model.eval()` (dropout off, so deterministic), LoRA merged, prompt
prefilled once with HF/FA2, then each commentary token is one CUDA-graph replay over a static KV cache. The final
waypoint forward pass is unchanged. `metric_info.json` is written once at route end instead of every tick.
- Offline on 60 real inputs (`bench_fast_decode.py`): **2.07 s → 0.28-0.30 s per model call (7x)**. Fast vs
  eval-mode upstream: 51/60 identical commentary, speed-waypoint deviation 0.075 m mean, 4x smaller than upstream's own
  dropout noise (train vs train: 0.30 m, 33/60 identical commentary).
- Remaining 268 ms per call: ~160 ms decode (~7 ms/token; the weight-bandwidth floor is ~3.3), 2×35 ms HF forwards,
  32 ms vision.
- In sim (route 163, whole route incl. setup): upstream 0.020x → fast **0.118x** → fast + `--plan-every 4` **0.25x**.
  With plan-every-4, ~46 % of tick time is upstream `tick()` image preprocessing, which runs even on ticks that reuse
  the plan (skipping it would need a copy of `tick()`: next ~1.4x).
- `--plan-every N`: model runs every N-th tick. In between, the last plan's waypoints are moved from the planning
  pose into the current pose (the agent's own UKF position + compass) and the upstream PID controllers run as usual.

## Results (2026-12-04, traffic seed 1)

### Upstream inference
Full 220-route run stopped after 3 routes (DS 100 / 70 / 70): at 0.02x real time it would take about a week.

### Fast mode, 43 easy candidates (`routes/b2d_easy_candidates.json`)
Candidates: daylight (sun >= 15 deg), fog < 20, precipitation < 50, not an overtaking / highway / flow-merge /
yield-to-emergency scenario. Length is not a filter: all 220 Bench2Drive routes are < 400 m (median 104 m, max 222 m).

**Plan every tick (all 43 routes): DS 89.4 ±5.8, SR 74.4 %, RC 98.7.** This is in line with the published
85-88 over all 220 routes, as expected for an easier subset. Failures: 8 vehicle collisions (mostly turns at
junctions), 2 red lights, 1 blocked. The 32 routes driven with no infraction are the baseline route set,
`routes/b2d_easy_clean.json` (52-155 m; turns, pedestrian crossings, cut-ins, hard braking, control loss; 9 towns,
21 in Town12).

**Plan every 4th tick vs every tick (40 paired routes; 3 were still running):**

| | DS | SR | RC | wall time, 40 routes |
|---|---|---|---|---|
| every tick | 89.6 | 75.0 % | 98.6 | 5.33 h |
| every 4th tick | 83.1 | 60.0 % | 96.4 | 1.54 h |

- DS difference −6.5 (95 % paired bootstrap CI −15.3 .. +1.6). Success in both 22, only every-tick 8, only
  every-4th 2, neither 8.
- 7 of the 8 routes lost with every-4th fail by hitting the roadside, leaving the lane or deviating from the route
  (011, 018, 026, 060, 087, 205, 206), which every-tick never does on these routes. Lateral tracking of a reused
  plan through turns degrades. Collisions with other vehicles happen in both modes.
- Every-4th is 3.5x faster in wall time per route, but changes the failure profile. **Decision: the experiment
  baseline plans every tick** (`--mode fast`, about 0.12x real time).
- Every 2nd tick, 12 routes (the 8 lost only with every-4th, plus 4 that both modes pass): DS 80.4, success 6/12.
  On the 8 routes lost with every-4th it scores DS 70.5 (every tick: 100, every 4th: 47.1). The middle ground
  keeps most of the lateral failures, so it isn't used either.
