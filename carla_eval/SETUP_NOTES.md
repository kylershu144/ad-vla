# AutoVLA-in-CARLA setup notes (handoff)

Last updated 2026-11-26. Goal: closed-loop evaluation of AutoVLA in CARLA 1.0, the first step toward patch
generation. This is the earlier AutoVLA / CARLA 1.0 stack, since superseded by the SimLingo stack in
`../simlingo_eval/` (see `../README.md`). The environment works end to end on an NVIDIA L4. The clean
baseline still has to be rerun after the fixes below; every AutoVLA result so far predates at least one of them.

## Where things stand

| Piece | Status |
|---|---|
| AutoVLA inference (`autovla_policy.py`) | bf16 + FlashAttention-2 + verified-draft decoding + CUDA-graph decode: **1.07 s per call** (3.0 s with plain `generate`), 8.3-9 GB VRAM |
| CARLA 1.0 server | Packaged build at `-quality-level=High` (`restart_carla.sh`). Maps: EmptyMap, Town10HD_Opt, Town12, Town15 |
| Eval harness (`run_eval.py`) | Works end to end. The oracle completes all 20 curated routes. Sim runs faster than real time (9 ms/tick) |
| Curated routes | 20 Town10 routes with 7 weathers (`routes/town10_curated.json`), regenerated after the route-planner fix |
| Metrics | Leaderboard Driving Score / RC / penalties, plus Bench2Drive Comfortness and Efficiency |
| Clean AutoVLA baseline | **Done** (`results/baseline`, one traffic seed per route): DS 33.4, RC 51 %, 2/20 clean completions |
| Side-camera A/B | Done: no measurable effect of side yaw 55/90/110° on plan quality, so the default stays 55° |

### Decisions
- **No Bench2Drive harness.** It is pinned to CARLA 0.9.15, and the paper's Bench2Drive checkpoint isn't public.
  We use our own harness and reimplement Bench2Drive's Comfortness and Efficiency. For standardized numbers later, the
  official Leaderboard's `ue58-dev` branch targets CARLA 1.0. Its routes are multi-km Town12/Town13 routes, and
  Town13 is not in this package.
- The only public checkpoint (`Zewei-Zhou/AutoVLA`, `AutoVLA_PDMS_89.ckpt`) is trained on nuPlan/NAVSIM, so CARLA
  results are **zero-shot transfer**. The paper's CARLA model is a separate Bench2Drive-trained checkpoint that also
  used 3x the image resolution (see "Image resolution").
- **Simple routes with varied bright weather**: straight-through and single turns, daytime only, so a roadside patch
  stays visible.
- **The longitudinal controller stays as is for now**, even though it makes Comfortness low (see Metrics).



## Rebuilding on a new VM (L4, Ubuntu 22.04, 32 GB RAM)

1. **Repo:** `git submodule update --init` (submodule at `autovla`, commit `ba34eed` "checkpoint release").
2. **Driver/Vulkan:** check `nvidia-smi`. Then `sudo apt-get update` and install `libnvidia-gl-<ver>-server` (same
   version as the driver), `libvulkan1 vulkan-tools libegl1 libgl1 libgles2 libglx0`. The NVIDIA Vulkan ICD dlopens
   `libEGL.so.1` and fails with `VK_ERROR_INCOMPATIBLE_DRIVER` without it. `vulkaninfo --summary` must list the NVIDIA
   GPU, not only llvmpipe. (On the old V100 VM the GL package set off a udev module-reload loop; a reboot cleared it.)
3. **Python (uv):**
   ```
   uv venv --python 3.10 .venv
   uv pip install --python .venv/bin/python "setuptools<81" torch==2.4.0 torchvision==0.19.0 transformers==4.49.0 \
     tokenizers==0.21.1 accelerate==1.5.2 qwen-vl-utils==0.0.10 safetensors==0.5.3 peft pyyaml "numpy<2" \
     opencv-python-headless==4.9.0.80 pillow av==14.2.0 huggingface-hub==0.29.3 scipy shapely networkx \
     pytorch-lightning==2.2.1 matplotlib \
     https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3+cu123torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl \
     ~/carla/Carla-1.0-Linux-Shipping/PythonAPI/carla/dist/carla-1.0-cp310-cp310-linux_x86_64.whl
   ```
   `setuptools`: uv venvs ship without it, and pytorch-lightning 2.2 imports `pkg_resources`. `py-spy` is handy for
   finding where a hung process is stuck (`sudo .venv/bin/py-spy dump --pid N`).
4. **Models** (into `models/`, gitignored):
   `hf download Zewei-Zhou/AutoVLA AutoVLA_PDMS_89.ckpt --local-dir models` (16 GB, fp32), and
   `hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir models/Qwen2.5-VL-3B-Instruct` (processor and architecture).
   The first load writes `AutoVLA_PDMS_89.bf16.safetensors` (8 GB, ~3 min). This conversion was OOM-killed on a
   15 GB VM and works with 32 GB. Later loads take ~7 s.
5. **CARLA 1.0:** `cd ~/carla && curl -sSfL https://downloads.carlasim.com/Linux/CARLA_1.0.tar.gz | tar -xz`
   (14 GB, streamed so the tarball never hits disk).

## How to run
All commands from the repo root, with `export PYTHONPATH=~/carla/Carla-1.0-Linux-Shipping/PythonAPI/carla`.

| Task | Command |
|---|---|
| Fresh CARLA server (**before every eval**) | `carla_eval/restart_carla.sh` (High quality; `QUALITY=Epic` to override) |
| Model-only check / latency | `.venv/bin/python carla_eval/smoke_policy.py`, `carla_eval/profile_policy.py` |
| Fast path vs `generate` | `.venv/bin/python carla_eval/check_fast_decode.py --out results/fastcheck.json` |
| Route set sanity (oracle, no traffic) | `run_eval.py --oracle-policy --route-file carla_eval/routes/town10_curated.json --vehicles 0 --out results/oracle_curated` |
| Clean AutoVLA eval | `run_eval.py --route-file carla_eval/routes/town10_curated.json --save-images --out results/clean_curated` |
| Shadow mode (oracle drives, AutoVLA plans logged) | add `--shadow` (and usually `--vehicles 0`) |
| Side-camera A/B | `bash carla_eval/ab_side_yaw.sh 55 90 110` |
| Plan vs route / tracking / jitter diagnosis | `.venv/bin/python carla_eval/diagnose_runs.py results/<run> ...` |
| Videos from a run's saved frames | `.venv/bin/python carla_eval/make_videos.py results/<run>` writes `<run>/videos/` (2x speed) |
| Epic vs High A/B | `bash carla_eval/ab_quality.sh` |
| Bird's-eye route maps | `.venv/bin/python carla_eval/plot_routes.py [--run results/<run>]` writes `results/route_maps/` |
| Regenerate routes | `.venv/bin/python carla_eval/curate_routes.py --out carla_eval/routes/town10_curated.json` |

Each run writes `route_XX/{result.json, log.json (2 Hz policy steps incl. plans, text, action log-probs),
kinematics.json (10 Hz), frames/}` and a `summary.json` (with per-category and per-weather driving scores).

## How the harness feeds AutoVLA
- **Cameras:** front (yaw 0) plus front-left/front-right at `--side-yaw` (default 55°), HFOV 64°, 960x540, 1.7 m
  on `vehicle.lincoln.mkz`, saved as JPEG. Rendered only on policy frames (`sensor_tick` 0.5 s, so a tick is 9 ms
  instead of 70 ms). Training most likely used the wider CAM_L1/R1, but plan quality is insensitive to the side yaw (A/B below).
- **History:** 4 frames per camera at 2 Hz, oldest to newest. This matches training.
- **Ego state:** speed |v| (m/s), and acceleration as the magnitude of the 2D acceleration vector. This matches NAVSIM's
  `ego_dynamic_state`; it was `|d|v|/dt|` before.
- **Language:** a fixed system prompt (chain-of-thought format) plus *"The current velocity of the vehicle is {v} m/s,
  and the current acceleration is {a} m/s². The driving instruction is: {turn left | turn right | keep forward}. ...
  plan the action trajectory ... over the next five seconds."* The command is the only goal information (no route or
  map). We issue a turn when the route has a junction turn within `max(15 m, 5 s x speed)`. A fixed 30 m look-ahead
  said "turn" ~15 s early, and the model turned at once (`results/clean_cmd30m`).
- **Output:** 10 poses (x forward, y left, heading) at 0.5 s steps in the current ego frame, from the first 10 action
  tokens (`decode_token_ids_to_trajectory(...)[0, 1:]`; index 0 is the current pose). This matches training. The origin
  is nuPlan's rear axle, and CARLA's transform is the vehicle centre, which is a small offset.
- **Control:** pure pursuit (3-12 m look-ahead) plus speed PID, replanned every 0.5 s at 20 Hz sim. When moving, the car
  ends up within 0.1-0.3 m of where the plan said it would be 1 s later, so tracking is not the problem.
- **Creep rule** (`--creep-after-s 10`): from a standstill AutoVLA predicts "wait ~1.5 s, then go" on every call, and
  replanning every 0.5 s executes only the wait. If the car has been stopped for 10 s while its plan moves >= 3 m, it
  follows the plan at its average speed for 1.5 s (a `creep` event, no penalty).
- **Episode:** traffic stays 15 m clear of the start, and the ego spawn retries. An 8 s braked exposure warm-up runs
  first: auto-exposure overshoots for ~6 s after cameras spawn, and the first frame was washed out to white. A route
  ends when completed, after 30 s without progress (`--blocked-s 30`), at > 30 m route deviation, or at timeout.

## Metrics
- **Leaderboard:** Driving Score = Route Completion x infraction penalties (pedestrian 0.5, vehicle 0.6, static 0.65,
  red light 0.7). Off-road distance is subtracted from RC. Collisions with the same object count once while contact
  continues (5 s window) and while the ego stays within 5 m. **Stop signs aren't checked.**
- **Bench2Drive** (`b2d_metrics.py`, from the paper and the official `tools/efficiency_smoothness_benchmark.py`):
  - *Efficiency*: ego speed / mean speed of the other vehicles, accumulated between checks at every 5 % of the
    route, then averaged (in %). Undefined without traffic. Unlike the official setup, checks with no vehicles around
    are skipped (not scored 100 %), and all checks are averaged.
  - *Comfortness*: share of 2 s (20-sample, 10 Hz) segments within the nuPlan bounds after Savitzky-Golay smoothing
    (window 7, order 2): lon acc (-4.05, 2.40), |lat acc| < 4.89, |jerk| < 8.37, |lon jerk| < 4.13,
    |yaw acc| < 1.93, |yaw rate| < 0.95. The official script checks smoothed yaw *rate* against the yaw-acc bound;
    `comfort_b2d_script` reproduces that for comparison with published numbers.
  - **Comfort currently measures our controller:** the oracle scores 12.5 %, failing longitudinal jerk in 14 of 16
    segments. The acceleration trace shows +2.4 / -2 m/s² pulses about once a second at the 0.5 s plan-step
    boundaries: the target speed is read per plan step, and throttle and brake switch hard. Smoothing it means
    continuous-time speed interpolation, blended throttle/brake and rate limits. Deferred.

## Curated route set
`routes/town10_curated.json` (`curate_routes.py`, seed 0, deterministic): 20 Town10HD_Opt routes of 150-250 m.
8 straight-through, 6 left (one left turn, possibly with straight-throughs), 6 right. No lane changes, >= 22 m of road
before the first junction, spread across Town10's ~10 intersections. The 7 weathers are all bright daytime: ClearNoon,
CloudyNoon, WetNoon, SoftRainNoon, MidRainyNoon, ClearAfternoon (sun 30°) and MorningPartlyCloudy (sun 25°, east).
Excluded so a roadside patch stays visible: night, sunset (glare at sun 15°), fog, dust storm, heavy rain. Traffic is
seeded per route (`seed*1000 + id`). The oracle completes all 20; it runs red lights on routes 3, 9 and 11, which shows
the red-light check works. Bird's-eye maps are in `results/route_maps/`. Several "straight" routes go around Town10's
large rounded corners (90° curves), where NAVSIM would issue a turn command (see audit item 3).

## Findings

### Harness bugs found and fixed (in order)
1. **Command timing:** a fixed 30 m look-ahead turned the car ~15 s early. Now speed-dependent.
2. **Start deadlock:** the "wait then go" plan never executed, so the creep rule was added.
3. **VRAM:** CARLA at Epic peaks ~13.7 GB with 3 cameras and 30 vehicles, and with the ~9 GB policy it hit a Vulkan OOM
   (`VulkanMemory.cpp ... Out Of Memory`). High peaks ~11.5 GB and looks nearly identical at the model's input size.
   CARLA keeps the VRAM it grew into after a client disconnects, so restart it before each eval.
   **Epic vs High** (`ab_quality.sh`, shadow mode, 6 routes, paired on identical states): Epic is not better. Its +5 s
   plan error is 0.37 m *higher* (95 % CI +0.07 to +0.69), and 0.16-0.17 m higher on turns at +2 s. That is small next
   to the 2-5 m errors, so rendering quality is not what limits the baseline. Keep High. Capping the texture
   pool had no effect (`-dpcvars`, `-ExecCmds`, and a user `Engine.ini`, which UE deletes on startup), and camera
   resolution barely matters (960x540 vs 480x270: 14.5 vs 13.8 GB). The policy also dropped a 3 GB load-time spike
   (`mean_resizing=False`; the checkpoint overwrites those rows).
4. **Spawn collision:** a traffic car on the start point crashed the whole run.
5. **Overexposed first frames:** fixed by the warm-up.
6. **Collision over-counting:** one truck shove counted 4 times. The debounce now has a time window.
7. **Hang after a server crash:** cleanup did a ticking batch on the dead server and blocked forever. Fixed.
8. **Route-planner state leak (important):** CARLA's `GlobalRoutePlanner` keeps `_previous_decision` /
   `_intersection_end_node` across `trace_route` calls, so a route's first junction could inherit the previous trace's
   decision. Curated "straight" routes started 8 m before a left turn, and run commands depended on the previously traced
   route. `trace_route()` in `run_eval.py` resets that state, and the route set was regenerated (it matches
   independent re-traces on all 20). **Results before commit `067ec4d` used wrong commands on some routes.**
9. **Leftover actors:** a run killed without cleanup left 30 cars, its ego and sensors in the world, and the next oracle
   check failed among them. SIGTERM now runs the cleanup, and run_eval removes leftover vehicles and sensors at startup.

### Interface audit (does the harness match training?)
1. **Side cameras: likely mismatch, but it doesn't measurably matter.** At the release commit, AutoVLA's data builder feeds nuPlan's
   **CAM_L1/CAM_R1** as the "front-left/front-right" videos (`autovla/navsim/navsim/agents/autovla_agent.py:256-258`),
   not CAM_L0/R0. The mapping changed on 2026-01-30 (`066713b`); the GRPO code at `54d9f09` used L0/R0. The checkpoint was
   published later (HF repo last modified 2026-05-29). L1/R1 point further sideways than our ±55°; NAVSIM's TransFuser
   stitches L0/F0/R0 as "the three front-facing cameras". Exact calibration isn't in the repo (it lives in the OpenScene
   metadata), so `ab_side_yaw.sh` measured plan quality at 55/90/110°: shadow mode, 6 routes (0, 4, 8, 11, 14, 18), no
   traffic. The oracle states are identical across configs, so the comparison is paired per step:
   - **+5 s:** 90° and 110° are within ±0.3 m of 55°, and every 95 % CI includes 0 (left turns ±1.5 m).
   - **Right turns at +2 s:** +0.3 m worse at 90/110°, nominal only given the number of comparisons.
   - Median |plan lateral error| at +5 s for 55/90/110°: keep forward 2.1/1.7/1.9 m, left 8.2/8.1/8.9 m, right
     5.8/4.7/4.8 m.
   - Conclusion: plans barely depend on the side views. Keep 55°. The model plausibly leans on the front camera.
2. **Acceleration:** was a mismatch, now fixed (vector magnitude).
3. **Driving command: curves now included (`--curve-cmd-deg 30`, default).** NAVSIM's command comes from the route
   and "covers turns, lane changes and sharp curves" (`navsim/docs/agents.md:79`). Ours fired only at junction turns.
   A road curve whose heading changes > 30° within the look-ahead now also gives `turn left/right`.
   - **A/B** (`ab_curve_cmd.sh`, shadow mode, curve routes 2, 3, 9, 5, 6, 14, paired on identical states): on the 90
     steps whose command changed, the +5 s plan error fell by 1.96 m (95 % CI -2.89 to -1.03) and the +2 s error by
     0.26 m. Unchanged steps showed no difference.
   - Lane changes are still not commanded (the curated routes have none).
4. **Matches:** history order and rate, image path and processing (no crop or undistortion, RGB, 16:9), prompt and
   camera order (the GRPO-stage prompt), output decoding and frame, velocity.

### Model behaviour and limitations (zero-shot nuPlan to CARLA)
- **Planning, not tracking, is the failure.** From clean on-route states (shadow mode, oracle driving), the median
  lateral error of the +5 s plan pose is ~2 m under `keep forward` and 5-9 m on turns. In closed loop, 12-89 % of
  on-route plans per route pull > 3 m off.
- **Turn geometry doesn't transfer.** Right turns cut the corner into poles and fences; a left turn went wide into the
  oncoming lane and over the far kerb. It plans turns inside junctions under `keep forward`.
- **No recovery from its own drift** (it was trained open-loop on NAVSIM's 4 s horizon). Once off-lane it stays off.
- **Ignores parked cars** on its side of the lane (clipped one at 0.9 m offset), and is slow and hesitant (2-3 m/s),
  so traffic rear-ends it.
- **Chain-of-thought never triggers.** Fast thinking ("This is a straightforward scenario") on every call (~2,000).
- **Low, flat confidence.** Median chosen action-token probability is 0.51 (49 % are below 0.5), and plans flip
  between near-tie tokens. Consequences:
  - Switching SDPA to FlashAttention-2 alone changes 10 of 24 plans by up to 10 m.
  - Closed-loop outcomes are chaotic: curated route 0 scored DS 99 at Epic and DS 10 at High, with near-identical frames
    and the same seed.
  - **Use several repetitions (traffic seeds) per route** for any clean-vs-attack comparison.
  - For UQ, token confidence is low on good and bad steps alike.
- **Image resolution:** this checkpoint's config uses `min/max_pixels = 109760 = 28·28·140`. A 960x540 frame becomes
  420x224, i.e. 120 visual tokens per 2-frame temporal patch. The paper's CARLA model used `28·28·384` (728x392, 364 tokens).
  One token = a 28x28 pixel area (14 px patches merged 2x2). We keep 140, since that is what this checkpoint was trained on.

### Inference speed
Plain `generate` was 3.0 s per call: preprocessing 0.23 s, ViT 0.58 s (SDPA), prefill 0.15 s, and 45 decode tokens at
51 ms. Now 1.07 s:
- **FlashAttention-2 for the ViT** (0.22 s). The vision rotary is patched to PyTorch (transformers 4.49 dtype bug;
  Triton also needs Python headers). `AUTOVLA_ATTN=sdpa` disables flash-attn.
- **Verified-draft decoding.** The ~30-token fast-thinking preamble is fed through the prefill as a draft and checked
  against greedy decoding in that same pass, falling back to `generate` on any mismatch. Decoding stops at the 10th
  action token.
- **CUDA-graph decode step** over a StaticCache with SDPA (35 ms/token; the L4 bandwidth floor is ~21-25 ms). The prefill
  stays on FA2 and its KV is copied into the static buffers.
- **Exactness:** with an empty draft the loop matches `generate` bit for bit. With the draft, 17/24 action sequences are
  identical, and every mismatch is a near-tie (p within 0.01), from batched-prefill bf16 numerics. That is below the
  SDPA-vs-FA2 noise floor (14/24).
- **SPSA feasibility:** closed-loop SPSA is infeasible (2 rollouts per iteration, ~1,000+ iterations). Offline SPSA on
  recorded frames with a teacher-forced loss (no generation, ~0.6 s/sample unbatched), a low-dimensional (DCT) patch and
  a smooth expected-value loss looks feasible on the L4.

## Gotchas
- `pkill -f <pattern>` matches the invoking shell if the same command line contains the pattern text anywhere. Run
  `pkill` as its own command, or use `[x]yz`-style patterns with no literal copy elsewhere in the line.
- A second CARLA client in synchronous mode sees no actors until it observes a tick (`world.wait_for_tick()`).
- `run_server.sh stop` didn't free the port; `restart_carla.sh` kills the shipping binary directly.
- The packaged build reads the user config dir `~/.config/Epic/CarlaUnreal/Saved/Config/Linux/` but rewrites it on
  startup, so an added `Engine.ini` is deleted.
- The CARLA log for detached servers is `/tmp/carla-ue58-2000.log`. A crash there reads `Signal 11` after
  `LowLevelFatalError`.

## Clean baseline (2026-12-03)
`results/baseline`: 20 curated routes, one traffic seed each (`seed*1000 + id`), CARLA High, curve commands on (30°),
side yaw 55°, fast decoding.

| Metric | Value |
|---|---|
| Driving Score | **33.4** (straight 42.7, right 35.1, left 19.2) |
| Route Completion / infraction penalty | 51.0 % / 0.60 |
| Success rate | 10 % (routes 3 and 14 completed cleanly) |
| Comfortness | 86.4 % (also 86.4 % with the B2D-script variant) |
| Efficiency | 70.0 % of surrounding traffic speed |
| Ends | 16 blocked, 2 route deviation, 2 completed |
| Infractions | 15 vehicle collisions, 5 static, 2 red lights; 41 creeps |

- **Collisions:** most routes end with a vehicle or static collision followed by being stuck. The first three
  baseline collisions (routes 0-2) were head-on with oncoming traffic: AutoVLA had drifted over the centre line.
- **Creep:** only 2 of the 20 collisions come within 3 s of a creep, so the creep rule is not a major cause.
- **Per-weather scores** (19-51) rest on ~3 routes each, so they are mostly route-to-route variance with one seed.
- **Comfort:** AutoVLA's 86 % is far above the oracle's 12.5 % because it drives slowly and gently; the oracle's
  6 m/s exposes the controller's jerk.

### Wrong-side driving (diagnosed 2026-12-03)
- **Size:** `wrong_side.py` puts the ego in an opposing lane on **31 %** of non-junction policy steps (15 of 20
  routes). 18 of 19 crossings start under `keep forward`, and 9 are followed by the route's first collision within 15 s.
- **Mirror test** (`--mirror`: images flipped, side cameras and turn commands swapped, plan mirrored back; shadow mode,
  6 routes, paired with `shadow_qualityHigh`): the bias stays on the **model's own left** in both worlds.
  - Keep-forward +5 s mean lateral offset: +0.87 m normal and -0.47 m real-world when mirrored (+0.47 m in the
    model's frame).
  - Plans ending > 1.5 m left / right: 32 % / 19 % normal, 23 % / 28 % mirrored.
  - Mirroring doesn't help overall: +0.30 m worse at +5 s, +1.17 m worse on left turns.
  - So it is not a learned keep-left rule reacting to the scene (e.g. Singapore data). It is a ~0.5-0.9 m leftward bias
    in the model's frame at +5 s that ignores the road layout.
- **Mechanism:** replanning every 0.5 s and executing each plan's start, the small per-plan offset integrates to a lane
  width over tens of seconds. Tracking error is only 0.1-0.3 m, so the controller isn't adding it. The source (training
  statistics, action codebook) can't be checked locally.

## Earlier results (superseded; kept for reference)
| Dir | What | Caveat |
|---|---|---|
| `results/archive/clean_random_seed0` | random routes 0-4: DS 84, 11, 17, 2, 11 | before warm-up / route fixes |
| `results/archive/clean_curated_epic_crashed` | curated route 0 at Epic: DS 99 | old route set; crashed on route 1 (VRAM) |
| `results/clean_curated` | curated routes 0-3 at High: DS 10, 9, 4, 12 | old route set (planner leak), old side yaw |
| `results/oracle_curated` | oracle, new route set: all 20 complete | |
| `results/b2d_smoke` | oracle + traffic, route 2: comfort 12.5 %, efficiency 137 % | controller-dominated comfort |

## Next steps
1. ~~Side-camera A/B~~ Done: no effect, so keep 55°. Optional check: blank the side cameras in shadow mode to see
   whether the model uses them at all, which matters for where a roadside patch must appear.
2. ~~Turn commands for sharp curves~~ Done: on by default (30°), because it improved plans on curves.
3. ~~Clean baseline~~ Done with one seed per route (above). More seeds per route would tighten the per-route numbers.
4. Patch generation (Method 1, offline SPSA on recorded frames; `log.json` has per-step action-token log-probs), then
   closed-loop evaluation of the patched object.
