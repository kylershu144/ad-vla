# AutoVLA-in-CARLA setup notes (handoff)

Last updated 2026-11-26. Goal: closed-loop evaluation of AutoVLA in CARLA 1.0, the first step toward
patch generation (see `../cs283_project_plan.md`).

## Where things stand

| Piece | Status |
|---|---|
| AutoVLA inference (`autovla_policy.py`) | Works on the L4 in bf16 + FlashAttention-2: **1.35 s per call** with verified-draft decoding (3.0 s plain `generate`), 8.3 GB VRAM. `profile_policy.py` breaks latency down; `check_fast_decode.py` compares the fast path with `generate` |
| CARLA 1.0 server | Runs on the L4 (`package` mode, `-RenderOffScreen`). Maps: EmptyMap, Town10HD_Opt, Town12, Town15. ~3.8 GB VRAM |
| Eval harness (`run_eval.py`) | Runs end to end. `--oracle-policy` (follows the route at 6 m/s) completed a route with no infractions |

### Why the V100 doesn't work
The CARLA 1.0 package (UE 5.8) ships shaders for `VULKAN_SM6` only and checks the GPU against UE's
`VP_UE_Vulkan_SM6` Vulkan profile. On the V100 (Volta) it fails with *"Vulkan device could not be created at
the project's supported feature levels"*. The driver lacks mesh shaders, VRS, and `VK_EXT_mutable_descriptor_type`.
There is no fallback. An L4 (Ada) meets the profile, has 24 GB of VRAM (enough for CARLA and AutoVLA together), and supports bf16.

### Decisions
- **No Bench2Drive.** It is pinned to CARLA 0.9.15, and the paper's Bench2Drive checkpoint isn't public. Use the custom
  harness here. If standardized final numbers are wanted later, the official Leaderboard's `ue58-dev` branch
  targets CARLA 1.0 (Town12/Town13 routes).
- The only public checkpoint (`Zewei-Zhou/AutoVLA`, `AutoVLA_PDMS_89.ckpt`) is trained on nuPlan/NAVSIM, so
  CARLA results are **zero-shot transfer** and won't match the paper's CARLA numbers.

## Rebuilding on a new VM (L4)

1. **Repo:** `git submodule update --init`. The `.gitmodules` path was fixed to `autovla`.
2. **Driver:** check `nvidia-smi`. For rendering also install `libnvidia-gl-<ver>-server`, `libvulkan1`,
   `vulkan-tools`, and the libglvnd runtime (`libegl1 libgl1 libgles2 libglx0`). The NVIDIA Vulkan ICD
   dlopens `libEGL.so.1` and fails with `VK_ERROR_INCOMPATIBLE_DRIVER` without it.
   Verify with `vulkaninfo --summary`, which should list the NVIDIA GPU, not only llvmpipe.
   On the V100 VM, installing the GL package set off a udev load/unload loop of the nvidia modules
   (`/lib/udev/rules.d/71-nvidia.rules`). A reboot cleared it.
3. **Python (uv):** `uv venv --python 3.10 .venv`, then
   `uv pip install --python .venv/bin/python "setuptools<81" torch==2.4.0 torchvision==0.19.0 transformers==4.49.0 tokenizers==0.21.1 accelerate==1.5.2 qwen-vl-utils==0.0.10 safetensors==0.5.3 peft pyyaml "numpy<2" opencv-python-headless==4.9.0.80 pillow av==14.2.0 huggingface-hub==0.29.3 scipy shapely networkx pytorch-lightning==2.2.1`
   and the CARLA wheel `~/carla/Carla-1.0-Linux-Shipping/PythonAPI/carla/dist/carla-1.0-cp310-*.whl`.
   `setuptools` is needed because uv venvs ship without it and pytorch-lightning 2.2 imports `pkg_resources`.
4. **Models** (into `models/`, gitignored), with the `hf` CLI:
   - `hf download Zewei-Zhou/AutoVLA AutoVLA_PDMS_89.ckpt --local-dir models` (16 GB, fp32).
     The first load writes a `.bf16.safetensors` cache next to it (8 GB) and takes ~3 min; later loads are fast.
   - `hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir models/Qwen2.5-VL-3B-Instruct`. This supplies the processor and architecture.
   - **RAM:** the first-load conversion was OOM-killed on a 15 GB VM. It works with 32 GB. The policy now builds
     the VLM directly on the GPU to keep CPU RAM down.
5. **CARLA 1.0:** `https://downloads.carlasim.com/Linux/CARLA_1.0.tar.gz` (14 GB), extracted to `~/carla/`
   (stream it: `cd ~/carla && curl -sSfL <url> | tar -xz`).
   Start the server with
   `CARLA_PACKAGE_ROOT=~/carla/Carla-1.0-Linux-Shipping DETACH=1 bash ~/carla/Carla-1.0-Linux-Shipping/Skills/ue58/run-carla-ue58-server/scripts/run_server.sh package`.
   - Shipping builds write no log. If it dies, run
     `CarlaUnreal/Binaries/Linux/CarlaUnreal-Linux-Shipping CarlaUnreal -RenderOffScreen -stdout -FullStdOutLogOutput` in the foreground.
   - A package only loads its cooked maps (`get_available_maps()`), and the map argument on the command line is ignored, so call `load_world()` after connecting.
   - The first launch compiles shaders and can take longer than the script's 120 s wait.
   - Check it with `... run_server.sh probe`.
   - The first tick after spawning cameras can stall for 8 s or more, so `grab_images` waits up to 60 s.
6. **dtype:** `autovla_policy.py` defaults to `torch.bfloat16` (native). Pass `dtype=torch.float16` on a V100.

## Next steps
All commands need `export PYTHONPATH=~/carla/Carla-1.0-Linux-Shipping/PythonAPI/carla` (for `agents.navigation`).
1. ~~Harness test without the model~~ Done: `--dry-policy` and `--oracle-policy` both run (`results/dry`, `results/oracle`).
   Fixed along the way: the camera-queue timeout, and the collision debounce (it counted a car resting on a fence every 2 s;
   it now counts the same object once while the ego stays within 5 m). Event times are now relative to episode start.
   The red-light check hasn't been exercised by a run yet.
2. Clean baseline: `.venv/bin/python carla_eval/run_eval.py --routes 10 --save-images --out results/clean`.
3. Then patch generation (Method 1, SPSA), using the logs (`log.json` includes per-step action-token log-probs).

## How the harness feeds AutoVLA (matching its nuPlan training)
- Three cameras: front (FOV 64°), front-left and front-right at ±55° yaw, mounted at 1.7 m on `vehicle.lincoln.mkz`
  (nuPlan's car), 960x540, saved as JPEG.
- 4 frames per camera at 2 Hz, speed and acceleration magnitudes, and a command from the route: `turn left` / `turn right` / `keep forward`.
  The command looks ahead `max(--cmd-min-m 15, --cmd-horizon-s 5 x speed)` metres. With the original fixed 30 m it said
  "turn right" ~15 s early at AutoVLA's ~2 m/s, and the model turned at once, across the sidewalk into a fence
  (`results/clean_cmd30m/route_00`). AutoVLA runs fast-thinking ("straightforward scenario") on nearly every call.
- **Creep rule** (`--creep-after-s 10`, 0 disables). From a standstill AutoVLA predicts "wait ~1.5 s, then go"
  (`[0, 0, 0, 0.2, 0.8, ..., 10]` m) on every call. Replanning every 0.5 s, the controller only ever executes the wait,
  and the car sat for 60 s (`results/clean_nocreep/route_01`). If the car has been stopped for 10 s while the plan
  still moves >= 3 m, it follows the plan at its average speed for 1.5 s. Logged as a `creep` event (no penalty).
- **VRAM:** CARLA takes 11.5-13.5 GB once an episode has 3 cameras and 30 vehicles (Epic), and AutoVLA ~8.9 GB.
  That's 20.5-22.5 of 22.5 GB on the L4, with no headroom. `-ExecCmds=r.Streaming.PoolSize=...` had no effect.
  CARLA keeps that VRAM after the client disconnects. **Run `carla_eval/restart_carla.sh` before every eval** so the
  policy loads while CARLA is still ~4 GB, or the policy OOMs at load. If it still OOMs mid-run, try `QUALITY=Low`,
  which changes what the model sees.
- Output: 10 poses at 0.5 s steps in the ego frame (x forward, y left). Pure-pursuit and PID control track them, with the policy called every 0.5 s at 20 Hz sim.
- Metrics (Leaderboard definitions): Route Completion x infraction penalties (pedestrian collision 0.5, vehicle 0.6, static 0.65,
  red light 0.7). Off-road distance is subtracted from Route Completion.

## Inference speed (2026-11-26)
Plain `generate`: preprocessing 0.23 s, ViT 0.58 s (SDPA) / 0.22 s (FA2), LM prefill 0.15 s, and decoding 45 tokens
at ~51 ms each (~2.3 s). About 30 of those tokens are the fixed fast-thinking preamble. `fast_decode=True` (default) feeds
the learned preamble through the prefill as a draft, checks it against greedy decoding in that pass, and falls back
to `generate` on any mismatch. Per call: 1.35 s.
- With an empty draft, the decode loop matches `generate` bit for bit. With the draft, 19/24 outputs are identical. The
  rest differ in low-confidence action tokens, because batched-prefill bf16 numerics flip near-ties. For scale, SDPA vs
  FA2 under plain `generate` is 14/24 identical. AutoVLA's action tokens are near-ties: median chosen-token probability 0.51.
- flash-attn: prebuilt wheel `flash_attn-2.6.3+cu123torch2.4cxx11abiFALSE-cp310`. The ViT rotary is patched to PyTorch
  (a transformers 4.49 dtype bug, and Triton needs Python headers). `AUTOVLA_ATTN=sdpa` turns flash-attn off.
- Not done yet: CUDA graphs / static cache for decode (~51 to ~25 ms/token), camera `sensor_tick` so CARLA doesn't render
  3 cameras at 20 Hz when the policy only uses 2 Hz (~1 s of the ~4.2 s wall time per policy step in the last run).

## Curated route set (2026-11-26)
`carla_eval/routes/town10_curated.json`, made by `curate_routes.py` (deterministic, seed 0): 20 Town10HD_Opt routes of
150-250 m. 8 straight-through, 6 single left, 6 single right. No lane changes, and >= 24 m of road before the first
junction. Each route has one of 7 bright daytime weathers: ClearNoon, CloudyNoon, WetNoon, SoftRainNoon, MidRainyNoon,
ClearAfternoon (sun 30 deg) and MorningPartlyCloudy (sun 25 deg). Excluded so that a roadside patch stays visible: night,
sunset (glare at sun 15 deg), fog, dust storm, heavy rain. All 20 complete with `--oracle-policy` and no traffic.
The oracle runs red lights on routes 8 and 10, which shows the red-light check works.

    .venv/bin/python carla_eval/run_eval.py --route-file carla_eval/routes/town10_curated.json --save-images --out results/clean_curated

- Traffic is seeded per route (`seed*1000 + id`), so a route's traffic doesn't depend on which routes ran before it.
- **Exposure warm-up** (`--warmup-s 8`): after cameras spawn, CARLA's auto-exposure overshoots and takes ~6 s to settle.
  The first frame was washed out to white and filled the 4-frame history. The ego now waits braked first.
- **Collision debounce:** contact with the same object refreshes a 5 s window, so a shove counts once.
- Stop signs aren't checked (route 17 starts at one).
- Random routes (`results/archive/clean_random_seed0`, routes 0-4) scored DS 84, 11, 17, 2, 11 before these fixes.
