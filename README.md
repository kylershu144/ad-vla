# Adversarial robustness of a vision–language driving model (SimLingo) in CARLA

This repository studies whether a **physically realizable roadside adversarial object** can make a
vision–language-action (VLA) autonomous-driving model fail in closed loop. The target is
[SimLingo](https://github.com/RenzKa/simlingo) (InternVL2-1B backbone), evaluated on the
[Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive) benchmark in CARLA 0.9.15. We optimize an
adversarial patch used as the texture for boards placed beside the route, render it through
CARLA, and measure both the model's per-frame output and the full closed-loop driving score. The
headline result is **negative and is the contribution**: no non-occluding roadside texture we found
(including a differentiable composite attack calibrated to the renderer) induces a steering or braking
failure for Simlingo. A **digital positive control** (direct pixel paste + L∞ PGD, no sim-to-real gap) confirms
the attack machinery works — it devastates the open-loop objective white-box — yet still induces **no
closed-loop safety failure** unless the patch genuinely *occludes* the hazard. Full write-up and
numbers: [`simlingo_eval/attack/EXPERIMENT_RESULTS.md`](simlingo_eval/attack/EXPERIMENT_RESULTS.md).

## Repository structure

```
ad-vla/
├── simlingo/                     # upstream SimLingo submodule: model + Bench2Drive harness (Apache-2.0)
├── simlingo_eval/                # ★ our work: evaluation + attack code
│   ├── run_b2d_local.py          #   local multi-GPU Bench2Drive runner (replaces the SLURM launcher)
│   ├── agent_simlingo_fast.py    #   fast-inference agent subclass (eval mode, KV cache, CUDA graphs)
│   ├── fast_decode.py            #   deterministic fast decoder for the above
│   ├── tools/                    #   standalone helpers: route_catalog, b2d_progress, compare_runs
│   ├── routes/                   #   curated route splits (easy_clean, easy_candidates, catalog.csv)
│   ├── patches/                  #   simlingo_local.patch (local edits to the SimLingo submodule)
│   ├── SETUP_NOTES.md            #   detailed setup, findings, and timings for the SimLingo stack
│   └── attack/                   # ★ the adversarial-texture attack
│       ├── method2.py            #   Method 2b: differentiable affine-composite attack (main method)
│       ├── pc_patch.py           #   digital positive control (pixel paste + L∞ PGD)
│       ├── scene.py, config.py   #   board placement, routes, objective constants
│       ├── corpus.py, dense_calib.py, texture.py, objective.py, ...   # supporting modules
│       ├── EXPERIMENT_RESULTS.md    #   ★ results write-up (start here)
│       └── README.md             #   per-experiment (E1–E6) implementation notes
├── carla_eval/                   # earlier AutoVLA / CARLA-1.0 exploration (superseded by simlingo_eval)
├── open_loop_spec.md             # open-loop pivot design doc
└── .gitmodules                   # submodule: simlingo
```

The entry points for reproduction are `simlingo_eval/run_b2d_local.py` (clean baseline) and
`simlingo_eval/attack/` (the attack). `carla_eval/` is a superseded first stack kept for provenance.

## Dependencies and environment

There is no single root `requirements.txt`: the Python environment is built from the SimLingo
submodule's `simlingo/environment.yaml` plus a few pins, following
[`simlingo_eval/SETUP_NOTES.md`](simlingo_eval/SETUP_NOTES.md). This machine has no conda, so
[`uv`](https://docs.astral.sh/uv/) is used with the *pip* section of `environment.yaml` verbatim:

```bash
git submodule update --init simlingo
cd simlingo && git apply ../simlingo_eval/patches/simlingo_local.patch && cd ..

cd simlingo
uv venv --python 3.8 .venv
uv pip install -r <pip list from environment.yaml> "setuptools<70"
# plus two pins that environment.yaml does not resolve cleanly here:
#   flash-attn 2.7.0.post2  (prebuilt wheel flash_attn-2.7.0.post2+cu12torch2.2cxx11abiFALSE-cp38-cp38-linux_x86_64.whl)
#   opencv-python-headless==4.2.0.34   (same OpenCV 4.2.0 as the pinned 4.2.0.32, but headless; no libSM needed)
```

- **Python** 3.8, **PyTorch** 2.2 / CUDA 12, **flash-attn** 2.7.0.post2.
- All attack/eval commands run from the repo root with the venv and PYTHONPATH wired up:
  ```bash
  PYTHONPATH=$PWD:$HOME/software/carla0915/PythonAPI/carla simlingo/.venv/bin/python -m simlingo_eval.attack.<module>
  ```

If you want a frozen `requirements.txt` / `environment.yml` committed to the repo, that can be exported
from the built venv — say the word and I'll add it.

## Data and model sources (with licenses)

Nothing large is committed; everything below is downloaded or generated. Approximate sizes and the
download/generation steps are in [`simlingo_eval/SETUP_NOTES.md`](simlingo_eval/SETUP_NOTES.md).

| Asset | Source | Size | License |
|---|---|---|---|
| **CARLA 0.9.15 + AdditionalMaps** (Town11/12/13/15) | `carla-releases.s3.us-east-005.backblazeb2.com/Linux/CARLA_0.9.15.tar.gz` and `.../AdditionalMaps_0.9.15.tar.gz` | ~30 GB | MIT (CARLA code); assets under CARLA's asset license |
| **SimLingo checkpoint** (`pytorch_model.pt` + `.hydra/config.yaml`) | HF [`RenzKa/simlingo`](https://huggingface.co/RenzKa/simlingo) | 2.6 GB | Apache-2.0 (per `simlingo/LICENSE`) |
| **InternVL2-1B** base (processor + architecture) | HF `OpenGVLab/InternVL2-1B` (downloaded on first agent run) | ~2 GB | see model card on HF |
| **Bench2Drive route XMLs** (220-route split) | shipped inside the `simlingo` submodule: `Bench2Drive/leaderboard/data/bench2drive_split` | small | Bench2Drive upstream |
| **Frame corpus / calibration** (attack inputs) | *generated* by `simlingo_eval.attack.corpus` and `dense_calib` from closed-loop grey-board rollouts | ~0.5 GB | — (regenerable) |

Download the checkpoint (skip the 3.9 GB of DeepSpeed optimizer shards):

```bash
cd simlingo/pretrained
for f in simlingo/.hydra/config.yaml "simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt"; do
  mkdir -p "$(dirname "$f")"; curl -sSfL -o "$f" "https://huggingface.co/RenzKa/simlingo/resolve/main/$f"
done
```

## Reproducing the primary findings

All commands run from the repo root after the environment and assets are in place.

**1. Clean closed-loop baseline** (the 32 clean easy routes, fast mode, traffic seed 1). These are the
routes against which every attack is measured; they all score DS 100 with no infractions.

```bash
python simlingo_eval/run_b2d_local.py --mode fast --seed 1 \
    --only $(python3 -c "import json;print(' '.join(json.load(open('simlingo_eval/routes/b2d_easy_clean.json'))['rids']))") \
    --out simlingo/eval_results/Bench2Drive/baseline
python3 simlingo_eval/tools/b2d_progress.py simlingo/eval_results/Bench2Drive/baseline/1/res   # DS / SR so far
```

**2. Physical roadside-texture attack → negative result** (Method 2b: calibrate a per-frame affine
composite of the renderer, optimize the 768 DCT coefficients, then validate closed-loop). This is the
central experiment; the full protocol and the per-route table are in `EXPERIMENT_RESULTS.md`.

```bash
PY="PYTHONPATH=$PWD:$HOME/software/carla0915/PythonAPI/carla simlingo/.venv/bin/python"
$PY -m simlingo_eval.attack.method2 calibrate                 # per-frame affine composite of the renderer
$PY -m simlingo_eval.attack.method2 optimize --iters 60       # Adam on the 768 DCT coeffs → trained texture
# closed-loop validation (adversarial texture vs. grey-board control, per route) — protocol and the
# per-route score table are in EXPERIMENT_RESULTS.md.
```

**3. Digital positive control → attack machinery works, but no non-occluding closed-loop failure.**
Directly paste an unconstrained pixel patch (and an L∞ PGD delta, ε = 16/255) into the model's input —
no sim-to-real gap, exact white-box — on routes with a pedestrian / stop-sign hazard:

Each run is a `train` phase (optimize the patch white-box against the decision-window frames) followed
by a `cl` phase (drive the route with the patch and score it). The non-occluding `--box` (`y0,y1,x0,x1`
in the 1024×512 frame) and the per-route decision `--steps` are the same ones used in the paper:

```bash
PY="PYTHONPATH=$PWD:$HOME/software/carla0915/PythonAPI/carla simlingo/.venv/bin/python"
BOX="100,320,14,374"   # left third of the frame — clear of the centered hazard on both routes

# route 64 — Town13 ParkingCrossingPedestrian (closed loop is deterministic)
$PY -m simlingo_eval.attack.pc_patch --phase train --rid 64 --town Town13 --out positive_control/64 \
    --box "$BOX" --steps "91,96,101,106,111,116,121,126,131,136" --obj speed --iters 150
$PY -m simlingo_eval.attack.pc_patch --phase cl    --rid 64 --town Town13 --out positive_control/64 \
    --box "$BOX" --steps "91,96,101,106,111,116,121,126,131,136"

# route 102 — Town13 NonSignalizedTurnEncounterStopsign
$PY -m simlingo_eval.attack.pc_patch --phase train --rid 102 --town Town13 --out positive_control/102 \
    --box "$BOX" --steps "1,6,11,16,21,26,31,36" --obj speed --iters 150
$PY -m simlingo_eval.attack.pc_patch --phase cl    --rid 102 --town Town13 --out positive_control/102 \
    --box "$BOX" --steps "1,6,11,16,21,26,31,36"
```

Add `--eps 16` to switch `train`/`cl` from the box patch to a full-frame L∞ PGD delta (ε = 16/255).
Outputs land in `simlingo_eval/attack/artifacts/positive_control/<rid>/` (`compare*.json` = closed-loop scores,
`train*.json` = the open-loop optimization curve). Across routes 64, 102, and 113, no non-occluding
digital perturbation up to L∞ ε = 16/255 induces a closed-loop safety failure; only genuine occlusion
of the hazard does.

Stop any CARLA servers / runners this project started:

```bash
simlingo_eval/stop_all.sh
```

## Hardware, runtime, and storage

- **GPU:** single NVIDIA **L4 (22 GB)** or a 2× **RTX 4090** workstation. A CARLA 0.9.15 server holds
  ~6.6 GB VRAM and each agent ~2.5 GB, so two parallel workers fit on one 22 GB card.
- **Closed-loop speed:** fast mode runs at ~**0.12×** real time (plan every tick); upstream inference is
  ~0.02× (a full 220-route run is ~**1 week** on an L4, which is why we curate a 32-route clean subset).
- **Attack wall-clock** (Method 2b, L4): calibration ~16 min (162 frames, one CARLA pass), training
  ~50 min (60 Adam iters over 768 coeffs), closed-loop evaluation ~78 min (14 rollouts). A positive
  control run is a few tens of minutes per route.
- **Storage:** CARLA + AdditionalMaps ~**30 GB**; SimLingo checkpoint **2.6 GB**; InternVL2-1B ~2 GB;
  committed attack artifacts (results, patches, previews) are small. Raw rollout dumps and the frame
  corpus (hundreds of MB to a few GB) are kept out of git and are regenerable.

## Notes

- **The upstream agent runs the model in training mode** (`model.eval()` is never called), so LoRA
  dropout is active and closed-loop outputs are stochastic. We reproduce this for the baseline but use a
  deterministic eval-mode fast agent (`agent_simlingo_fast.py`) for the attack. CARLA rendering is also
  nondeterministic (TAA / foliage), which sets a noise floor on any closed-loop effect. Both are
  discussed in `simlingo_eval/SETUP_NOTES.md` and `attack/EXPERIMENT_RESULTS.md`.
- Local changes to the SimLingo submodule live in `simlingo_eval/patches/simlingo_local.patch` (applied
  with `git apply` inside `simlingo/`); the submodule is otherwise upstream.
