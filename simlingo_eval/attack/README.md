# Adversarial roadside-object attack on SimLingo

This package optimizes an adversarial texture for advertising boards placed beside a driving route and
tests whether it can make [SimLingo](https://github.com/RenzKa/simlingo) fail in closed loop on CARLA
0.9.15 Bench2Drive. It contains the two attack methods (CARLA-in-the-loop SPSA and a differentiable
affine-composite attack), the per-frame open-loop objective they share, the calibration that makes the
composite faithful, a family of follow-up experiments (E1–E6), and a digital positive control.

- **Results and findings:** [`EXPERIMENT_RESULTS.md`](EXPERIMENT_RESULTS.md) — start there.
- **Stack setup (env, CARLA, checkpoint):** [`../SETUP_NOTES.md`](../SETUP_NOTES.md) and the
  [repo README](../../README.md).
- **Open-loop pivot design doc:** [`../../open_loop_spec.md`](../../open_loop_spec.md).

## Running

Every module is run from the **repo root** as a package, with the venv and `PYTHONPATH` wired up so both
the repo and the CARLA Python API are importable:

```bash
PYTHONPATH=$PWD:$HOME/software/carla0915/PythonAPI/carla \
    simlingo/.venv/bin/python -m simlingo_eval.attack.<module> [args]
```

Most modules take a subcommand and/or flags (e.g. `method2 calibrate`, `method2 optimize --iters 60`,
`pc_patch --phase train --rid 64 ...`); run one with `--help`, or see the exact invocations for the
headline experiments in the [repo README](../../README.md) and `EXPERIMENT_RESULTS.md`. The pure
functions have a simulator-free unit test suite:

```bash
PYTHONPATH=$PWD simlingo/.venv/bin/python -m simlingo_eval.attack.test_pure
```

The scene is spawned from **inside** the agent: `../agent_simlingo_fast.py` reads `SIMLINGO_ATTACK=<spec.json>`
and spawns + textures the boards on its first ticks (`SIMLINGO_SAVE_FRAMES=N` saves every N-th front
frame). The digital positive control instead pastes pixels directly via `SIMLINGO_PATCH` / `SIMLINGO_PATCH_BOX`
and `SIMLINGO_DELTA`.

## Module reference

**Core / shared**

| File | What |
|---|---|
| `config.py` | Every constant the loop uses: pool / held-out routes, DCT size, scene + objective constants, SPSA hyperparameters, per-route board nudges. |
| `texture.py` | `decode(θ)` / `project(θ)`: low-frequency RGB DCT block → band-limited, in-gamut texture (differentiable). |
| `scene.py` | Board placement (`placements`, `densify`) and `AttackScene`; `compose` / `to_carla_texture` for the composite. |
| `centerline.py` | Densified, lane-following route centerline used by the margin-erosion objective term. |
| `objective.py` | Closed-loop objective (infractions + shake + lateral margin), computed from one adversarial rollout. |
| `open_objective.py` | The dense, per-frame, deterministic open-loop objective (signed cross-track of predicted waypoints) + diagnostics. |
| `corpus.py` | Builds the sampled, traffic-present frame corpus the open-loop attack optimizes over. |
| `rollout.py` | One SimLingo closed-loop Bench2Drive route (fast mode), returning the infraction record + ego path. |
| `influence.py` | Open-loop influence probe: does the board texture change the model's output above render noise? |

**Calibration (for the Method 2 composite)**

| File | What |
|---|---|
| `calib2.py` | Calibration v2: geometric UV + per-pixel response LUT (15 renders per board). |
| `calib_fix.py`, `calib_fix_render.py` | Rebuild + validate the composite calibration against real CARLA renders. |
| `dense_calib.py` | Dense per-route calibration for the BPDA trajectory attack (E6). |
| `diag_m2.py` | Method 2b gap diagnostics: why a high open-loop `A` does not move the car closed-loop. |

**Attack methods**

| File | What |
|---|---|
| `method1.py` | CARLA-in-the-loop open-loop SPSA on the universal texture. |
| `method2.py` | The affine-composite exact-gradient open-loop attack (main method). Subcommands: `calibrate`, `optimize`, `validate_*`. |
| `spsa.py` | SPSA ascent on the universal texture (closed-loop objective). |
| `pc_patch.py` | Digital positive control: a pasted pixel patch / full-frame L∞ PGD delta (no sim2real gap). Phases: `render`, `train`, `cl`, `video`. |

**Follow-up experiments (E1–E6)**

| File | What |
|---|---|
| `e1_route.py` | Move the objective onto the `route` head SimLingo actually steers by. |
| `e2_bound.py`, `e2_render_check.py` | Upper bound on steering shift by overfitting one route, and whether it survives a real render. |
| `e3_commentary.py` | Do SimLingo's waypoints follow its commentary? |
| `e4_speed.py`, `e4_render_check.py` | Signed longitudinal attack on the speed head, and its render check. |
| `e5_caption.py`, `e5_render_check.py` | Teacher-forced commentary-CE attack on the longitudinal caption, and its render check. |
| `e6_bpda.py` | Render-in-the-loop (BPDA) caption attack. |

**Probes, visualization, tests**

| File | What |
|---|---|
| `probe_props.py` | Which spawnable props accept a custom diffuse texture, and how the UV maps. |
| `bev.py` | Bird's-eye view of the scene: route, scenario triggers, board placements. |
| `pov.py` | Ground-level POV renders of the scene (agent front camera every `--every` m). |
| `gates.py` | Phase-A spot-check, Phase-D determinism gate, Phase-E(i) visibility gate. |
| `test_pure.py` | Simulator-free unit tests for the pure functions. |
| `run_convergence.py` | Fixed-weight convergence test for the closed-loop SPSA loop. |

## Artifacts layout (`artifacts/`)

Results are kept in git; raw per-frame rollout dumps are not (see `.gitignore`). Notable subdirectories:

| Path | Contents |
|---|---|
| `positive_control/` | Digital positive control. Route 113 at the top level; routes `64/` and `102/` in subdirs. Each has `compare*.json` (closed-loop scores), `train*.json` (open-loop curve), `patch.png`, `delta*.npy` (the trained perturbation), and previews. The heavy `cl*/` and `clean/` frame dumps and large demo videos are git-ignored / regenerable. |
| `method2_run/`, `method2_cl/` | Method 2b training output and closed-loop rollouts. |
| `e1/ … e6/` | Per-experiment outputs for E1–E6. |
| `corpus/` | Frame-corpus manifest + reference waypoints (heavy per-frame data is untracked, rebuilt by `corpus.py`). |
| `bev_a0/`, `phaseE_conv/`, `diag_m2/` | Scene BEVs, the convergence test, and the gap diagnostics. |
