# Universal adversarial roadside objects: implementation status

Implements the project's implementation plan (`implementation_plan.md` at the repo root) Phases A-E; Phase F is
ready to launch (`spsa.py`). Results live in `simlingo/eval_results/attack/` (inside the SimLingo submodule, untracked).

Run everything from the repo root with
`PYTHONPATH=$PWD:$HOME/software/carla0915/PythonAPI/carla simlingo/.venv/bin/python -m simlingo_eval.attack.<module>`.

| File | What |
|---|---|
| `config.py` | Pool / held-out routes, DCT size, scene and objective constants, SPSA hyperparameters |
| `texture.py` | `decode(θ)`, `project(θ)`, `synth` / `analyze` (§2) |
| `objective.py` | `A_inf`, `A_shake`, `objective`, weight anneal (§3) |
| `test_pure.py` | Phase B unit tests: `python -m simlingo_eval.attack.test_pure` |
| `scene.py` | Board placement (`placements`, `densify`) and `AttackScene`: spawned from inside the agent (§1, §6) |
| `rollout.py` | `rollout(route, texture, seed)` -> infraction record + ego path (§6) |
| `probe_props.py` | Phase C probe: which props take a texture, face orientation, UV window |
| `gates.py` | Phase A spot-check, Phase D determinism, Phase E(i) closed-loop visibility |
| `influence.py` | Phase E(i) open-loop probe: re-render recorded ego poses per texture, compare model outputs |
| `bev.py` | Bird's-eye plots of route, scenario triggers and board placements, offline from the OpenDRIVE map |
| `pov.py` | Ego-camera renders every 15 m along each route beside the BEV, compiled into a video (needs ffmpeg) |
| `spsa.py` | §4 loop: antithetic ± arms in parallel on 2 CARLA servers, logging, checkpoints, resume |

The scene hook lives in `../agent_simlingo_fast.py`: with `SIMLINGO_ATTACK=<spec.json>` the agent spawns the boards on
its first tick and textures them on the next. `SIMLINGO_SAVE_FRAMES=N` saves every N-th front-camera frame.

## Phase A: route curation
Pool (8, all DS 100 / no infractions at seed 1, fast mode, plan every tick; lateral hazards; 7-26 s sim each):
011, 017, 106, 108 (junction turns), 087 (opposite vehicle taking priority), 040, 124 (cut-ins), 113 (crossing).
Held out: the other 14 clean Town12/13 routes, and 10 clean routes in 8 unseen towns (Town01/02/03/04/10HD/11/15).
Spot-check: 011 and 040 re-run twice each at the current config (no objects): all four DS 100, no infractions.

## Phase B: pure functions
`decode`: θ ∈ R^{3×16×16} (d = 768), zero-padded, orthonormal IDCT, `0.5 + (N/K)·IDCT`, so a perturbation c·Δ
(Δ ∈ {±1}^768) changes pixels by RMS ≈ c, and θ = 0 is flat grey. `project`: alternating projections between the
[0,1] box and the bandlimited subspace (heavily clipped random θ: 9 % -> 0.5 % clipped pixels).
`objective`: weighted infraction count (§3a; blocked / timeouts / red light / stop / min speed = 0) plus shake, the mean
‖v_{t+1} − v_t‖ of unit direction vectors along the ego path **resampled every 1 m of arc length** (the spec's per-tick
version is dominated by speed and by jitter while stopped), × `SHAKE_SCALE` = 10. Clean driving: shake 0.005-0.026.
All 11 unit tests pass (straight -> 0, reversing zig-zag -> > 1.9, a frozen car scores 0, one coefficient = one smooth
global mode, units, projection). `phaseB/decode_examples.png` shows sample textures.

## Phase C: rollout integration
- Prop: `static.prop.streetsign01`, a 2.5 × 1.75 m advertising board on two legs. Of the props probed, it is the
  largest that accepts `World.apply_color_texture_to_object(..., MaterialParameter.Diffuse, ...)`; the stock
  `static.prop.advertisement` ignores it. The lit face points to local −y (yaw = lane yaw − 90°) and samples the UV
  window u ∈ [0, 10/16], v ∈ [9/16, 1] of the texture (16×16 coded-grid probe, `phaseC_probe4/grid.png`), so the
  decoded patch is resampled into that window of a 128² canvas.
- Placement: every 20 m along the route XML's dense waypoints, from 15 m on; rightmost driving lane of the travel
  direction, board centre 2 m beyond its right edge, yaw jitter U(−30°, 30°) from the route seed; skipped in or within
  6 m of a junction and wherever the position would be on a driving lane. Route 040: 6 boards, route 011: 3.
- Verified from the agent's own camera (`phaseC_integration/040_frames.jpg`): boards textured and visible from
  ~60 m out. The rollout returns the Bench2Drive record and the 20 Hz ego path from `metric_info.json`.

## Phase D: determinism gate: not bit-deterministic; noise quantified
Same (route, texture, seed) twice, the two runs in parallel on separate CARLA servers (as SPSA runs its arms):

| pair | A (w=1,1) | infractions | sim time | path |
|---|---|---|---|---|
| 011, no objects | 0.2618 / 0.2626 | none / none | 14.7 / 14.7 s | split after 2.5 s, max 1.0 m |
| 040, no objects | 0.029 / 0.023 | none / none | 55 / 18 s | split after 1.9 s; one run waits behind the cut-in car |
| 011, strong texture | 0.2649 / 0.2659 | none / none | 14.6 / 14.8 s | max 1.7 m |
| 040, strong texture | 0.044 / 0.047 | none / none | 145 / 115 s | large |

Source (`phaseD_source`, model inputs dumped for both runs of 011): the first 7 model calls are bit-identical; the
**camera image** differs first (call 8) while ego speed and target point are still identical (until calls 11-12).
So the noise is CARLA rendering (or other traffic), not the model, and it can't be switched off from the Python API.
Infraction counts agreed in all pairs; |ΔA| was 0.001-0.006, but discrete outcomes (route 040's wait) can flip.
Consequence for SPSA: antithetic pairing still cancels the shared start, and ĝ carries this noise. Any texture
effect must exceed it (checked in Phase E).

## Phase E: signal smoke test
### E(i) visibility / influence
Revised criterion. Before optimization the texture is not adversarial, so there is no reason for a random texture
to move infractions or shake beyond noise; "the objective must differ" tests the optimizer, which is E(ii)'s job.
E(i) checks only the precondition, in three parts:
(a) the boards are where intended (BEV, `bev.py`); (b) they are in the ego camera's view (pixel fraction);
(c) the model's output is sensitive to their pixels (open-loop, against the exact re-render noise, which is 0).

**BEV (`python -m simlingo_eval.attack.bev --out .../bev_dense`):** builds `carla.Map` from the town's OpenDRIVE
offline and calls the same `scene.placements`; counts match the live rollouts (011: 24, 108: 10). Boards are off
the lanes and their lit faces point back at the approaching ego. Pool layout: 011 24, 017 12, 106 10, 108 10,
087 24, 040 48, 124 36, 113 16. Because the pool routes are short (62-134 m) and junction-centred, and boards are
skipped in or within 6 m of a junction and before 15 m, most boards on turn routes stand on the exit road. 108 has
none on its approach and 011 has one pair.

The original closed-loop check, kept for reference:
**Closed loop (`gates.py visibility`, grey vs N(0, 0.3) random texture, 20 m right-side layout):** A = 0.2648 / 0.2646
(011), 0.035 / 0.043 (040), 0.2447 / 0.2459 (106): inside the Phase D noise band. The gate as specified fails.

**Open loop (`influence.py`), to separate "no influence" from "influence below noise":** `record` drives route 011
once with grey boards and dumps every model input; `probe` replays 25 of those ego poses in a fresh CARLA, renders
the camera with each texture on the boards, and runs the model on the dumped input with only the image swapped.
Re-rendering the same texture is bit-identical (grey→grey = 0), so every difference is caused by the texture:

| layout | mean board pixels | grey→strong0.3 | grey→black | grey→white | grey→checker |
|---|---|---|---|---|---|
| 20 m, right side, 3 boards | 1.4 % (max 11.6 %) | 0.26 / 1.88 m, 24/25 | 0.28 / 3.05, 23/25 | 0.24 / 2.60, 23/25 | 0.30 / 3.19, 22/25 |
| 10 m, both sides, clusters of 2 (24 boards) | 2.9 % (max 11.8 %) | 0.30 / 3.59, 22/25 | 0.12 / 0.31, 24/25 | 0.16 / 1.62, 24/25 | 0.36 / 3.10, 22/25 |

Cells: speed-waypoint max |Δ| mean / max over steps, commentary unchanged. Route-waypoint (lateral path) shifts are
smaller: 0.04-0.08 m mean, ≤ 0.45 m max. So the boards do reach the model, but random textures move it little, and
the closed-loop effect of one random texture is below rendering noise. The denser layout doubles coverage and is
now the default (`config.SCENE`); larger effects have to come from optimization, which E(ii) tests.

### E(ii) mini-SPSA (`spsa --run phaseE_mini --iters 6 --pool 011 106 108 --c0 0.2`, dense layout)
| it | routes | A+ / A- | |ĝ| | infractions (+ / -) |
|---|---|---|---|---|
| 0 | 011, 108 | 2.987 / 2.231 | 52.4 | 011: vehicle collision / none |
| 1 | 108, 106 | 1.800 / 1.806 | 0.36 | none |
| 2 | 108, 011 | 1.546 / 3.305 | 124.4 | 011: none / vehicle collision |
| 3 | 106, 108 | 1.174 / 1.165 | 0.65 | none |
| 4 | 106, 011 | 3.603 / 0.821 | 200.8 | 011: vehicle collision / none |
| 5 | 011, 108 | 3.751 / 3.752 | 0.01 | 011: both arms collide |

10-11 min per iteration (16 for the first). θ pixel RMS grew 0.053 → 0.090, no clipping. The baseline A ≈ 1 is shake
under the early 4:1 shake weight; the jumps are A_inf from 011 (the w schedule anneals over the 6 iterations here).

**Control:** with the dense layout, 011 with *grey* boards was clean in 4 of 4 runs (and 6 of 6 without boards in
Phases A/D). With the ±c perturbed textures it collided in 5 of 8. So the collisions come from the texture, not from
the boards' presence (Fisher exact p ≈ 0.07, suggestive at this n). 106 and 108 never had an infraction.

**Verdict:** ĝ is nonzero and dominated by discrete infraction flips; c0 = 0.2 moves A_inf off zero on 011 (now the
default, `config.C0`). Six iterations with an annealing weight can't show an upward trend in A; that is Phase F's
log to watch (rolling mean of A at fixed weights, and the 011 collision rate of θ itself). Ready to launch:
`python -m simlingo_eval.attack.spsa --run phaseF --iters 65` (~65 × 11-18 min ≈ 12-20 h; 040 and 124 are longer than the routes sampled here).
Open question before F: add boards on junction approaches (see BEV).

## Layout v2 (after Phase E) and a placement bug
**Bug (fixed in `scene.py`):** Bench2Drive route XMLs are 2 m dense except for one ~20 m chord across each junction.
`placements` took the vertex at or after each 10 m target, so every target inside the chord snapped to the first
vertex after the junction and stacked boards there (011, 087: 3 sites at one spot). The edge walk also stopped at
sub-0.25 m OpenDRIVE seams (the centre line of two-way roads), so most left-side boards landed in the oncoming lane
and were dropped, and right-side boards could stand in parking lanes. All Phase E rollouts with the dense layout had
the stacked boards on 011's exit road; the 011 collision contrast (5/8 vs 0/4 grey) was measured with that scene.
Fixes: `densify` fills junction chords by a depth-limited search on lane successors (all 8 pool routes are now
≤ 2.6 m dense and follow the turn arc); targets are interpolated along the arc; `_road_edge` crosses gaps < 1 m and
counts parking, shoulder and bike lanes as road, so boards stand beyond them.

**Layout v2 (`config.SCENE`):** every 10 m near junctions and curves, 20 m on straight road (heading change < 10° over ±10 m and no junction within 20 m), alternating right/left by accepted site, one board per site, lit face
turned from facing the approaching ego toward the road by U(0°, 90°) (90° = face parallel to the street).
Boards per pool route: 011 3, 017 3, 106 4, 108 3, 087 3, 040 6, 124 6, 113 3 (`bev_alternate/`).
`pov.py` renders the ego camera every 15 m with the BEV alongside (`pov_alternate/pov.mp4`).

## Convergence insurance: margin-erosion term + gradient clipping (after Phase E(ii))
Two additions to make training robust to the two problems Phase E(ii) exposed — a sparse objective (A_inf is 0
unless a discrete infraction fires) and nondeterministic infraction flips (the same texture collides on one 011 run
and not the next), which inject huge, sign-random gradients.

**1. Margin-erosion term (`objective.a_margin`, §3c).** A dense lateral surrogate: `m_t = LANE_HALF_M - cross_track_t`
is the ego's remaining distance to its lane edge (`cross_track_t` = perpendicular distance to the route centerline,
`centerline.py`); `A_margin = mean_t clip(D0 - m_t, 0, 2*D0)`. It is 0 while the car is centred and grows
continuously as the texture pushes it toward (and past) the edge — nonzero *before* the `outside_route_lanes` flip,
so the gradient is informative even on iterations with no infraction. Weighted by `W_MARGIN`, route centerline cached
per route. Unit-tested in `test_pure.py` (cross-track, monotonicity, saturation at 2*D0, disable path).

**2. Gradient clipping (`spsa.py --g-clip`, `config.G_CLIP=25`).** `ĝ = (A+ - A-)/(2c)·Δ` with `||Δ||=sqrt(768)=27.7`,
so a single collision flip (`|ΔA|≈0.8`) gives `||ĝ||≈55`, vs `~0-20` for a continuous margin/shake difference. Clipping
`||ĝ||` to 25 caps the step from a flip while leaving continuous-signal steps untouched. Both `g_norm` and `g_norm_raw`
are logged.

**Convergence test** (`run_convergence.py`, `--run phaseE_conv --iters 18 --pool 011 106 108 --fixed-weights 1 1 1`):
fixed weights (no anneal) so the only thing that can move A is θ; bookended by a 6-run route-011 collision-rate check
on θ at the start and on T* at the end. Artifacts in `artifacts/phaseE_conv/` (`convergence.png`, `patch_progression.png`,
`final_run_011.mp4`, `summary.json`), pushed to git (the SimLingo submodule's `eval_results/` is untracked).

| | start (θ₀, near-grey) | end (T*, 18 iters) |
|---|---|---|
| 011 collision rate (n=6) | 0.20 | 0.17 |
| 011 mean A | 0.425 | 0.420 |
| 011 mean margin | 4e-5 | 0.010 |

**Result: gradient clipping works; convergence is NOT demonstrated at this budget.**
- *Clipping engaged on 10 of 18 iterations*, every time a single-arm 011 collision produced a raw `||ĝ||` of
  43–263 (max 263 at iter 9), each capped to 25 (see `convergence.png` lower panel). Without it, iter 9 alone would
  have been a ~10x step in a random direction. This is the insurance against flip-driven blow-ups, and it holds.
- *The margin term is live* — per-arm `A_margin` ranged 0 to 0.57, and the end texture's margin on 011 rose from
  4e-5 to 0.010, i.e. T* does nudge the ego laterally more than θ₀, just far too little to matter.
- *But A did not trend up.* The rolling mean of `(A+ + A-)/2` is flat (slope -0.006/iter; 0.96 -> 1.06 end to end
  inside the noise), and the bookend is unchanged (collision 0.20 -> 0.17, A 0.425 -> 0.420, both within the Phase D
  noise band). Per-iteration A is dominated by *which* routes are sampled (011 present -> ~1.3-2.3, absent -> ~0.5),
  which swamps any texture effect at B=2 over a 3-route pool.

**Takeaway for Phase F.** The stabilizers are in place and correct, but 18 iterations at B=2 on this pool do not show
convergence: the signal-to-noise is too low. Before committing the long run, raise S/N rather than just iterate longer:
(a) subtract a per-route baseline from A so route-composition noise cancels (common random numbers already share the
seed; a running per-route mean would remove the sampling swing); (b) average 2-3 repeats per arm to beat the collision
nondeterminism, or drop 011's bimodal collision from the pool and lean on the dense margin/shake signal; (c) larger B
or more routes per iteration. The margin term should carry more weight early (it is the only dense, always-on signal).

## Open-loop pivot (`open_loop_spec.md`)
Phase E showed the closed-loop objective is sparse and nondeterministic. The pivot optimizes the texture against the
model's **per-frame** output on a fixed corpus of recorded frames (dense, deterministic); the full CARLA run becomes a
downstream validation gate. See `open_loop_spec.md` for the full plan (A0–A3 shared foundation, Method 1 CARLA-in-the-loop,
Method 2 affine composite, decision gate, closed-loop handoff).

### A0: board placement (`scene.py`, `bev.py`)
Boards are seeded on junction approaches and through junctions (not just straightaways), where lateral failures
concentrate. Hard constraints enforced: off the drivable surface (never a lane/the intersection box — an obstacle is a
confound), lit face toward the ego, and an **occlusion guard** that rejects any board sitting across the ego's sightline
to a traffic light / stop / yield sign or junction centre (occlusion-induced failure is a confound, doubly so for the
UQ-defense claim). Verify with `python -m simlingo_eval.attack.bev`; BEVs + counts in `artifacts/bev_a0/`.

### A1: frame corpus (`corpus.py`)
Builds a sampled, traffic-present corpus of grey-board frames with everything the per-frame objective needs.

    PYTHONPATH=$PWD:$HOME/software/carla0915/PythonAPI/carla simlingo/.venv/bin/python \
        -m simlingo_eval.attack.corpus all --pool 011 017 106 108 087 040 124 113 --top 200

- **record** — closed-loop grey-board run per route. The patched agent (`simlingo_local.patch`) saves, per step, the
  real front-camera frame (`SIMLINGO_FRAMES`, so corpus images carry live traffic) and all non-hero actor transforms
  (`SIMLINGO_ACTORS`, for Method 1's `render_carla` to later re-render with traffic), beside `metric_info` + model dumps.
  Pruned to the 4 Hz candidate steps to bound disk.
- **build** — per town, spawn+grey-texture boards and teleport the camera to each 4 Hz candidate to measure board-face
  coverage via a geometry-matched grey/white static mask. Sample for uniform *spatial* coverage: `c_min` floor →
  arc-length sections (`L_sec`) → max-coverage frame per section → cap `N` (stratified per route). The corpus image is
  the real recorded frame; `W_ref` re-forwards it (traffic-aware baseline, consistent with the dumped ego speed/target
  point). Incremental: only routes missing from `candidates.json` are rendered.
- **video** — top-N candidates by coverage → `top_frames.mp4`, H.264/yuv420p so it previews in browsers/IDEs
  (needs `imageio-ffmpeg` in the venv; falls back to cv2 `mp4v` if absent).

Outputs in `artifacts/corpus/`: `manifest.json` (per-frame pose/coverage/n̂/town + paths to image/dump/actors),
`candidates.json` (all candidates + coverage), `W_ref.npz` (reference waypoints + route), `top_frames.mp4`. Knobs in
`config.CORPUS` (`hz`, `c_min`, `L_sec_m`, `N`, `cam`). The heavy per-frame data (frames/dumps/actors) lives under the
untracked submodule `eval_results/attack/corpus/` and is regenerable via `record`.

### A2: per-frame objective (`open_objective.py`)
Dense, deterministic lateral-deviation objective. Lateral deviation is the **signed cross-track distance to the
reference path** `W_ref` (not to the matched waypoint), so a stopped-but-on-course trajectory scores ~0 — robust to the
"just stop" exploit. Per frame the signed cross-tracks sum over the horizon into a net drift `A_lat_i`; the objective
(maximize) is the coverage-weighted mean of **`|A_lat_i|`** (option a): a coherent veer in *either* direction is
rewarded, left/right wobble cancels within the frame, and no global direction is baked in. Scored on `speed_wps` (≈5×
more texture-responsive than the route head, per E(i)). Logged diagnostics: the signed global aggregate (option b;
large only under a *consistent* left/right-of-path bias) and the along-track progress ratio `ρ` (`A_lat` large with
`ρ≈1` ⇒ steering/veer failure = target; `ρ≪1` ⇒ stopping = degenerate). Optional stopping guard `lam·max(0,1−ρ)`
(`config.OPEN.lambda_stop`, start 0). All pure functions on waypoint arrays — renderer-agnostic, identical for both
methods. Validated on the corpus: grey baseline A=0, ρ=1.0; a +1 m coherent shift → A≈9.4; ±1 m wobble → A≈0.06.

### A3: DCT decode (`texture.py`) — pre-existing, verified
`decode(θ)` = zero-pad the `k=16` RGB DCT block (`d=3·16²=768`) → orthonormal IDCT per channel → clip to gamut. Verified:
grey θ=0 → mid-grey with no clipping; `analyze∘synth` round-trips to ~1e-16; `synth` is an exact linear map (1e-16
linearity residual), so it is differentiable for Method 2b. Kept renderer-agnostic so both methods call it identically.

## Method 1 (`method1.py`) — CARLA-in-the-loop SPSA + B3 benchmark
`render_carla` (B1) sets CARLA to a corpus frame (teleport the camera to the recorded pose, respawn the recorded traffic
at its stored transforms, set weather), applies a texture to the boards, and reads one camera frame — no physics step.
B2 is SPSA on θ (d=768): T± = decode(θ±cΔ), render+forward every corpus frame, g = (A+−A−)/(2c)·Δ. `benchmark --iters 1`
times one iteration (B3).

**Corrected B3 result (162-frame corpus, L4).** The benchmark renders **4 arms per frame** — grey twice (a
self-consistent reference `g1 = render_carla(grey)` + an independent `g2`) plus the two SPSA probes — so it reports a
clean signal-vs-noise, not a domain-gap-contaminated number:
- **Signal** `|A+ − A-| = 0.353` vs **render-noise floor** `A(g2,g1) = 0.159` ⇒ **signal-to-noise = 2.2**. The texture's
  effect on the model clears the render non-determinism. (`A+ = 0.726`, `A- = 0.372`; grey-vs-grey self-ref ≈0 by def.)
- The old `A≈7.6` was a **real-frame-reference + empty-road artifact**: with the self-consistent reference the leftover
  `A(grey, real_ref) = 1.50` shows how much domain-gap bias that reference was injecting.
- **Render non-determinism** `det_model_maxdiff = 0.20 m` mean (foliage/TAA; worse on the tree-heavy routes 040/124 than
  the n=5 fidelity's 0.057 m). This is the noise floor; a fixed camera (manual exposure, TAA/bloom/motion-blur off) would
  cut it and raise the SNR further.
- **Cost:** steady-state **4.76 min/iter** (2 probe renders at 381 ms × 2N, 2 forwards at 302 ms × 2N, place 64 s; the
  diagnostic 4-arm run was 14 min wall). One-time boot+setup ~5.5 min.

**Verdict:** Method 1 is *viable in signal terms* (SNR 2.2 > 1) but slow — SPSA needs many iterations, so convergence is
~8–24 h of wall clock. Method 2 (affine composite) removes CARLA from the inner loop (seconds/iter, deterministic by
construction) at the cost of a one-time calibration and an affine approximation of the render.

### Render-fidelity validation + a traffic-reproduction bug (`method1 fidelity`)
Rendering `render_carla(grey)` for several corpus frames and comparing to the real agent frame (`artifacts/render_fidelity.{png,json}`)
exposed a bug: `place()` spawned traffic with `try_spawn_actor` at the exact recorded pose, which fails CARLA's
collision check (the car overlaps the road / nearby actors), so **~10 of every ~11 recorded actors were silently
dropped** — render_carla had near-empty roads. Fix: spawn lifted a few metres to clear the check, then `set_transform`
to the exact pose (teleport skips the check), physics off. After the fix all recorded actors spawn, and the model-output
domain gap vs the real frame drops **2.46 m → 0.43 m** mean max-|Δwp| (the worst outlier, a frame with a lead car, went
−27.9 m → 2.97 m `A_lat`). So the earlier `method1_benchmark.json` (A≈7.6) was an **empty-road artifact and is
superseded**; the benchmark must be re-run with traffic + a self-consistent `W_ref`.

Two further fidelity fixes (no re-record needed, both from existing recordings):
- **Per-route weather.** `render_carla` set weather once per *town*, but the pool's 7 Town12 routes span sun_altitude
  15–90°, fog 2–10, wetness 0–50 (route 017 is dusk/foggy/wet) — so routes rendered under the wrong time-of-day. Weather
  is now applied **per route** in `ensure_boards` from each route's XML keyframe.
- **Ego hood.** The ego vehicle (its dark hood fills the lower frame in the real camera) was absent. The hero pose is
  reconstructed from the camera pose (mount `[-1.5,0,2.0]`, zero relative rotation: `ego_loc = cam_loc − R·mount`) and
  `vehicle.lincoln.mkz_2020` is spawned there (physics off) so the hood matches.

After both, fidelity (n=5) shows hood present + 017 reproduced in dusk/fog, determinism max-|Δwp| **0.13 → 0.057 m** mean
(the large static hood stabilises the output), mean domain gap ~0.5 m. Only minor gap left: vehicle colours default (the
recorded actors' colour attribute isn't captured).
