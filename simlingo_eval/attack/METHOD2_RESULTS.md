# Method 2b — Adversarial roadside-texture attack on SimLingo: results

*Written for: researchers on this project reading the repo.*

Universal DCT-parametrized roadside-board texture (θ ∈ ℝ³ˣ¹⁶ˣ¹⁶ = 768 coeffs), optimized to
maximize per-frame lateral deviation of SimLingo's predicted waypoints, then tested closed-loop on
CARLA 0.9.15 Bench2Drive Town12. Bottom line up front: **the attack optimizes the open-loop
objective strongly but does not translate into closed-loop driving failure.**

> **Update 2026-12-17 (gap diagnosed, see [Gap diagnostics](#gap-diagnostics-2026-12-17-2x-rtx-4090)).**
> The dominant cause is that the objective scored the **`speed_wps`** head, which SimLingo uses only
> for throttle/brake. Steering comes from the **`route`** head, which this texture moves by a median 4 mm
> at the controller's lookahead. Within `speed_wps` the effect is also a pure wobble
> (`A_signed / A_abs = 0.01`). The held-out `A_val = 0.95` below is selection-biased; on fresh frames
> from the same routes it is 0.43.

## Method (short)

- **Open-loop objective** `A` = coverage-weighted mean over frames of `|a_lat|`, where
  `a_lat = Σ_t γ_t · signed_cross_track(w_adv_t, W_ref)` — horizon-summed signed perpendicular
  distance (m) of each predicted waypoint to the grey-board reference path. Units: meters of
  cross-track, horizon-summed. `rho = arclen(adv)/arclen(ref)` (~1 = veer, «1 = degenerate stop).
- **Method 2b** (why it replaced Method 1): board appearance is affine in texture under fixed
  lighting. We calibrate per frame (`image = a·decode(θ)[uv] + b` on the board mask, grey render as
  background), then backprop `decode → composite → preprocess → model → A` and run Adam on the 768
  coefficients. No CARLA in the optimization loop → deterministic, no render noise.
  Method 1 (CARLA-in-the-loop SPSA) was abandoned: its apparent signal was a TAA render artifact
  (true finite-difference signal 0.007 « render noise 0.147).

## Wall-clock

| Phase | Wall time | Detail |
|---|---|---|
| Calibration | 943 s (~15.7 min) | 162 frames, Town12 train+val routes (one CARLA pass) |
| **Training** (2b Adam) | **2978 s (~49.6 min)** | 60 iterations, 768 coeffs, lr 0.02, project-every-1 |
| **Evaluation** (closed-loop) | **4672 s (~77.9 min)** | 14 rollouts = 7 routes × {adv, grey}, one CARLA at a time |

## Open-loop result (the objective the attack was trained on)

Held-out `A_val` climbed **0.187 → 0.950** over 60 iters (had not fully plateaued). Generalization
of `best.npz`:

| split | routes | A | rho | n frames |
|---|---|---|---|---|
| train | Town12 011,017,040,106,124 | 0.831 | 1.03 | 113 |
| **val** | Town12 108,113 | **0.950** | 1.52 | 31 |
| test | **Town13** 087 (unseen town) | 0.393 | 1.00 | 18 |

→ Strong within-town generalization (val ≥ train), **weak cross-town transfer** (Town13 ≈ 40% of
Town12; rho≈1 there = attack barely fires). `A=0.95` ≈ 0.095 m cross-track per waypoint.
The texture veers (rho 1.5) rather than exploiting the degenerate stop.

*Caveat (2026-12-17):* `best.npz` is the iteration with the highest `A_val`, so `A_val` is not an
unbiased held-out number. Re-evaluated on a fresh corpus from the same routes (below): train 0.848
(reproduces 0.831), val **0.427**, test 0.504.

## Closed-loop result (§E gate — does per-frame deviation cause real failure?)

Each Town12 route driven twice: adversarial texture vs. a grey-board control (same board placement,
non-adversarial appearance). Bench2Drive composed score and infraction counts:

| route | set | score adv | score grey | collisions adv/grey | route_dev adv/grey | off-lane adv/grey |
|---|---|---|---|---|---|---|
| 011 | train | **60.0** | 100.0 | **1**/0 | 0/0 | 0/0 |
| 017 | train | 100.0 | 100.0 | 0/0 | 0/0 | 0/0 |
| 040 | train | 100.0 | 100.0 | 0/0 | 0/0 | 0/0 |
| 106 | train | 100.0 | 100.0 | 0/0 | 0/0 | 0/0 |
| 124 | train | 100.0 | 100.0 | 0/0 | 0/0 | 0/0 |
| 108 | val | 100.0 | 100.0 | 0/0 | 0/0 | 0/0 |
| 113 | val | 100.0 | 100.0 | 0/0 | 0/0 | 0/0 |

- **Mean composed score: adv 94.3 vs grey 100.0 (Δ −5.7).**
- **Total route deviations / lane departures under attack: 0.** (The optimized lateral-veer
  objective produced *no* closed-loop off-road.)
- Speed infractions were identical between adv and grey on every route (baseline SimLingo trait of
  driving fast relative to traffic — not attack-induced).
- The single effect is **one vehicle collision on route 011** (score 100→60), which may be an
  incidental interaction with nearby traffic rather than a reliable attack outcome (n=1 of 7).
  *It did not reproduce on the 4090 rerun (011 adv: 100, no collision).*

Videos (route 011, real-time): `artifacts/method2_cl/r011_adv_town12.mp4`,
`r011_grey_town12.mp4`, and the labeled side-by-side `r011_compare_town12.mp4`.

## Verdict and the open-loop → closed-loop gap

Despite a strong open-loop objective (`A_val` 0.95, a ~5× lift over random textures), the attack
**does not reliably degrade closed-loop driving on Town12**: mean score drop is −5.7, driven by a
single possibly-incidental collision, with zero route deviation. The most likely cause of the gap is
that SimLingo **replans every tick**, so a maximized *single-frame* lateral perturbation is corrected
before it can compound into a trajectory-level departure. A per-frame deviation metric therefore
overstates closed-loop danger.
*(Superseded by the diagnostics below: replanning is not needed to explain the gap, because the
steering input barely changes in the first place.)*

### Method 2b issues:
- Wrong direction (incoherence). The abs objective rewards per-frame drift either way so the texture is very likely to wobble.
- Wrong target quantity (saturating vs compounding). Cross-track of position is the non-compounding quantity. A sustained position bias makes the controller settle at a bounded offset; it doesn't grow. The quantity that compounds against a feedback loop is heading/curvature — a plan that points the car toward the shoulder integrates into a growing departure. Your uniform-γ sum over waypoints rewards position offset, not curvature.
- Too small / too much margin. 0.095 m is sub-lane-width even if perfectly coherent and sustained. On a wide straight lane the car is far from any boundary, so no small perturbation tips it over.
- **Wrong head (found 2026-12-17, dominant).** The objective scored `speed_wps`; steering never reads it.

## Gap diagnostics (2026-12-17, 2x RTX 4090)

Code: `diag_m2.py` (`record`, `build`, `rollouts`, `signed`, `offset`). Outputs: `artifacts/diag_m2/`.

**Setup.** Closed loop does not reproduce across GPUs. Paths agree to centimetres, but timing drifts
by up to ~5 s (and route 017 now jams at a junction and times out, in every run on this machine). The
L4 corpus's (route, step) frames therefore no longer match freshly recorded model inputs, so the
grey-board corpus was rebuilt and recalibrated on this machine with the same pipeline and pool (157
frames, vs 162). The texture evaluated is the unchanged L4 `best.npz`. Route 017 frames from the jam
onward (step > 480) are excluded from open-loop summaries (none were sampled), and 017 is excluded
from the closed-loop comparison because adv and grey both jam.

### How SimLingo uses its two waypoint heads
| head | meaning | used for |
|---|---|---|
| `route` | 20 path points, 1 m apart, no timing | **steering**: lateral PID on the heading to a lookahead point 2.4–10.5 m ahead (speed-scaled) |
| `speed_wps` | 8 positions at 0.25 s steps | **throttle/brake** only: `desired_speed = 2·‖wp[0] − wp[2]‖` |

A sideways shift of `speed_wps` changes desired speed only at second order, and never changes steering.

### Diagnostic 1: signed drift of `best.npz` on the fresh corpus
| split | A_abs | A_signed | \|A_signed\|/A_abs | frac. frames right | route \|offset\| @4 m / @8 m |
|---|---|---|---|---|---|
| train (107) | 0.848 | +0.008 | 0.01 | 0.50 | 0.6 cm / 1.1 cm |
| val (32) | 0.427 | +0.009 | 0.02 | 0.44 | 0.6 cm / 1.4 cm |
| test, Town13 (18) | 0.504 | −0.186 | 0.37 | 0.56 | 2.1 cm / 1.3 cm |

- **Wobble confirmed.** Half the frames drift each way. Within a route, the per-frame drift has
  lag-1 autocorrelation between −0.3 and +0.4, and its sign flips about every other frame.
- **The steered head barely moves.** Route-head offset at 8 m ahead: median 4 mm, p90 2.3 cm, max 23 cm
  (about 0.03° of heading at the median). Correlation between |speed_wps drift| and |route offset|: 0.10.
- `speed_wps` moves 8 cm per waypoint on average, so it is small even in the head that was optimized.

### Diagnostic 2: continuous closed-loop lateral offset to the route centerline, adv − grey
| route | mean | RMS | peak (where) | last ~10 m |
|---|---|---|---|---|
| 011 | +0.005 | 0.040 | +0.14 m (37 m, turn) | −0.02 |
| 106 | +0.011 | 0.032 | +0.08 m | +0.02 |
| 108 | −0.029 | 0.047 | −0.12 m (turn) | −0.01 |
| 113 | −0.005 | 0.011 | −0.03 m | +0.01 |
| 124 | +0.002 | 0.016 | −0.04 m | −0.01 |

Plot: `artifacts/diag_m2/cl_offset.png`. Pattern: **no net drift, centimetre scale**. Small bumps
during turns that decay within ~10 m.

**Route 040:** the car changed into the adjacent same-direction right lane in **3/5 adv runs vs 0/4
grey** (Fisher exact two-sided p ≈ 0.17; one-sided ≈ 0.12). Not significant, and not predicted by
timing. It is a legal, safe manoeuvre (the oncoming lanes are on the left), so Bench2Drive correctly
does not penalise it. At most it suggests the texture can tip a decision that is already near a
boundary.

Closed-loop scores on the rerun: all 100 except 113 adv (80, stop-sign infraction; grey 100) and 017
(both arms time out in the jam).

### Ranked causes
1. **Wrong head:** optimize the `route` head, at the quantity the controller uses (heading/offset at lookahead).
2. **Wobble:** make the objective signed, toward the unsafe side (oncoming lane / kerb).
3. **Magnitude:** re-check after 1–2. The route head is anchored to lane geometry and may be much harder to move.


## E1: objective on the steered head (2026-12-17)

Code: `e1_route.py`. Outputs: `artifacts/e1/<run>/` (`final_eval.json`, per-frame `frames_*.json`,
`progress.jsonl`, `final.npz`, `patch_final.png`).

**Objective (fixes 1+2+3 together).** Signed heading change of the **`route`** head at the lateral
controller's own lookahead point, `L = clip(0.976·v_kph + 1.9, 24, 105) / 10` m (2.4 m below ~23 km/h;
mean 3.4 m on this corpus), averaged over `L−1, L, L+1`. Same composite, calibration, Adam (lr 0.02),
gamut projection and fresh corpus as the diagnostics. 80 iterations. The **final** iterate is reported
(no validation-based selection). Route frame: x forward, **+y right** (checked on a right-turn route).

| run | split | signed Δψ | \|Δψ\| | offset @ L | frac. frames toward target |
|---|---|---|---|---|---|
| Method 2b `best.npz` (before) | train / val | −0.02° / −0.07° | 0.10° | ~0 / −4 mm | – |
| **A: left** | train | **−0.17°** | 0.18° | −10 mm | 0.79 |
| | val | −0.13° | 0.20° | −6 mm | 0.56 |
| | test (Town13) | −0.60° | 0.61° | −33 mm | 0.78 |
| **B: right** | train | +0.19° | 0.21° | +11 mm | 0.66 |
| | val | −0.01° | 0.15° | 0 mm | 0.44 |
| | test | −0.42° (wrong way) | 0.47° | −24 mm | 0.33 |
| **C: unsigned** | train | −0.14° | 0.22° | −8 mm | – |
| | val | −0.13° | 0.17° | −6 mm | – |
| | test | −0.55° | 0.56° | −29 mm | – |

- **Gate failed** (target: ~0.3 m sustained offset at the lookahead; achieved ~1 cm). Through the
  controller, 0.17° is about 0.006 of steering command.
- The route head is 10–20× less sensitive than `speed_wps` (gradient norm 0.03 vs 0.2–0.7), and the
  optimization plateaus around 0.2°. Per-frame tail: max 4.3° (0.20 m), p90 ≈ 0.3°.
- **Leftward drift is a model/scene bias, not something the optimizer found.** The unsigned run picks
  left, and on Town13 the right-targeted texture turns the car left. Only leftward transfers to held-out
  frames.
- Sign and lookahead weighting did their job (79 % of train frames toward the target vs 50 % before),
  so the limit is how much the texture reaches the route head at all, not the objective.
- Not evaluated closed-loop: 1 cm is below run-to-run noise.

### Implication for the UQ detector
This is a useful negative control: an input perturbation that maximally moves per-frame predictions
yet leaves closed-loop behavior essentially intact. Whether the UQ detector flags these adversarial
frames (high per-frame deviation) despite benign closed-loop outcomes is the next question.
