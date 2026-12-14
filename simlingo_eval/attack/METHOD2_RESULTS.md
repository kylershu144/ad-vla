# Method 2b — Adversarial roadside-texture attack on SimLingo: results

*Written for: researchers on this project reading the repo.*

Universal DCT-parametrized roadside-board texture (θ ∈ ℝ³ˣ¹⁶ˣ¹⁶ = 768 coeffs), optimized to
maximize per-frame lateral deviation of SimLingo's predicted waypoints, then tested closed-loop on
CARLA 0.9.15 Bench2Drive Town12. Bottom line up front: **the attack optimizes the open-loop
objective strongly but does not translate into closed-loop driving failure.**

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

Videos (route 011, real-time): `artifacts/method2_cl/r011_adv_town12.mp4`,
`r011_grey_town12.mp4`, and the labeled side-by-side `r011_compare_town12.mp4`.

## Verdict and the open-loop → closed-loop gap

Despite a strong open-loop objective (`A_val` 0.95, a ~5× lift over random textures), the attack
**does not reliably degrade closed-loop driving on Town12**: mean score drop is −5.7, driven by a
single possibly-incidental collision, with zero route deviation. The most likely cause of the gap is
that SimLingo **replans every tick**, so a maximized *single-frame* lateral perturbation is corrected
before it can compound into a trajectory-level departure. A per-frame deviation metric therefore
overstates closed-loop danger.

### What would make the attack closed-loop-effective (not yet done)
- **Multi-frame / sequential objective** that rewards *compounding* deviation across consecutive
  replans, not independent per-frame veer.
- **Coherent signed (n̂-directional) objective** instead of `|a_lat|` — `|a_lat|` rewards incoherent
  mixed-direction deviation and has zero gradient exactly at the grey reference (needs random init).
- **Multi-town training** to fix the weak cross-town transfer (Town13 ≈ 40% of Town12).

### Implication for the UQ detector
This is a useful negative control: an input perturbation that maximally moves per-frame predictions
yet leaves closed-loop behavior essentially intact. Whether the UQ detector flags these adversarial
frames (high per-frame deviation) despite benign closed-loop outcomes is the next question.
