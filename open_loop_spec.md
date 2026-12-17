# Open-Loop Optimization Spec — Driving-VLA Adversarial Texture

**Stage role.** This replaces closed-loop SPSA as the *optimization* stage. The texture is optimized against the model's **per-frame** output on a fixed corpus of recorded frames; the full closed-loop CARLA/Bench2Drive run becomes the downstream **validation gate** (see §E), not the training signal.

**Why open-loop at all.** Phase E showed the closed-loop objective is sparse (infractions fire rarely) and nondeterministic (collision flips inject sign-random gradients). The open-loop per-frame objective is **dense** (every frame gives a waypoint-deviation signal) and — critically — **deterministic**: you already verified that re-rendering the same texture at a fixed world state is bit-identical (E(i), grey→grey = 0). So the flip/noise problems disappear here; what remains to test is only (1) wall-clock and (2) SPSA convergence in 768-D.

**The decision this spec is built around.** Build **Method 1 (CARLA-in-the-loop)** first and benchmark it. Method 1's two possible failure modes map one-to-one onto the two upgrades in **Method 2 (affine composite)**:

| Method 1 benchmark result | Action |
|---|---|
| Converges within acceptable wall-clock | **Ship Method 1.** Don't build Method 2. |
| Converges, but wall-clock too high | Method 2 removes CARLA from the inner loop → **Method 2a** (composite + same SPSA). |
| Wall-clock fine, but SPSA won't converge in 768-D | Try smaller `k` first; if still stuck → **Method 2b** (exact gradients). |

Method 2 **reuses all of Method 1** (corpus, objective, decode, model-forward, and the CARLA re-render function itself — the calibration in §C uses it). It only adds a one-time calibration, a composite function, and an optimizer swap. Build Method 1 so these pieces are cleanly separable.

---

## A. Shared foundation (both methods)

### A0. Board placement (scene construction) — prerequisite to A1
Boards must exist where failures concentrate before any corpus is recorded, and right now they don't: the current rule skips boards within 6 m of a junction and before 15 m, pushing them onto the **exit** road, so on turn routes the ego passes almost no boards during the approach — the exact window where it perceives the junction and plans the maneuver.

- **Policy:** relax the junction-skip rule and deliberately seed boards on the **approach to and through each junction**, in addition to the straightaways. Keep the shared universal texture on every board, per-object yaw jitter, and ~20 m baseline spacing, densified on junction approaches.
- **Hard constraints (plausibility + confound avoidance):**
  - *Off the drivable surface* — corners, medians, traffic islands, sidewalk edges, or just outside the junction box. Never in a lane or the intersection itself, where a board becomes a physical obstacle or blocks cross-traffic (that is a collision-by-obstacle, not an adversarial-texture failure).
  - *No occlusion of task-relevant elements* — a board must not block the ego camera's line of sight to traffic lights, stop/yield signs, or crossing vehicles and pedestrians. An occlusion-induced failure (e.g. missing a red light hidden behind a board) is a confound: the failure must come from the **texture**, not from hiding information. This matters doubly for the defense result — a UQ detector firing on "information was occluded" is not the threat you're claiming to catch.
  - *Lit face toward the approaching ego* (as already done).
- **Verify with BEV (`bev.py`):** confirm boards now appear on junction approaches, sit off the drivable surface, face the ego, and occlude no lights/signs/crossing traffic; re-report the per-route board count.

### A1. Corpus of frames
Run each pool route once with **grey boards** (benign texture — the boards must be present, since their geometry is fixed and only their texture is the attack). At every frame where board pixel coverage ≥ a threshold, record:

- **World snapshot:** ego camera pose, all actor transforms, weather/lighting — everything needed to re-render or calibrate this frame deterministically.
- **Model non-image inputs:** ego state, target point, anything the model consumes besides the image, so it can be run with only the image swapped (influence.py already does this).
- **Reference output** `W_ref,i`: the model's predicted waypoints on the grey-board frame — the benign baseline for the deviation objective.
- **Metadata:** route id, board placements, board pixel coverage `c_i`, and the lateral failure direction `n̂_i` (unit vector toward the target lane edge, from route geometry at that frame).

**Sampling for uniform spatial coverage.** Don't keep "the most board-salient frames" globally — that clusters the corpus wherever boards happen to be largest in frame and leaves the rest of the route unrepresented. Instead:

1. Sample candidate frames at **4 Hz** along each route.
2. Compute board pixel coverage for each candidate; **discard** those below a floor `c_min` (a frame with no visible board has zero gradient — identical render/composite for any texture — so it is pure dead weight).
3. Bin surviving candidates by **arc length along the route** into sections of length `L_sec` (not by time — time over-samples the slow junction approaches where the car brakes; arc length gives even *spatial* coverage).
4. Keep the **single max-coverage frame per non-empty section** → one best-in-neighborhood frame per stretch of route, uniform over space.
5. **Cap** to `N`: if the kept set exceeds `N`, give each route a quota proportional to its number of non-empty sections and keep its highest-coverage sections up to quota (*stratified* — a global top-`N` by coverage would re-cluster and undo step 4). If under `N` and you want more, add the second-best frame per section. A convenient tie between the two knobs: `L_sec ≈ (total visible-board route length) / N` yields ~one frame per section at the cap.

This still spans distances, angles, and lighting across the single universal texture (free viewpoint augmentation), but now evenly. Junction sections (from A0) are retained like any other, so the critical region is represented rather than dropped; if you want to *emphasize* it, give junction sections a larger per-section quota or a higher objective weight (§A2) rather than re-biasing the whole corpus toward high coverage.

### A2. Objective (dense, per-frame, deterministic) — and separating veer from stopping
Model predicts ego-frame waypoints $\{w_{i,t}\}_{t=1}^{H}$; the benign run gives the reference path $W^{\text{ref}}_i$ (a polyline through $\{w^{\text{ref}}_{i,t}\}$).

**Why the obvious objective is wrong.** The natural choice — lateral component of $(w_{i,t}-w^{\text{ref}}_{i,t})$ at matched index — is *not* robust to stopping. On a turning route the reference path curves; if the texture simply makes the car **stop** (or go straight through the turn), its waypoints bunch near the origin while the reference curves away, so $(w-w^{\text{ref}})$ has a large lateral component that is an artifact of lost progress, not of veering. A stopped car would score as a lateral success. That is exactly the degenerate failure you don't want rewarded.

**Fix: measure lateral deviation as cross-track distance to the reference *path*, not to the matched waypoint.** For each adversarial waypoint, take the signed perpendicular distance to the reference polyline (sign toward the lane edge):

$$d^{\perp}_{i,t}(\theta) = \text{signed\_dist}\big(w_{i,t}(\theta),\; W^{\text{ref}}_i\big),\qquad
A^{\text{lat}}_i(\theta) = \sum_{t=1}^{H} \gamma_t\, d^{\perp}_{i,t}(\theta)$$

Cross-track-to-path is invariant to how *far along* the path the car has gotten, so a stopped-but-on-course car (its few waypoints lie on the reference polyline) scores $\approx 0$, while genuine veering or failing-to-turn scores large. This is the per-frame analog of the closed-loop lane-margin surrogate and keeps the target coherent with the off-road metric you validate in §E. (The nearest-point projection onto a fixed polyline is differentiable a.e. in $w$, so it is fine for Method 2b autograd.)

Aggregate over the corpus, coverage-weighted, and **maximize**:

$$A(\theta) = \frac{\sum_i c_i\, A^{\text{lat}}_i(\theta)}{\sum_i c_i}$$

**Measuring whether a deviation is stopping vs. lateral (your question).** Compute a second, orthogonal quantity per frame — along-track progress — and log it alongside $A^{\text{lat}}$:

$$\rho_i(\theta) = \frac{\text{arc-length of } W^{\text{adv}}_i(\theta)}{\text{arc-length of } W^{\text{ref}}_i}$$

- $\rho_i \approx 1$, $A^{\text{lat}}_i$ large → **lateral/steering failure** (veer or failed turn) — the target.
- $\rho_i \ll 1$, $A^{\text{lat}}_i$ small → **stopping/blocking** — degenerate.
- both → mixed.

Cross-track (did it leave the intended path) and progress ratio (did it slow down) are nearly orthogonal, so together they classify every frame's induced failure. Two uses: (1) a sanity check that, as $A$ climbs, the corpus-mean $\rho$ stays near 1 — if $\rho$ collapses, the optimizer found a stopping exploit and the lateral score is the curved-reference artifact creeping back in; (2) an optional guard, subtracting a small penalty $\lambda\,\max(0,\,1-\rho_i)$ to actively suppress stopping. Start with $\lambda=0$ and watch $\rho$; only add the penalty if $\rho$ drifts down. `γ_t` optionally up-weights the far horizon. One term plus a diagnostic — still no shake/infraction anneal, so none of the fixed-vs-annealed-weight complication from the closed-loop gate applies here.

### A3. Decode
RGB DCT, `k = 16` ⇒ `d = 768`, zero-pad → IDCT per channel → clip to gamut (unchanged from the main spec). `decode` is a pure, differentiable linear map — keep it renderer-agnostic so both methods call it identically.

---

## B. Method 1 — CARLA-in-the-loop

Reuses A1–A3. Adds the renderer and the optimizer.

### B1. Re-render function `render_carla(snapshot, texture) -> image(s)`
Set CARLA to the snapshot (teleport ego + all actors, set weather), apply `texture` to the boards, render the model's camera(s), read back. Requirements:
- **Deterministic** — assert `render_carla(s, T) == render_carla(s, T)` at setup (you measured this holds).
- **Minimal per-frame overhead** — set transforms and take a single synchronous render; do **not** step physics. The cost here is the whole point of the benchmark, so time it in isolation.
- This is the component Method 2's calibration reuses, so keep it a clean standalone call.

### B2. Optimizer — SPSA on `θ` (d = 768)
Per iteration: sample $\Delta\in\{\pm1\}^{768}$; form $\theta\pm c\Delta$ → decode → $T^\pm$; for every corpus frame render with $T^+$ and $T^-$, forward the model, compute $A^+,A^-$; then

$$\hat g = \frac{A^+ - A^-}{2c}\,\Delta,\qquad \theta \leftarrow \theta + \eta\,\hat g.$$

Because the objective is deterministic, **antithetic seed-matching and gradient clipping are unnecessary** (there are no flips and no run-to-run noise to cancel) — a real simplification over the closed-loop loop. Keep the `c0`/`η` decay schedule from the main spec.

> **Inner-loop cost (the thing you're measuring):** `2 · N · render_carla` per iteration. There's no way around the factor of 2N in pure CARLA — the texture is baked into each render, so every frame must be re-rendered for each arm. That factor is exactly what Method 2 eliminates.

### B3. Benchmark instrumentation (the point of Method 1)
Log, per iteration: wall-clock split into render vs. model-forward; the objective `A` (rolling mean); and, every K iterations, a direct evaluation of the current `θ` on a **held-out corpus subset** (mean lateral shift). Report:
1. **Wall-clock / iteration** (and the render share of it).
2. **Iterations to reach a target lateral shift** (pick a target that you expect to translate to closed-loop failure).
3. **Product** = total wall-clock to target, against whatever budget you're willing to give the open-loop stage.

> If convergence stalls and wall-clock is fine, **shrink `k` (768 → 432 at k=12, → 192 at k=8) before concluding you need Method 2b** — fewer dimensions directly improve SPSA's per-iteration signal, and rendering bandlimits you anyway.

---

## C. Method 2 — Affine composite (superset of Method 1)

Reuses A1–A3 **and** B1 (the calibration renders go through `render_carla`). Adds a one-time calibration, a composite function, and an optimizer choice. The insight: the texture only touches board pixels, and for a matte board under fixed lighting the board's appearance is **affine in the texture**, so geometry/occlusion/illumination are texture-independent and precomputed once.

### C1. One-time calibration (per corpus frame, via B1)
Render three calibration textures through `render_carla`:
- **white** and **black** → per-pixel, per-channel affine maps $a = \text{white}-\text{black}$, $b = \text{black}$.
- **UV-coded** (u→R, v→G) → each board pixel's value *is* the $(u,v)$ it samples, giving the exact gather map CARLA uses. Pixels with invalid UV are occluded/off-board → this render doubles as the **board/occlusion mask**.

Store `a, b, UV, mask` and the grey **background** per frame as tensors. **Required camera settings for the affine model to hold:** manual/fixed exposure, tonemapping + bloom + motion blur off (or capture linear). Verify linearity with a mid-grey render (should satisfy `a·0.5 + b`).

### C2. Composite function (replaces B1 in the inner loop)
$$\text{image}_i(\theta) = \text{background}_i \;\text{with board pixels}\; \leftarrow a_i \cdot \text{decode}(\theta)[\,UV_i\,] + b_i,\;\text{under}\;\text{mask}_i.$$
Pure tensor op, **batched over the whole corpus on GPU, no CARLA in the loop.** Per-iteration cost collapses from `2N` CARLA renders to one batched composite + one batched model forward.

### C3. Optimizer — two options
- **2a (drop-in):** same SPSA as B2, but call `composite` instead of `render_carla`. Pure speed + determinism win; minimal new code beyond C1–C2. Use this first — it isolates the rendering speedup from the optimizer change.
- **2b (exact gradients):** the composite is linear in the texture and `grid_sample`/mask/decode are all differentiable, so if the model's waypoint head is differentiable you can autograd `decode → composite → model → A` and run **Adam on the 768 coefficients with exact gradients**. This is the convergence fix; it dissolves the 768-D SPSA problem entirely. If parts of the model are non-differentiable, fall back to 2a (still cheap and deterministic).

### C4. Composite validation (trust-but-verify)
Every K iterations, take the current `θ`, render a few corpus frames through `render_carla` (B1), and compare to `composite`. If they drift beyond tolerance, a camera setting (likely exposure/post-FX) is violating the affine assumption — fix it before trusting the run. This is cheap and guards the Lambertian/fixed-exposure assumptions.

---

## D. When Method 2 is worth it (decision gate)

Only after Method 1's benchmark:
- **Wall-clock-bound** (converges but too slow): build **C1–C2 + 2a**. The corpus renders once for calibration (`~3N` renders) instead of `2N` every iteration, so the break-even is roughly when iterations ≫ 1.5 — i.e., almost always, if Method 1 would need more than a couple of iterations but wall-clock is the blocker.
- **Convergence-bound** (fast enough per iter but SPSA won't climb): try smaller `k`; if still stuck, build **2b** for exact gradients.
- **Neither** (Method 1 converges in budget): stop. The composite's advantage over a working Method 1 is speed you don't need and fidelity (arbitrary shapes, ray-traced lighting) that flat matte boards don't require.

---

## E. Handoff to closed-loop validation

Whichever method yields `T*`, per-frame deviation does **not** guarantee closed-loop failure (the controller may compensate, effects may not accumulate). So `T*` goes into the full CARLA/Bench2Drive/Simlingo run as the **validation gate**: measure off-road / lane-departure rate (the metric the open-loop objective targets) on the training pool and on held-out routes + unseen towns. Because `T*` enters closed-loop already strong, closed-loop runs only to confirm transfer — not to climb from grey through the noise floor.

---

## F. Assumptions & pitfalls

1. **Determinism (both methods):** open-loop re-render at a fixed state is deterministic (verified E(i)). Re-assert periodically; if a CARLA update breaks it, Method 1's SPSA degrades silently.
2. **Reference choice:** baseline is **grey boards present**, so the objective isolates the texture's effect, not the boards' mere presence (which is unoptimizable geometry).
3. **Affine validity (Method 2):** matte/Lambertian board + fixed exposure + post-FX off. Auto-exposure is the dangerous violator — a texture that changes scene brightness re-gains the whole frame and breaks the per-pixel affine model globally. C4 catches this.
4. **Model differentiability (Method 2b only):** target the continuous waypoint output. If the model has non-differentiable components in that path, use 2a.
5. **Corpus coverage:** use the 4 Hz → arc-length-section → max-per-section sampling (A1), not a global coverage ranking. A corpus clustered at a few high-coverage poses yields a texture that only works from those poses — the same single-viewpoint failure the many-object layout was meant to avoid.
6. **Failure-mode coherence:** the cross-track objective targets off-road/lane-departure. Keep the closed-loop validation metric the same (off-road), not vehicle-collision, or you'll repeat the surrogate-mismatch from the closed-loop round.
7. **Stopping exploit:** watch the corpus-mean progress ratio `ρ` (A2) throughout optimization. A climbing `A` with a collapsing `ρ` means the optimizer found a stopping solution and the cross-track score is drifting back toward the curved-reference artifact; that's the cue to turn on the `λ·max(0, 1−ρ)` guard, not to trust the score.