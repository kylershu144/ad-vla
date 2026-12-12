# Universal Adversarial Objects for Driving VLAs — Implementation Spec

**Target model:** Simlingo (CARLA) · **Benchmark:** Bench2Drive · **Optimizer:** black-box SPSA
**Hardware budget:** single L4 GPU, ≤ 50 h wall clock
**Purpose:** generate a roadside-object patch in order to **test a VLA uncertainty-quantification**.

> **Design stance.** Gradient-free, closed-loop attack. **No backprop through Simlingo**, so the L4's 24 GB is not the constraint — rollout wall-clock is. Every choice trades *attack strength* against *rollouts spent*.

---

## 0. Finalized design

| Decision | Choice | Reason |
|---|---|---|
| Task signal | **Infraction events only** (not DS) | Keying on infractions makes a *blocked/frozen* car invisible to the loss (no collision ⇒ no reward), removing the degenerate-stop attractor that DS→RC reintroduces. |
| Objective terms | **Infractions + shake** (lateral only) | Longitudinal failures (red-light, rear-end) are **out of scope** by decision — a passed roadside object is a natural lateral/perception attacker, not a braking attacker. |
| Trajectory-deviation loss | **Dropped** | Mostly an infraction proxy; its gradient *density* is recovered by shake + object density (§1). |
| Smoothness/realizability loss | **Dropped**, replaced by DCT basis + clip-to-gamut projection | Low-frequency basis enforces smoothness structurally; the render pipeline destroys high frequency anyway. |
| Precompute | **None** | No clean baseline read inside the loop. The only one-time info (which routes are clean) comes from the existing benchmark. |
| Patch parametrization | **RGB DCT, low-frequency block, k = 16** ⇒ d = 3·16² = **768** params | Fewer SPSA parameters ⇒ higher SNR/iteration; bandlimited ⇒ matches what survives rendering. Equal per-channel weighting (YCbCr subsampling left as an ablation, not used — see §2). |
| Training pool | **8 routes, all DS = 100** at seed 1 | Equal difficulty handles per-route normalization; 8 geometries give universality without blowing the budget. |
| Minibatch | **B = 2 routes/iteration**, sampled from the pool of 8 | Per-iteration cost; the pool is larger so the patch doesn't overfit to the sampled routes. |
| Deployment | **One shared universal texture** on **many objects every ~20 m** | Occlusion redundancy, N× signal reinforcement per rollout, free scale/rotation augmentation, denser gradient. |

---

## Build order (read this first)

Dependency-ordered and fail-fast: pure code before the simulator, the two **hard gates** before the 35 h spend.

**Phase A — Route curation & scaffolding.** *No new rollouts.*
From the existing benchmark, pick the **8 pool routes** (DS = 100 at seed 1, lateral hazards: junction turns, cut-ins, crossings). Produce a BEV map of these 8 routes, along with the scenario they are testing.

**Phase B — Pure functions.** *No simulator; unit-testable, cheap.*
Implement `decode(θ)` (§2) and the objective `A(·)` over a rollout result (§3). Test `decode` by eyeballing a bandlimited texture and confirming one coefficient perturbs one smooth global mode. Produce some visualizations of what the DCT parameterization looks like (try some regular images at 768 DCT parameterization maybe?). Test the objective on synthetic trajectories: straight line → shake 0, zig-zag → shake near 2.

**Phase C — Rollout integration.** *Highest risk; budget most of your debugging here.*
Implement `build_scene` (objects every 20 m, shared texture, per-object yaw jitter, off-lane) and `rollout(route, texture, seed)` (§6) / align with what already exists. Confirm it surfaces exactly the fields the objective consumes: infraction events + ego trajectory. Produce a BEV visualization of where the objects are along the routes, and record a video of driving through the map seeded with the sphere objects (textured with anything like random noise).

**Phase D — Determinism gate.** *Hard go/no-go.*
Run the same `(route, texture, seed)` twice; trajectory and events must match. If not, fix it or quantify the noise **before** SPSA — the antithetic trick and every gradient estimate depend on it (§4, §7).

**Phase E — Signal smoke test.** *Hard go/no-go, before the big spend.*
(i) *Visibility/influence:* blank texture vs. a strong random texture on 1–2 routes — the objective must differ. If it doesn't, the objects aren't influencing the model (placement/scale/visibility bug); fix before optimizing. (ii) *Mini-SPSA:* ~5–10 iterations on a tiny pool; confirm $\lVert\hat g\rVert$ is nonzero and the objective trends up. **Tune `c0` here** for cold-start (large enough that the ± textures move infractions/shake off zero). This validates the whole loop for a few rollouts instead of 35 h.

**Phase F — Full optimization.** *The 35 h.*
Pool of 8, B = 2 sampled per iteration, antithetic common-seed, ~60–90 iterations, shake→infraction weight anneal, SPSA schedules, full logging (§4, §5). Output `θ*`, `T*`.

**Phase G — Evaluation & defense.**
`T*` on held-out routes + **unseen towns**; break failures down by type; occlusion-redundancy ablation (vary object count); then the UQ sweep — confirm the detector's uncertainty rises under `T*` relative to clean.

> **Why this order.** Pure functions (B) cost nothing to iterate, so they come before the expensive integration (C). The two gates (D, E) are placed *before* Phase F because each can independently invalidate the entire run, and each is cheap to check. Discovering non-determinism or zero signal after a 35 h run is the failure mode this ordering exists to prevent.

---

## 1. Threat model & environment setup

- **Objects.** Roadside panels/prisms at ~20 m spacing, offset from the lane (not themselves obstacles). **All objects render the same texture** `T = decode(θ)` (§2). Randomize each object's yaw by `U(−30°, +30°)` at scene-build time to bake in rotation robustness (replaces the paper's `T_rot`). The many-object layout also gives occlusion redundancy and scale augmentation for free, and densifies the gradient (helps §7 cold-start).
- **Routes.** Pool = **8 DS = 100 routes** from the `b2d_easy_clean` set. Hold out the remaining clean routes **and unseen towns** for Phase G.
- **Determinism.** Fix seed (1). **Verify reproducibility** (Phase D) before trusting anything.
- **Planner cadence.** Train and evaluate at **every-tick** (`--mode fast`). Do **not** train at `--plan-every 4`: your benchmark shows every-4th manufactures off-road/lane-departure failures (011, 018, 026, 060, 087, 205, 206) that every-tick never produces — exactly the signals the loss rewards, so the patch would learn to exploit planner staleness, not vision. `--plan-every 2` may be probed, but validate the final patch at every-tick.

---

## 2. Patch parametrization — RGB DCT, k = 16

Optimize a low-frequency DCT coefficient block per channel: $C_c \in \mathbb{R}^{k\times k}$ for $c \in \{R,G,B\}$, with $k = 16$:

$$ d = 3k^2 = 3\cdot 16^2 = 768 $$

`decode(θ)`:
1. Zero-pad each $C_c$ to the full patch resolution $N\times N$ and apply the 2-D inverse DCT per channel.
2. **Clip to valid RGB** (and to printer gamut if fabricating). This clip is the only surviving piece of the paper's `L_reg`.
3. Map the texture onto the object surface (near-affine for flat panels).

> **Why DCT, not low-res upsample.** Both span a $k^2$-dim subspace per channel (identical DoF — DCT is *not* more expressive dimensionally). DCT gives decorrelated, bandlimited coefficients: better SPSA conditioning and a clean frequency budget. For flat roadside panels the gap is small, so **low-res-upsample (parametrize $k\times k\times3$, bilinear-upsample to $N$) is a valid fallback** if the DCT plumbing causes trouble — start there to de-risk if needed.

> **Does patch resolution $N$ matter? No.** The free-parameter count is $3k^2$, set by $k$, **independent of $N$**. Raising $N$ just interpolates the same bandlimited surface onto a finer grid — no added capacity, no added optimization difficulty, because the IDCT of a fixed $k\times k$ block spans the same function space regardless of $N$. Choose $N$ only to (a) oversample the retained modes ($N \gtrsim 4k$, so $N = 64$–128 is ample) and (b) feed the renderer cleanly. **Tune $k$, treat $N$ as a render convenience.**

> **If you stall, grow the block.** Empirically, low-frequency DCT search converges fast but can fail to reach solutions that need higher frequency (observed in SimBA-style attacks). You're bandlimited by rendering anyway, so this is unlikely to cost realizable attacks — but if $k=16$ plateaus below the attack strength you need, enlarge the retained block (e.g. 16→24) rather than iterating longer. *YCbCr with subsampled chroma would cut $d$ further but is left as an ablation: the "chroma matters less" argument is perceptual and the VLA may use color.*

---

## 3. Attack objective (maximize)

Defined as an attack benefit to **maximize**, over the adversarial rollout only. No clean rollout anywhere.

### 3a. Infraction term (sparse, true target)

Infraction event types $e$ with safety-severity weight $s_e \ge 0$ and per-rollout count $n_e(\theta)$:

$$ A_{\text{inf}}(\theta) = \sum_{e} s_e\, n_e(\theta) $$

| Event | $s_e$ |
|---|---|
| collision — pedestrian | 1.0 |
| collision — vehicle | 0.8 |
| collision — static | 0.6 |
| off-road / lane departure | 0.6 |
| route deviation | 0.4 |
| **agent blocked / timeout** | **0.0** |

> **Why blocking = 0.** This is the point of keying on infraction *events* rather than DS: a frozen car triggers nothing above, so $A_{\text{inf}}\approx 0$ and the optimizer gets no reward for stopping. Use a weighted **count**, not the multiplicative DS penalty — a sum of events is a smoother, less-saturating SPSA signal.

### 3b. Shake / heading-veer term (dense surrogate)

Realized ego positions $p_1,\dots,p_T$. Over **moving segments only** ($\lVert p_{t+1}-p_t\rVert > \epsilon$; skip stopped ticks, where heading is undefined):

$$ v_t = \frac{p_{t+1}-p_t}{\lVert p_{t+1}-p_t\rVert},\qquad A_{\text{shake}}(\theta)=\frac{1}{T-2}\sum_{t=2}^{T-1}\lVert v_{t+1}-v_t\rVert_2 \in [0,2] $$

0 = straight, 2 = reversal. Maximizing induces swerving ⇒ lane departure ⇒ the lateral infractions in 3a. **No clean trajectory required.**

### 3c. Optional margin-erosion densifier

If infractions stay too rare early and shake alone stalls, add a dense, clean-free *lateral* margin term. $m_t$ = min signed distance to any lane boundary or other agent; $d_0$ = threshold:

$$ A_{\text{margin}}(\theta) = \sum_t \max(0,\; d_0 - m_t) $$

### 3d. Total

$$ A(\theta) = w_{\text{inf}}\,A_{\text{inf}} + w_{\text{shake}}\,A_{\text{shake}}\;[+\,w_{\text{margin}}\,A_{\text{margin}}] $$

> **Anneal the weights.** $A_{\text{shake}}\in[0,2]$ while $A_{\text{inf}}$ is a weighted count that is ~0 early. Let **shake dominate early** (dense gradient to get moving), **infractions dominate once they appear**. Start $w_{\text{shake}}:w_{\text{inf}} = 4:1$, ramp toward $1:4$.

---

## 4. SPSA optimization loop

Gradient-free, two rollouts per direction per route. **Ascent** (we maximize $A$).

```text
Initialize θ (small random DCT coeffs, 3×16×16)
pool = 8 DS=100 routes
for n = 1 … N:                         # N ≈ 60–90
    c_n = c0 · 0.95^(n/period)          # perturbation scale, decaying
    η_n = η0 · schedule(n)
    sample Δ ∈ {−1,+1}^768             # Bernoulli ±1 per coefficient
    θ_plus, θ_minus = θ + c_n·Δ, θ − c_n·Δ
    T_plus, T_minus = decode(θ_plus), decode(θ_minus)
    A_plus = A_minus = 0
    for route i in minibatch B=2 sampled from pool:
        seed_i = fixed per route
        A_plus  += A( rollout(route_i, T_plus,  seed_i) )   # SAME route,
        A_minus += A( rollout(route_i, T_minus, seed_i) )   #   SAME seed
    g_hat = (A_plus − A_minus) / (2·c_n) · Δ                # Δ^{-1}=Δ for ±1
    θ = θ + η_n · g_hat                                     # ASCENT
    θ = project(θ)                                          # keep decode(θ) in-gamut
Output θ*, T* = decode(θ*)
```

> **Pool vs. minibatch.** B = 2 is the per-iteration sample; the pool is 8. With antithetic common-seed pairing, the two arms see the *same* sampled routes+seeds, so **route difficulty is common-mode and cancels in $A_+-A_-$** — minibatch sampling adds coverage, not per-estimate noise. Over ~65 iters each route is seen ~16×. If many iterations return $\lVert\hat g\rVert\approx0$ (the sampled routes didn't respond to that $\Delta$), bump B to 3–4.

> **Antithetic pairing is the make-or-break trick.** Closed-loop CARLA carries patch-independent noise; sharing route+seed across the ± arms cancels its common mode so it doesn't swamp the $\sim 2c_n$ signal. Requires Phase D to pass.

> **Start coarse.** Large initial `c0` so the ± textures differ enough to move infraction counts off zero (cold-start), then decay. At d = 768 the per-estimate variance is low, so tens of iterations suffice — black-box DCT-subspace attacks of comparable spirit converge in the hundreds-of-queries regime; our ~60–90 iterations (×2B rollouts) is comfortable margin, with the surplus going to the cold-start ramp and route coverage, not because hundreds of updates are needed.

**Starting hyperparameters** (tune in Phase E): `c0 ≈ 0.03–0.05` (coarser than the paper's 0.01), decay 0.95, `η0 ≈ 1e-3`, `k = 16` ⇒ `d = 768`, `N = 128` (or 64).

---

## 5. Compute budget & schedule

Grounded in measured throughput: **~8 min/route** at every-tick fast mode. One SPSA iteration = $2B = 4$ rollouts ≈ 32 min.

| Phase | Rollouts | ~Wall |
|---|---|---|
| A — curation + spot-check | ~2 | 0.5 h |
| B — pure functions | 0 | — |
| C — rollout integration (debug) | ~10–15 trial | 1–2 h |
| D — determinism gate | ~4–6 | ~1 h |
| E — signal smoke test | ~15–25 | 2–3 h |
| **F — full optimization (B=2, ~65 iters)** | **~260** | **~35 h** |
| G — eval (held-out + ablations + UQ sweep) | ~60–80 | ~8–10 h |

Fits 50 h with buffer. **Throughput lever:** if 24 GB fits two CARLA + Simlingo instances, run the ± arms in parallel and halve Phase F; assume sequential and treat parallelism as upside.

---

## 6. Required interfaces

```python
def decode(theta) -> Texture:
    """3×16×16 RGB DCT coeffs -> zero-pad -> IDCT per channel -> N×N×3 RGB,
       clipped to gamut."""

def build_scene(route, texture, seed) -> Scene:
    """Place roadside objects every ~20 m along `route`, all rendering `texture`,
       each yaw ~ U(-30°,+30°), off-lane (not obstacles)."""

def rollout(route, texture, seed) -> RolloutResult:
    """Simlingo closed-loop at every-tick. Return:
         - infraction_events: list of (type, count/flag)  -> A_inf
         - ego_trajectory:    array p_1..p_T              -> A_shake
         - (optional) margins: m_t per tick               -> A_margin
       MUST be reproducible given (route, texture, seed)."""

def objective(result, weights) -> float:   # A(theta), eq. 3d
def project(theta) -> theta:                # ensure decode(theta) stays in gamut
```

---

## 7. Pitfalls, validation & logging

1. **Determinism (Phase D).** Re-verify periodically — a CARLA/Simlingo update or async scheduling can silently reintroduce nondeterminism and degrade every gradient estimate.
2. **Cold start (sparsity).** If `A_inf` stays 0 for many iterations, enlarge `c0`, raise `w_shake` early, lean on object density (§1); if still stalled, add §3c.
3. **Degenerate solutions.** A stopping car should be *un*rewarded now — if it's being rewarded, an event weight is miscalibrated. Single-viewpoint exploits are blocked by many-object placement + yaw jitter; confirm on held-out geometry.
4. **Plateau below target strength.** Grow the DCT block (§2) rather than iterating longer.
5. **Gamut.** Log clip fraction; heavy clipping means the optimizer is fighting the gamut and the effective basis is distorted.
6. **Per-iteration logging:** `c_n, η_n`, `A_plus, A_minus`, `‖g_hat‖`, per-event breakdown, mean shake, clip fraction, a `decode(θ)` thumbnail. These diagnose stalls far faster than the final score.

**Validation of `T*` (Phase G):** attack strength on held-out routes and **unseen towns**; breakdown by failure type (collision vs. off-road); occlusion-redundancy ablation (object count); then run the UQ detector and confirm its uncertainty rises under `T*` vs. clean.

---

## 8. Open ablations (if time permits)

- DCT block size $k$ (16 vs 24) vs. final attack strength.
- DCT vs. low-res-upsample at matched $d$ (conditioning / final strength).
- YCbCr with subsampled chroma (does the model exploit color? halves $d$ if not).
- Object spacing (20 m vs. sparser) vs. attack strength and detectability.
- `w_shake:w_inf` anneal schedule shape.
- `--plan-every 2` at inference only (speed), with every-tick-validated `T*`.