"""A2 (open_loop_spec §A2): the dense, per-frame, deterministic open-loop objective + diagnostics.

Lateral deviation is measured as the signed cross-track distance of each adversarial waypoint to the REFERENCE PATH
(the benign W_ref polyline), NOT to the matched reference waypoint. Cross-track-to-path is invariant to how far along
the path the car has progressed, so a stopped-but-on-course trajectory (its few waypoints still lie on W_ref) scores
~0, while genuine veering / failing-to-turn scores large -- this is what makes the objective robust to the degenerate
"just stop" exploit.

Per frame, the signed cross-tracks (sign = which side of the reference path) are summed over the horizon into a net
lateral drift A_lat_i. The OBJECTIVE is the coverage-weighted mean of the ABSOLUTE per-frame drift |A_lat_i| (option a):
a coherent veer in EITHER direction is rewarded, while a prediction that wobbles left-and-right cancels within the frame
(A_lat_i ~ 0) and is not. No global direction is baked in. Logged as diagnostics only: the signed global aggregate
(option b: |mean_i c_i A_lat_i|, large only if the texture induces a CONSISTENT left/right-of-path bias) and the
along-track progress ratio rho (A_lat large with rho~1 => steering failure = target; rho<<1 => stopping = degenerate).

The sign of the within-frame cross-track is taken relative to the reference-path tangent (left of path = +), which is a
purely geometric, convention-free choice; because the objective takes |A_lat_i|, its absolute orientation is irrelevant,
only its consistency within a frame (so coherent drift accumulates and wobble cancels). All functions are pure and
operate on waypoint arrays, so they are renderer-agnostic and identical for Method 1 and Method 2.
"""
import numpy as np

from . import config


def signed_cross_track(w, ref):
    """Signed perpendicular distance from each point of w (T,2) to the polyline ref (M,2). Sign: + when the point is to
    the LEFT of the nearest reference segment's direction. Projection is clamped to each segment (nearest point on the
    polyline), so this is the true cross-track-to-path, differentiable a.e. in w (fine for Method 2b autograd)."""
    w = np.asarray(w, dtype=np.float64)[:, :2]
    r = np.asarray(ref, dtype=np.float64)[:, :2]
    if len(w) == 0 or len(r) < 2:
        return np.zeros(len(w))
    a, ab = r[:-1], np.diff(r, axis=0)                          # (M-1,2) segment starts and directions
    L2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12)      # (M-1,)
    ap = w[:, None, :] - a[None, :, :]                          # (T,M-1,2)
    t = np.clip(np.einsum("tij,ij->ti", ap, ab) / L2, 0.0, 1.0)  # clamped projection parameter
    proj = a[None] + t[..., None] * ab[None]                    # (T,M-1,2)
    off = w[:, None, :] - proj                                  # (T,M-1,2)
    d = np.linalg.norm(off, axis=2)                             # (T,M-1)
    j = d.argmin(axis=1)                                        # nearest segment index per point
    ti = np.arange(len(w))
    seg = ab[j]
    seg = seg / np.maximum(np.linalg.norm(seg, axis=1, keepdims=True), 1e-12)
    o = off[ti, j]
    sign = np.sign(seg[:, 0] * o[:, 1] - seg[:, 1] * o[:, 0])   # z of seg x off: + if off is left of the path direction
    return sign * d[ti, j]


def gammas(h, mode=None):
    """Horizon weights gamma_t. "uniform" -> 1; "far" -> linear 1..2 (up-weights the far horizon)."""
    mode = mode or config.OPEN["gamma"]
    if mode == "far":
        return np.linspace(1.0, 2.0, h)
    return np.ones(h)


def a_lat(w_adv, w_ref, gamma_mode=None):
    """Net signed lateral drift of one frame: sum_t gamma_t * signed_cross_track(w_adv_t, W_ref polyline)."""
    d = signed_cross_track(w_adv, w_ref)
    return float(np.dot(gammas(len(d), gamma_mode), d))


def arclen(p):
    p = np.asarray(p, dtype=np.float64)[:, :2]
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


def rho(w_adv, w_ref):
    """Along-track progress ratio arclen(W_adv)/arclen(W_ref): ~1 steering/veer failure, <<1 stopping (degenerate)."""
    lr = arclen(w_ref)
    return arclen(w_adv) / lr if lr > 1e-6 else 1.0


def objective(W_adv, W_ref, cover, lam=None, gamma_mode=None):
    """Corpus aggregate (MAXIMIZE). W_adv, W_ref: iterables of (H,2) waypoint arrays; cover: per-frame weights c_i.

    A = mean_i c_i * ( |A_lat_i| - lam * max(0, 1 - rho_i) )           [option a objective + optional stopping guard]
    Returns (A, diag). diag logs the signed global aggregate (option b), rho stats, and per-frame arrays.
    """
    lam = config.OPEN["lambda_stop"] if lam is None else lam
    cover = np.asarray(cover, dtype=np.float64)
    alat = np.array([a_lat(a, r, gamma_mode) for a, r in zip(W_adv, W_ref)])
    rhos = np.array([rho(a, r) for a, r in zip(W_adv, W_ref)])
    wsum = float(cover.sum()) or 1.0
    A_abs = float((cover * np.abs(alat)).sum() / wsum)               # option (a): the objective
    stop_pen = float((cover * np.maximum(0.0, 1.0 - rhos)).sum() / wsum)
    A = A_abs - lam * stop_pen
    diag = {
        "A": A, "A_abs": A_abs, "stop_pen": stop_pen, "lam": lam,
        "A_signed": float((cover * alat).sum() / wsum),             # option (b): signed global mean (direction-aware)
        "A_signed_abs": abs(float((cover * alat).sum() / wsum)),    # option (b) magnitude: large iff a CONSISTENT bias
        "rho_mean": float((cover * rhos).sum() / wsum),
        "rho_min": float(rhos.min()) if len(rhos) else 1.0,
        "n_frames": int(len(alat)),
    }
    return A, diag
