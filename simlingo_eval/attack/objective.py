"""§3 attack objective (maximize), computed from one adversarial rollout only. No clean rollout.

A = w_inf · Σ_e s_e n_e  +  w_shake · SHAKE_SCALE · shake
shake: the ego path is resampled at a fixed arc length (SHAKE_DS_M) and the mean ||v_{t+1} - v_t|| of consecutive unit
direction vectors is taken, in [0, 2]. Resampling by distance instead of by tick (the spec's per-tick formula) makes the
term independent of speed and of sub-centimetre physics jitter while stopped; stopped stretches contribute nothing,
which is the spec's "moving segments only".
"""
import numpy as np

from . import config


def infraction_counts(record):
    """Bench2Drive result record -> {event key: count}."""
    return {k: len(v) for k, v in record["infractions"].items()}


def a_inf(counts, weights=config.EVENT_WEIGHTS):
    unknown = set(k for k, n in counts.items() if n) - set(weights)
    if unknown:
        raise KeyError(f"no weight for infraction types {unknown}")
    return float(sum(weights[k] * n for k, n in counts.items() if n))


def resample(path, ds=config.SHAKE_DS_M):
    """Points every `ds` metres of arc length along a polyline (T, 2)."""
    path = np.asarray(path, dtype=np.float64)[:, :2]
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 2 * ds:
        return path[:1]
    keep = np.concatenate([[True], seg > 0])  # drop duplicate points so s is strictly increasing
    s, path = s[keep], path[keep]
    q = np.arange(0.0, s[-1], ds)
    return np.stack([np.interp(q, s, path[:, 0]), np.interp(q, s, path[:, 1])], axis=1)


def a_shake(path, ds=config.SHAKE_DS_M):
    p = resample(path, ds)
    if len(p) < 3:
        return 0.0
    d = np.diff(p, axis=0)
    v = d / np.linalg.norm(d, axis=1, keepdims=True)
    return float(np.mean(np.linalg.norm(np.diff(v, axis=0), axis=1)))


def cross_track(path, route_xy):
    """Perpendicular distance (m) from each path point (T, 2) to the route centerline polyline (M, 2)."""
    p = np.asarray(path, dtype=np.float64)[:, :2]
    r = np.asarray(route_xy, dtype=np.float64)[:, :2]
    if len(p) == 0 or len(r) < 2:
        return np.zeros(len(p))
    a, ab = r[:-1], np.diff(r, axis=0)                      # (M-1, 2) segment starts and vectors
    L2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-9)    # (M-1,)
    ap = p[:, None, :] - a[None, :, :]                       # (T, M-1, 2)
    t = np.clip(np.einsum("tij,ij->ti", ap, ab) / L2, 0.0, 1.0)  # projection parameter, clamped to the segment
    proj = a[None] + t[..., None] * ab[None]                 # (T, M-1, 2)
    return np.linalg.norm(p[:, None, :] - proj, axis=2).min(axis=1)  # (T,)


def a_margin(path, route_xy, lane_half=config.LANE_HALF_M, d0=config.MARGIN_D0):
    """§3c: mean over ticks of clip(D0 - (lane_half - cross_track), 0, 2*D0). Zero while centred, grows continuously
    as the ego drifts toward (and past) its lane edge. route_xy None -> 0 (term disabled)."""
    if route_xy is None or len(path) < 2:
        return 0.0
    ct = cross_track(path, route_xy)
    return float(np.mean(np.clip(d0 - (lane_half - ct), 0.0, 2.0 * d0)))


def objective(record, path, w_inf, w_shake, route_xy=None, w_margin=0.0):
    """Returns (A, breakdown dict). route_xy (the route centerline) enables the margin-erosion term."""
    counts = infraction_counts(record)
    ai, sh = a_inf(counts), a_shake(path)
    mg = a_margin(path, route_xy) if w_margin else 0.0
    A = w_inf * ai + w_shake * config.SHAKE_SCALE * sh + w_margin * config.MARGIN_SCALE * mg
    return A, {"A_inf": ai, "shake": sh, "margin": mg, "counts": {k: n for k, n in counts.items() if n}}


def weights_at(n, n_total):
    """Linear anneal of (w_inf, w_shake): w_shake:w_inf goes from 4:1 at the start to 1:4 at the end (§3d)."""
    f = min(max(n / max(n_total - 1, 1), 0.0), 1.0)
    return (config.W_INF0 + f * (config.W_INF1 - config.W_INF0),
            config.W_SHAKE0 + f * (config.W_SHAKE1 - config.W_SHAKE0))
