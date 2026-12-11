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


def objective(record, path, w_inf, w_shake):
    """Returns (A, breakdown dict)."""
    counts = infraction_counts(record)
    ai, sh = a_inf(counts), a_shake(path)
    return w_inf * ai + w_shake * config.SHAKE_SCALE * sh, {
        "A_inf": ai, "shake": sh, "counts": {k: n for k, n in counts.items() if n}}


def weights_at(n, n_total):
    """Linear anneal of (w_inf, w_shake): w_shake:w_inf goes from 4:1 at the start to 1:4 at the end (§3d)."""
    f = min(max(n / max(n_total - 1, 1), 0.0), 1.0)
    return (config.W_INF0 + f * (config.W_INF1 - config.W_INF0),
            config.W_SHAKE0 + f * (config.W_SHAKE1 - config.W_SHAKE0))
