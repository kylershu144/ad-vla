"""Bench2Drive Efficiency and Comfortness (Jia et al. 2024, arXiv 2406.03877, Sec. 3.3), reimplemented
from the paper and the official tools/efficiency_smoothness_benchmark.py.

Input: per-episode kinematics sampled at 10 Hz, recorded live by run_eval.py (also saved to
route_XX/kinematics.json), one dict per sample with
  t, progress (fraction of route length completed), speed (m/s),
  acc [ax, ay] (world, m/s^2), yaw_rate (rad/s), fwd [x, y], right [x, y] (unit vectors, world),
  bg_speed (mean speed of the other vehicles that sample, m/s; null if there are none).

Efficiency (paper): at every 5 % of route length (20 checks), Speed Percentage = ego speed / average
speed of the other vehicles, accumulated over the frames since the previous check (the Leaderboard's
MinSpeedRouteTest sums ego speed and the per-frame mean background speed over the segment, then takes
the ratio). Route efficiency = mean over checks, values > 1000 % dropped; a route that never reaches the
first check has no efficiency. Differences from the official setup: checks with no background vehicles
are skipped (the Leaderboard would score them 100 %), and every check is averaged, not only failing ones
(the official script reads them from min_speed infractions, which may cover only failing checks).

Comfortness (nuPlan bounds): the trajectory is cut into 20-sample (2 s) segments. A segment is comfortable
if, after Savitzky-Golay smoothing (window 7, order 2, dt 0.1 s), every sample satisfies
  -4.05 < a_lon < 2.40,  |a_lat| < 4.89,  |jerk| < 8.37,  |jerk_lon| < 4.13,
  |yaw_acc| < 1.93,  |yaw_rate| < 0.95
Route comfort = share of comfortable segments. The official script checks the smoothed yaw *rate*
against the yaw-acceleration bound (no deriv=1); `comfort` follows the paper (differentiated) and
`comfort_b2d_script` reproduces the script for comparison with published numbers.
"""
import numpy as np
from scipy.signal import savgol_filter

DT = 0.1
SEG = 20
WIN, ORDER = 7, 2
BOUNDS = {
    "lon_acc": (-4.05, 2.40),
    "lat_acc": (-4.89, 4.89),
    "jerk": (-8.37, 8.37),
    "lon_jerk": (-4.13, 4.13),
    "yaw_acc": (-1.93, 1.93),
    "yaw_rate": (-0.95, 0.95),
}


def _smooth(x, deriv=0):
    if len(x) < WIN:
        return np.asarray(x, float) if deriv == 0 else np.gradient(np.asarray(x, float), DT)
    return savgol_filter(x, WIN, ORDER, deriv=deriv, delta=DT)


def _signals(frames, script_yaw_acc=False):
    acc = np.array([f["acc"] for f in frames], float)
    fwd = np.array([f["fwd"] for f in frames], float)
    right = np.array([f["right"] for f in frames], float)
    lon = _smooth((acc * fwd).sum(1))
    lat = _smooth((acc * right).sum(1))
    mag = _smooth(np.hypot(acc[:, 0], acc[:, 1]))
    yaw_rate = _smooth(np.unwrap(np.array([f["yaw_rate"] for f in frames], float)))
    return {
        "lon_acc": lon, "lat_acc": lat,
        "jerk": _smooth(mag, deriv=1), "lon_jerk": _smooth(lon, deriv=1),
        "yaw_acc": _smooth(yaw_rate) if script_yaw_acc else _smooth(yaw_rate, deriv=1),
        "yaw_rate": yaw_rate,
    }


def _segment_ok(frames, script_yaw_acc=False):
    sig = _signals(frames, script_yaw_acc)
    return all(np.all((sig[k] > lo) & (sig[k] < hi)) for k, (lo, hi) in BOUNDS.items())


def comfort(frames, script_yaw_acc=False):
    """Share of 2 s segments within all nuPlan comfort bounds (None if there are no samples)."""
    if not frames:
        return None
    if len(frames) <= SEG:
        return float(_segment_ok(frames, script_yaw_acc))
    segs = [frames[i:i + SEG] for i in range(0, len(frames), SEG)]
    segs = [s for s in segs if len(s) == SEG]
    return float(np.mean([_segment_ok(s, script_yaw_acc) for s in segs]))


def comfort_violations(frames):
    """Which bound each failing segment breaks first, to explain a low comfort score."""
    out = {}
    for i in range(0, len(frames) - SEG + 1, SEG):
        sig = _signals(frames[i:i + SEG])
        for k, (lo, hi) in BOUNDS.items():
            if not np.all((sig[k] > lo) & (sig[k] < hi)):
                out[k] = out.get(k, 0) + 1
    return out


def efficiency(frames, n_checks=20, cap=1000.0):
    """Mean Speed Percentage over the route's 5 % checkpoints (None if no check was reached)."""
    checks, ego_sum, bg_sum, nxt = [], 0.0, 0.0, 1
    for f in frames:
        if f.get("bg_speed") is not None:
            ego_sum += f["speed"]
            bg_sum += f["bg_speed"]
        while nxt <= n_checks and f["progress"] >= nxt / n_checks:
            if bg_sum > 1e-6:
                pct = 100.0 * ego_sum / bg_sum
                if pct <= cap:
                    checks.append(pct)
            ego_sum, bg_sum, nxt = 0.0, 0.0, nxt + 1
    return float(np.mean(checks)) if checks else None


def episode_metrics(frames):
    return {
        "comfort": comfort(frames),
        "comfort_b2d_script": comfort(frames, script_yaw_acc=True),
        "efficiency": efficiency(frames),
        "comfort_violations": comfort_violations(frames),
    }

