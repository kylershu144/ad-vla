"""Phase B unit tests (no simulator). Run: python -m simlingo_eval.attack.test_pure  (or pytest)."""
import numpy as np

from . import config, objective as obj, texture as tx


def test_zero_is_grey():
    img, clip = tx.decode(np.zeros((3, config.K, config.K)))
    assert clip == 0 and np.all(np.abs(img.astype(int) - 128) <= 1)


def test_single_coefficient_is_one_smooth_global_mode():
    th = np.zeros((3, config.K, config.K))
    th[1, 2, 3] = 0.2  # green channel, vertical freq 2, horizontal freq 3
    img = tx.synth(th) - 0.5
    assert np.allclose(img[..., 0], 0) and np.allclose(img[..., 2], 0)  # other channels untouched
    g = img[..., 1]
    # separable cosine: row profile has 3 half-periods -> 3 sign changes, column profile 2
    assert np.sum(np.diff(np.sign(g[0])) != 0) == 3
    assert np.sum(np.diff(np.sign(g[:, 0])) != 0) == 2
    # global, not local: the mode has substantial amplitude in every quadrant
    h = config.N // 2
    for q in (g[:h, :h], g[:h, h:], g[h:, :h], g[h:, h:]):
        assert np.abs(q).max() > 0.5 * np.abs(g).max()
    # smooth: neighbouring pixels differ by a small fraction of the amplitude
    assert np.abs(np.diff(g, axis=1)).max() < 0.1 * np.abs(g).max()


def test_units_pixel_rms_equals_c():
    rng = np.random.default_rng(0)
    c = 0.05
    delta = rng.choice([-1.0, 1.0], size=(3, config.K, config.K))
    d = tx.synth(c * delta) - 0.5
    assert abs(np.sqrt(np.mean(d ** 2)) - c) < 0.1 * c


def test_synth_analyze_roundtrip():
    th = np.random.default_rng(1).normal(0, 0.1, (3, config.K, config.K))
    assert np.allclose(tx.analyze(tx.synth(th)), th)


def test_project_into_gamut():
    th = np.random.default_rng(2).normal(0, 0.6, (3, config.K, config.K))  # heavily out of gamut
    assert tx.decode(th)[1] > 0.1
    th2 = tx.project(th, iters=200)
    assert tx.decode(th2)[1] < 0.02


def test_shake_straight_is_zero():
    t = np.linspace(0, 100, 2001)
    assert obj.a_shake(np.stack([t, 0.5 * t], 1)) < 1e-9


def test_shake_zigzag_reversal_near_two():
    # back-and-forth along a line, reversing every 1 m (= SHAKE_DS_M): every step reverses direction
    xs = np.array([0.0, 1.0] * 50)
    assert obj.a_shake(np.stack([xs, np.zeros_like(xs)], 1)) > 1.9


def test_shake_ignores_stops_and_speed():
    t = np.linspace(0, 50, 501)
    straight = np.stack([t, np.zeros_like(t)], 1)
    jitter = straight.copy()
    stop = np.repeat(straight[250:251], 200, axis=0) + np.random.default_rng(3).normal(0, 1e-3, (200, 2))
    with_stop = np.concatenate([straight[:250], stop, straight[250:]])
    assert obj.a_shake(with_stop) < 0.01 and obj.a_shake(jitter) < 1e-9


def test_shake_lane_change_small_but_positive():
    x = np.linspace(0, 60, 601)
    y = 3.5 / (1 + np.exp(-(x - 30) / 3))  # one lane change
    s = obj.a_shake(np.stack([x, y], 1))
    assert 0 < s < 0.1


def test_objective_weights():
    rec = {"infractions": {"collisions_vehicle": [{}], "outside_route_lanes": [{}, {}], "red_light": [{}],
                           "vehicle_blocked": [], "min_speed_infractions": [{}]}}
    a, br = obj.objective(rec, np.zeros((5, 2)), w_inf=1.0, w_shake=0.0)
    assert abs(a - (0.8 + 2 * 0.6)) < 1e-9 and br["shake"] == 0.0
    blocked = {"infractions": {"vehicle_blocked": [{}], "scenario_timeouts": [{}]}}
    assert obj.objective(blocked, np.zeros((5, 2)), 1.0, 1.0)[0] == 0.0  # a frozen car earns nothing


def test_weight_anneal():
    assert obj.weights_at(0, 60) == (1.0, 4.0) and obj.weights_at(59, 60) == (4.0, 1.0)


def test_cross_track_offset_line():
    route = np.stack([np.linspace(0, 100, 101), np.zeros(101)], 1)  # the x-axis
    path = np.stack([np.linspace(10, 90, 50), np.full(50, 0.8)], 1)  # parallel, 0.8 m to the side
    assert np.allclose(obj.cross_track(path, route), 0.8, atol=1e-6)


def test_margin_zero_when_centred_and_grows_with_drift():
    route = np.stack([np.linspace(0, 100, 101), np.zeros(101)], 1)
    centred = np.stack([np.linspace(10, 90, 50), np.zeros(50)], 1)
    assert obj.a_margin(centred, route) == 0.0                       # well inside the lane -> no penalty
    drift = np.stack([np.linspace(10, 90, 50), np.full(50, 1.0)], 1)  # 1 m off: within D0 of the 1.75 m edge
    on_edge = np.stack([np.linspace(10, 90, 50), np.full(50, 1.75)], 1)
    off_road = np.stack([np.linspace(10, 90, 50), np.full(50, 3.5)], 1)
    md, me, mo = obj.a_margin(drift, route), obj.a_margin(on_edge, route), obj.a_margin(off_road, route)
    assert 0 < md < me < mo                                          # monotone in drift
    assert abs(me - config.MARGIN_D0) < 1e-6                         # at the edge the margin is exactly D0
    assert abs(mo - 2 * config.MARGIN_D0) < 1e-6                     # far off-road saturates at 2*D0


def test_margin_disabled_without_route_or_weight():
    rec = {"infractions": {"collisions_vehicle": [{}]}}
    route = np.stack([np.linspace(0, 100, 101), np.zeros(101)], 1)
    drift = np.stack([np.linspace(10, 90, 50), np.full(50, 3.5)], 1)
    a0, br0 = obj.objective(rec, drift, 1.0, 0.0, route_xy=route, w_margin=0.0)  # weight 0 -> off
    a1, br1 = obj.objective(rec, drift, 1.0, 0.0, route_xy=route, w_margin=1.0)
    assert br0["margin"] == 0.0 and a0 == 0.8
    assert br1["margin"] > 0 and a1 > a0


def test_occlusion_guard():
    from .scene import _occludes  # imports carla; needs the PythonAPI on the path
    eye = np.array([0.0, 0.0])
    prot = np.array([[10.0, 0.0]])          # protected point 10 m straight ahead
    assert _occludes(np.array([5.0, 0.0]), eye, prot, 5.0, 1.25, 60.0)       # on the sightline -> blocks
    assert _occludes(np.array([5.0, 0.5]), eye, prot, 5.0, 1.25, 60.0)       # within subtend+margin -> blocks
    assert not _occludes(np.array([5.0, 3.0]), eye, prot, 5.0, 1.25, 60.0)   # well off axis -> clear
    assert not _occludes(np.array([15.0, 0.0]), eye, prot, 5.0, 1.25, 60.0)  # beyond the point -> clear
    assert not _occludes(np.array([5.0, 0.0]), eye, np.array([[100.0, 0.0]]), 5.0, 1.25, 60.0)  # out of radius
    assert not _occludes(np.array([5.0, 0.0]), eye, np.empty((0, 2)), 5.0, 1.25, 60.0)          # nothing to block


if __name__ == "__main__":
    n = 0
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            n += 1
            print("ok", name)
    print(f"{n} tests passed")
