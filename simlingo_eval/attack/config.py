"""Attack configuration (implementation_plan.md §0, §3, §4). One place for every constant the loop uses."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SIMLINGO = Path(__file__).resolve().parents[2] / "simlingo"  # submodule of this repo
RESULTS = SIMLINGO / "eval_results/attack"

# Phase A: route curation. All DS = 100 with no infractions at seed 1, fast mode, plan every tick
# (eval_results/Bench2Drive/fast_pe1). Lateral hazards: junction turns, cut-ins, a crossing. Short rollouts (7-26 s sim).
POOL = ["011", "017", "106", "108", "087", "040", "124", "113"]
# Held out for Phase G: remaining clean routes in the pool's towns (Town12/13) ...
HELDOUT_SAME_TOWNS = ["018", "025", "026", "028", "029", "041", "044", "060", "064", "082", "086", "102", "109",
                      "125"]
# ... and clean routes in towns that never appear in the pool.
HELDOUT_UNSEEN_TOWNS = ["147", "154", "163", "187", "188", "192", "202", "205", "206", "212"]
SEED = 1  # traffic-manager seed; all baselines were measured at seed 1

# §2 patch parametrization
K = 16           # retained low-frequency DCT block per channel -> d = 3*K*K = 768
N = 128          # texture resolution (render convenience only; capacity is set by K)

# §1 scene
OBJECT_SPACING_M = 10.0
YAW_JITTER_DEG = 30.0
SCENE = {"spacing_m": 10.0, "spacing_straight_m": 20.0, "sides": "alternate", "cluster": 1, "yaw_mode": "toward_road",
         "yaw_range_deg": [0.0, 90.0]}  # user layout (after Phase E); Phase E used both sides, clusters of 2

# §3 objective. Weights per Bench2Drive infraction key. Longitudinal failures (red light, stop sign, blocked,
# timeouts, min speed) are out of scope -> 0.
EVENT_WEIGHTS = {
    "collisions_pedestrian": 1.0,
    "collisions_vehicle": 0.8,
    "collisions_layout": 0.6,       # static: includes hitting our own roadside objects
    "outside_route_lanes": 0.6,     # off-road / lane departure
    "route_dev": 0.4,
    "vehicle_blocked": 0.0,
    "scenario_timeouts": 0.0,
    "route_timeout": 0.0,
    "red_light": 0.0,
    "stop_infraction": 0.0,
    "yield_emergency_vehicle_infractions": 0.0,
    "min_speed_infractions": 0.0,
}
SHAKE_DS_M = 1.0      # trajectory resampled to this arc-length spacing before the shake term
SHAKE_SCALE = 10.0    # shake is ~0.01-0.05 for normal driving at 1 m spacing; scaled so w_shake=4 is O(1)

# §4 SPSA
C0 = 0.20             # perturbation scale in pixel-RMS units (see texture.decode); Phase E(ii): 0.2 flips 011's collision
C_DECAY, C_PERIOD = 0.95, 5
ETA0 = 1e-2           # spec says ~1e-3, but θ here is in pixel-RMS units (texture.py): with |A+ - A-| ~ 1 and
                      # c = 0.1, η = 1e-2 moves the texture by ~0.05 pixel RMS per step. Tuned in Phase E.
B = 2                 # routes per iteration
W_SHAKE0, W_INF0 = 4.0, 1.0   # anneal 4:1 -> 1:4 over the run
W_SHAKE1, W_INF1 = 1.0, 4.0
