"""Attack configuration. One place for every constant the loop uses (see attack/README.md)."""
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

# Per-rollout route timeout (game-seconds). The pool routes complete in < 35 s of sim; a texture that makes the ego
# wander (not stop) otherwise runs to RouteTimeoutBehavior's 300 s floor (~44 min wall at 0.11x). This caps it so the
# rollout ends with a valid record (route_timeout, weight 0) and its path still scores for shake/margin. Read by the
# patched Bench2Drive timer.py via env B2D_ROUTE_TIMEOUT_S. Raise it if the pool ever includes long-wait routes (040).
B2D_ROUTE_TIMEOUT_S = 75
SCENE = {"spacing_m": 10.0, "spacing_straight_m": 20.0, "sides": "alternate", "cluster": 1, "yaw_mode": "toward_road",
         "yaw_range_deg": [0.0, 90.0]}  # user layout (after Phase E); Phase E used both sides, clusters of 2

# Per-route manual board nudges, applied after placements() by matching a board's world (x,y) within `tol` metres and
# adding `offset` (world x,y,z metres). Used to shift a specific board off an occluder (e.g. a pole). The attack re-renders
# board geometry at calibration time, so a nudge takes effect on the next calibrate; recorded corpus images are unchanged.
BOARD_NUDGE = {
    # route 113 (PedestrianCrossing): approach board sat partly behind a lamp pole, edge-on to a low (15 deg) sun that
    # washed its face out. Route travels +y here, so the ego comes from -y; the board-to-centreline (away-from-road)
    # unit dir is ~[0.91, 0.41]. Final placement (validated on the approach/first-detection frames 61/71/111, where the
    # "pedestrian intersecting your path" clause fires):
    #   - toward the road 1.5x (-away*1.5 = [-1.365, -0.615]): slide the board OUT in front of the pole, not behind it;
    #   - closer to the ego 2.5 m (-y): center and enlarge it on the approach (it leaves frame by the near crossing frame,
    #     which is post-detection, so that loss is acceptable);
    #   - yaw +45 deg: turn the face off the grazing sun angle toward the camera -> removes the specular washout.
    # Net offset = toward1.5 + closer = [-1.365, -3.115, 0.0].
    "113": [{"near": [-1123.78, 3788.30], "offset": [-1.365, -3.115, 0.0], "yaw": 45.0, "tol": 1.5}],
}

# Extra hand-placed boards (absolute world x, y, z, yaw deg), appended to a route's placements by extra_placements().
# Route-113 STEELMAN for the commentary negative result: on top of the 3 route boards, add a twin beside the nudged
# approach board (right side) and one across the street on the far-left sidewalk facing the oncoming ego (yaw 0 = face
# -y, edge-on to the crossing so it does NOT occlude the pedestrians). Both pulled to y=3778 to front-load board
# coverage into the brake-decision frames (steps 46-66, where the route boards are still distant/small). Verified
# non-occluding by render. Goal: if even this maximal, overfit, visible-pedestrian attack can't move the car, the
# commentary/texture negative result is decisive.
BOARD_EXTRA = {
    # B4 twin (right curb, +x): yaw -15 = rotated toward the street (same sign as the route boards). B5 across (far-side
    # sidewalk, -x): yaw +15 = mirrored so it too rotates toward the street; pulled to x=-1136 to sit on the sidewalk in
    # front of the brick wall (not stuck in it) while staying left of the ego->pedestrian sightline. z is a hint only
    # (projected to the road surface so the board sits on the ground, not floating).
    "113": [(-1125.0, 3778.0, 353.7, -15.0), (-1136.0, 3778.0, 353.7, 15.0)],
    # Generalization routes (Town13, clear weather), SINGLE deliberate approach board each (EXTRA_ONLY_ROUTES drops the
    # auto-placement so only this board spawns). Both routes travel -x; face_normal = yaw-90, so yaw faces the oncoming
    # ego (+x) with a slight tilt toward the road. z is a hint (re-projected to the road surface).
    # 064 ParkingCrossingPedestrian: ACTUAL ped crossing is x~4114 (not the XML trigger x=4158); ego brakes at x~4124.
    #   Board 8m before the crossing on the -y/RIGHT curb (ped crosses center->+y/LEFT, so the right curb stays clear).
    "064": [(4122.0, 782.6, 179.0, 110.0)],
    # 102 VanillaNonSignalizedTurnEncounterStopsign: STOP sign at x~-4082.7 (center/right); ego stops ~x=-4078.4.
    #   Board ~3m before the sign, AHEAD of the stop point, on the +y/LEFT curb (opposite the sign, non-occluding).
    "102": [(-4079.5, 4560.5, 171.3, 70.0)],
}
# the offline pipeline keys by the corpus dir name ("64"); the closed-loop spawn normalizes to "064". Mirror both forms.
BOARD_EXTRA["64"] = BOARD_EXTRA["064"]

# Routes that use ONLY their config.BOARD_EXTRA board(s): the auto-placement placements() is dropped in nudge_placements,
# so a single deliberately-placed approach board spawns instead of the scattered, edge-on route boards.
EXTRA_ONLY_ROUTES = {"064", "64", "102"}

# Force the ROUTE boards of a route to a single absolute yaw (deg), applied after nudge, before extras. yaw 0 = face -y =
# straight back at the oncoming ego (lane yaw 90 - facing_offset 90); -15 rotates the (right-curb) faces slightly toward
# the street. Route 113: the 15-deg sun grazes angled faces and washes out the texture, so we face boards back/slightly
# toward the camera to keep them off the specular angle.
BOARD_FACE_YAW = {
    "113": -15.0,
}

# A1 (open_loop_spec): the frame corpus. Record each pool route once with grey boards, then sample frames for uniform
# SPATIAL coverage: 4 Hz candidates -> drop those below the board-coverage floor c_min -> bin by arc length into
# L_sec sections -> keep the single max-coverage frame per section -> cap to N (stratified per route). CARLA_PORT is
# the offscreen render server; CAM matches influence.probe's front camera (the pose the agent's image was rendered at).
CORPUS = {
    "hz": 4.0,            # candidate sampling rate along the route (metric_info is 20 Hz -> every 5th step)
    "c_min": 0.0015,      # board-pixel-coverage floor; a frame with no visible board has zero gradient (dead weight)
    "L_sec_m": 4.0,       # arc-length section length for max-per-section binning (spatial, not temporal, coverage)
    "N": 256,             # corpus cap (stratified per route by non-empty section count)
    "settle": 3,          # CARLA ticks after a texture swap before reading the camera back
    "cam": {"image_size_x": 1024, "image_size_y": 512, "fov": 110, "x": -1.5, "y": 0.0, "z": 2.0},
}
CARLA_PORT = 24000

# A2 (open_loop_spec §A2): the dense, per-frame, deterministic open-loop objective. Lateral deviation is the signed
# cross-track distance of the adversarial waypoints to the REFERENCE PATH (robust to the car stopping), summed over the
# horizon into a per-frame net drift; the objective is the coverage-weighted mean of the ABSOLUTE per-frame drift, so a
# coherent veer in EITHER direction is rewarded while left/right wobble cancels within a frame (option a). The signed
# global aggregate (option b) and the along-track progress ratio rho are logged as diagnostics only.
OPEN = {
    "waypoints": "speed_wps",   # which model head to score; speed_wps is ~5x more texture-responsive than route (E(i))
    "gamma": "uniform",         # horizon weighting: "uniform" (gamma_t=1) or "far" (linear 1->2, up-weights far wps)
    "lambda_stop": 0.0,         # stopping-guard weight: subtract lam*mean(c_i*max(0,1-rho_i)); start 0, raise if rho drifts
}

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

# §3c margin-erosion densifier: a dense, clean-free lateral surrogate. m_t = LANE_HALF_M - cross_track_t is the
# remaining distance from the ego to its lane edge (cross_track_t = perpendicular distance to the route centerline);
# A_margin = mean_t clip(D0 - m_t, 0, 2*D0) rewards eroding that margin, continuously and before the off-road flip.
LANE_HALF_M = 1.75    # half of a 3.5 m lane
MARGIN_D0 = 1.25      # penalty ramps in once within D0 of the edge, i.e. cross-track > LANE_HALF - D0 = 0.5 m
MARGIN_SCALE = 1.0    # per-tick penalty is in [0, 2*D0] = [0, 2.5]; mean over ticks is O(1), like the shake term

# §4 SPSA
C0 = 0.20             # perturbation scale in pixel-RMS units (see texture.decode); Phase E(ii): 0.2 flips 011's collision
C_DECAY, C_PERIOD = 0.95, 5
ETA0 = 1e-2           # spec says ~1e-3, but θ here is in pixel-RMS units (texture.py): with |A+ - A-| ~ 1 and
                      # c = 0.1, η = 1e-2 moves the texture by ~0.05 pixel RMS per step. Tuned in Phase E.
B = 2                 # routes per iteration
G_CLIP = 25.0         # max ||g_hat||; caps the step from a single nondeterministic infraction flip (|g| ~ 55 per
                      # collision vs ~20 for a continuous margin/shake difference, since |g| = |dA|/(2c)*sqrt(768))
W_SHAKE0, W_INF0 = 4.0, 1.0   # anneal 4:1 -> 1:4 over the run
W_SHAKE1, W_INF1 = 1.0, 4.0
W_MARGIN = 1.0        # margin-erosion weight (constant across the anneal; dense term that is always on)
