#!/usr/bin/env bash
# Shadow-mode A/B of the side-camera yaw: the oracle drives each route (no traffic) while AutoVLA is
# queried and its plans are logged, then diagnose_runs.py scores how far the plans pull off the route.
# The released checkpoint was most likely trained with nuPlan CAM_L1/R1 as its "front-left/right"
# videos (autovla_agent.py:256-258), which point further sideways than the +-55 deg we started with.
#   bash carla_eval/ab_side_yaw.sh [yaws...]     (default: 55 90 110)
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$HOME/carla/Carla-1.0-Linux-Shipping/PythonAPI/carla
ROUTES=${ROUTES:-0,4,8,11,14,18}   # 2 straight, 2 left, 2 right
YAWS=("$@"); [ ${#YAWS[@]} -eq 0 ] && YAWS=(55 90 110)
for yaw in "${YAWS[@]}"; do
  out=results/shadow_yaw${yaw}
  rm -rf "$out"
  carla_eval/restart_carla.sh > /dev/null 2>&1
  echo "== side yaw ${yaw}: $(date +%T)"
  .venv/bin/python carla_eval/run_eval.py --shadow --side-yaw "$yaw" --vehicles 0 \
      --route-file carla_eval/routes/town10_curated.json --route-ids "$ROUTES" --out "$out" \
      > "logs/shadow_yaw${yaw}.log" 2>&1 || echo "   run failed, see logs/shadow_yaw${yaw}.log"
done
.venv/bin/python carla_eval/diagnose_runs.py $(for y in "${YAWS[@]}"; do echo results/shadow_yaw$y; done)
