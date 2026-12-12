#!/usr/bin/env bash
# Shadow-mode A/B of CARLA rendering quality (High vs Epic): the oracle drives (no traffic) and
# AutoVLA's plans are logged, so both configs see identical states and plans compare step by step.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$HOME/carla/Carla-1.0-Linux-Shipping/PythonAPI/carla
ROUTES=${ROUTES:-0,4,8,11,14,18}
for q in High Epic; do
  out=results/shadow_quality${q}
  rm -rf "$out"
  QUALITY=$q carla_eval/restart_carla.sh > /dev/null 2>&1
  echo "== quality ${q}: $(date +%T)"
  .venv/bin/python carla_eval/run_eval.py --shadow --vehicles 0 --save-images \
      --route-file carla_eval/routes/town10_curated.json --route-ids "$ROUTES" --out "$out" \
      > "logs/shadow_quality${q}.log" 2>&1 || echo "   run failed, see logs/shadow_quality${q}.log"
  echo "   peak VRAM during run: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
done
QUALITY=High carla_eval/restart_carla.sh > /dev/null 2>&1
.venv/bin/python carla_eval/diagnose_runs.py results/shadow_qualityHigh results/shadow_qualityEpic
