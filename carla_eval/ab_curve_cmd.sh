#!/usr/bin/env bash
# Shadow-mode A/B of turn commands for sharp road curves (--curve-cmd-deg 0 vs 30), on routes whose
# commands the rule changes (left curves 2, 3, 9; right curves 5, 6, 14). The oracle drives, so both
# configs see identical states and plans can be compared step by step.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$HOME/carla/Carla-1.0-Linux-Shipping/PythonAPI/carla
ROUTES=${ROUTES:-2,3,9,5,6,14}
for deg in 0 30; do
  out=results/shadow_curve${deg}
  rm -rf "$out"
  carla_eval/restart_carla.sh > /dev/null 2>&1
  echo "== curve-cmd-deg ${deg}: $(date +%T)"
  .venv/bin/python carla_eval/run_eval.py --shadow --curve-cmd-deg "$deg" --vehicles 0 \
      --route-file carla_eval/routes/town10_curated.json --route-ids "$ROUTES" --out "$out" \
      > "logs/shadow_curve${deg}.log" 2>&1 || echo "   run failed, see logs/shadow_curve${deg}.log"
done
.venv/bin/python carla_eval/diagnose_runs.py results/shadow_curve0 results/shadow_curve30
