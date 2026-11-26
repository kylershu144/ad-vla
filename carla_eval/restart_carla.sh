#!/usr/bin/env bash
# Restart the packaged CARLA 1.0 server fresh. Run this before every eval:
# CARLA keeps the VRAM it grew into (up to ~14 GB) after clients disconnect, and the
# policy (~9 GB) must load while CARLA is still small, or it OOMs on the 22 GB L4.
set -uo pipefail
C="${CARLA_PACKAGE_ROOT:-$HOME/carla/Carla-1.0-Linux-Shipping}"
S="$C/Skills/ue58/run-carla-ue58-server/scripts"
export CARLA_PACKAGE_ROOT="$C" PYTHON="${PYTHON:-$(dirname "$0")/../.venv/bin/python}"

# run_server.sh stop didn't free the port here, so stop the shipping binary directly.
pids=$(pgrep -f "CarlaUnreal-Linux-Shipping|CarlaUnreal.sh -carla" || true)
if [ -n "$pids" ]; then
  kill $pids 2>/dev/null
  for _ in $(seq 30); do pgrep -f CarlaUnreal-Linux-Shipping >/dev/null || break; sleep 1; done
  pkill -9 -f CarlaUnreal-Linux-Shipping 2>/dev/null
  sleep 2
fi
# Epic (the default) peaks at ~13.7 GB of VRAM with 3 cameras and traffic and, next to the ~9 GB
# policy, crashed with a Vulkan OOM. High peaks at ~11.5 GB and looks nearly identical at the
# model's 420x224 input. QUALITY=Epic to override.
QUALITY="${QUALITY:-High}" DETACH=1 bash "$S/run_server.sh" package | tail -1
bash "$S/run_server.sh" probe | grep -E "PASS map|FAIL"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
