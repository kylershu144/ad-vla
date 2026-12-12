#!/bin/bash
# Stop the local Bench2Drive runner, its evaluators and their CARLA 0.9.15 servers.
pkill -f "[r]un_b2d_local.py"
pkill -f "[l]eaderboard_evaluator.py"
sleep 3
pkill -9 -f "[l]eaderboard_evaluator.py"
pkill -9 -f "[C]arlaUE4"
sleep 2
pgrep -fa "[C]arlaUE4|[l]eaderboard_evaluator" || echo "all stopped"
