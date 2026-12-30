#!/usr/bin/env bash
# AUTO_TARGETS_WRAPPER: Starts the existing Gazebo world and moving targets together.
set -euo pipefail
cd "$(dirname "$0")"
SIM_PID=''
TARGET_PID=''
cleanup() {
    trap - EXIT INT TERM
    if [[ -n "$TARGET_PID" ]]; then
        kill "$TARGET_PID" 2>/dev/null || true
        wait "$TARGET_PID" 2>/dev/null || true
    fi
    if [[ -n "$SIM_PID" ]]; then
        kill "$SIM_PID" 2>/dev/null || true
        wait "$SIM_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM
./run_villa_before_auto_targets.sh &
SIM_PID=$!
python3 -u move_targets_auto.py &
TARGET_PID=$!
wait "$SIM_PID"
