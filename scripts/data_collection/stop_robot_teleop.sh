#!/usr/bin/env bash
set -euo pipefail

session_name=${1:-}
[[ $# -eq 1 ]] || { echo "Usage: stop_robot_teleop.sh SESSION" >&2; exit 2; }
[[ "$session_name" =~ ^[A-Za-z0-9_.-]+$ ]] || {
    echo "Invalid tmux session name: $session_name" >&2
    exit 2
}
# Exact session targeting prevents tmux prefix matching another collection.
# This closes the PTYs directly; press B first if Walking is required.
tmux kill-session -t "=$session_name"
printf 'Stopped robot teleoperation session: %s\n' "$session_name"
