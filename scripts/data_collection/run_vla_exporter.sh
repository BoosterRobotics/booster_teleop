#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$repo_root/scripts/data_collection/env_path.sh"
data_env=$(data_environment_path)
: "${ROBOT_IP:?Set ROBOT_IP to the robot address}"
: "${TASK_PROMPT:?Set TASK_PROMPT}"
dataset_name=${DATASET_NAME:-vla_$(date +%Y%m%d_%H%M%S)}
event_bind=${T2_VLA_RECORD_EVENT_BIND:-tcp://0.0.0.0:5567}
web_bind=${T2_VLA_RECORD_WEB_BIND:-0.0.0.0}
web_port=${T2_VLA_RECORD_WEB_PORT:-8090}
monitor_url=${T2_VLA_MONITOR_URL:-http://127.0.0.1:8091}
web_args=()
if [[ "$monitor_url" != off ]]; then
    web_args+=(--vla-monitor-url "$monitor_url")
fi
case "${T2_MODEL_SELECTION:-web}" in
    web) web_args+=(--vla-deployment) ;;
    off) ;;
    *) echo "T2_MODEL_SELECTION must be web or off" >&2; exit 2 ;;
esac

bash "$repo_root/scripts/data_collection/check_env.sh" "$data_env"
exec env -u PYTHONHOME -u PYTHONPATH "$data_env/bin/python" \
    "$repo_root/scripts/data_collection/run_exporter.py" \
    --mode collection --input-source vla \
    --robot-endpoint "tcp://${ROBOT_IP}:${T2_ROBOT_OBS_PORT:-5560}" \
    --pico-raw-endpoint "tcp://${ROBOT_IP}:5581" \
    --task-prompt "$TASK_PROMPT" --dataset-name "$dataset_name" \
    --root-output-dir "${T2_VLA_RECORD_ROOT:-$repo_root/data}" \
    --vla-event-bind "$event_bind" --no-terminal-controls \
    --web-bind "$web_bind" --web-port "$web_port" "${web_args[@]}" "$@"
