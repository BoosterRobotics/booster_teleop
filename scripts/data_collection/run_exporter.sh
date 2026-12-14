#!/usr/bin/env bash
set -euo pipefail
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$repo_root/scripts/data_collection/env_path.sh"
data_env=$(data_environment_path)
: "${ROBOT_IP:?Set ROBOT_IP or use scripts/start_t2_data_collection_oneclick.sh}"
: "${TASK_PROMPT:?Set TASK_PROMPT}"
dataset_name=${DATASET_NAME:-t2_$(date +%Y%m%d_%H%M%S)}
bash "$repo_root/scripts/data_collection/check_env.sh" "$data_env"
if [[ -n "${BOOSTER_DATA_SSH_SOCKET:-}" ]]; then
    set -- "$@" --robot-stop-control-socket "$BOOSTER_DATA_SSH_SOCKET"
fi
exec env -u PYTHONHOME -u PYTHONPATH "$data_env/bin/python" \
    "$repo_root/scripts/data_collection/run_exporter.py" \
    --robot-endpoint "tcp://${ROBOT_IP}:5560" \
    --keyboard-host "$ROBOT_IP" --keyboard-port 5580 \
    --pico-raw-endpoint "tcp://${ROBOT_IP}:5581" \
    --task-prompt "$TASK_PROMPT" --dataset-name "$dataset_name" \
    --root-output-dir "$repo_root/data" --web-bind 0.0.0.0 --web-port 8090 "$@"
