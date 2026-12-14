#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF_USAGE'
Usage: bash scripts/start_t2_gr00t_robot.sh SERVER_IP [ROBOT_NET]

Environment:
  BOOSTER_PYTHON_ENV                  Shared onboard teleoperation environment
                                      (default: ~/.venvs/booster_teleoperation).
  T2_GR00T_CONTROLLER_ONNX            Full T2 motion-token controller ONNX
                                      (explicit override skips web selection).
  T2_MODEL_SELECTION                 web (default) or off; select multimodal 261120 before deployment.
  T2_CONSOLE_URL                     Shared host console (default: http://SERVER_IP:8090).
  T2_GR00T_MOTION_TOKEN_DECODER_ONNX  Direct decoder; optional in direct mode.
  T2_GR00T_TOKEN_DECODER_MODE         direct (multimodal 261120).
  T2_GR00T_TOKEN_TIMEOUT_S             Token timeout in seconds (default: 1.0).
  T2_VLA_RECORD_EVENT_ENDPOINT         GPU-host exporter event endpoint (default: tcp://SERVER_IP:5567).
  T2_WEB_CONTROL_TOKEN                 Shared secret to enable OSS web state-machine control.
  T2_WEB_CONTROL_PORT                  State-machine control port (default: 5566).
  T2_WEB_CONTROL_BIND                  Control bind address (default: 0.0.0.0).
  T2_CAMERA_ROTATE_DEGREES             Rotate head and wrist RGB: 0/90/180/270.
  T2_GR00T_NO_WRIST_CAMERAS             Set 1 only to disable wrist RGB forwarding.
  T2_ROBOT_INFERENCE_PORT              Latest-per-stream observations (default: 5568; 0 disables).
  T2_VLA_PICO_INTERVENTION              1 starts PICO input/retargeting (default: 0).
  T2_VLA_PICO_VISER                     1 starts read-only PICO Viser observers (default: 1 with intervention).
  T2_VLA_PICO_VISER_BIND                Observer bind address (default: 0.0.0.0).
  T2_VLA_PICO_HUMAN_VISER_PORT          Human skeleton observer port (default: 8080).
  T2_VLA_PICO_ROBOT_VISER_PORT          Retargeted robot observer port (default: 8081).
  BOOSTER_HAND_TYPE                    auto (default), revo2, or eg2.
  BOOSTER_VLA_HAND_CONTROL             1 by default for VLA; set 0 to disable.
  BOOSTER_HAND_TURBO_ENABLED            1 by default for hand stall recovery; set 0 to disable.
EOF_USAGE
}

if [[ $# -eq 1 && ( "$1" == "-h" || "$1" == "--help" ) ]]; then
    usage
    exit 0
fi
if [[ $# -lt 1 || $# -gt 2 ]]; then
    usage
    exit 2
fi

server_ip=$1
robot_net=${2:-127.0.0.1}
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_root"
console_url=${T2_CONSOLE_URL:-http://${server_ip}:8090}
selection_ticket=""
report_selection_exit() {
    local status=$1
    if [[ -n "$selection_ticket" ]]; then
        local report=stopped
        (( status == 0 )) || report=failed
        "$python" "$repo_root/scripts/data_collection/select_model.py" \
            --console-url "$console_url" --ticket-file "$selection_ticket" --report "$report" || true
        rm -f -- "$selection_ticket"
    fi
}
trap 'report_selection_exit $?' EXIT
export T2_VLA_RECORD_EVENT_ENDPOINT="${T2_VLA_RECORD_EVENT_ENDPOINT:-tcp://${server_ip}:5567}"
export BOOSTER_PYTHON_ENV="${BOOSTER_PYTHON_ENV:-$HOME/.venvs/booster_teleoperation}"
export T2_VLA_PICO_INTERVENTION="${T2_VLA_PICO_INTERVENTION:-0}"
input_mode=offline
case "${T2_VLA_PICO_INTERVENTION,,}" in
    1|true|yes) T2_VLA_PICO_INTERVENTION=1; input_mode=pico ;;
    0|false|no) T2_VLA_PICO_INTERVENTION=0 ;;
    *) echo "T2_VLA_PICO_INTERVENTION must be 1/0, true/false, or yes/no" >&2; exit 2 ;;
esac
export T2_VLA_PICO_INTERVENTION
vla_hand_control=${BOOSTER_VLA_HAND_CONTROL:-1}
if [[ "${BOOSTER_HAND_TYPE:-auto}" == auto ]]; then
    detected_hands=$(
        export BOOSTER_HAND_TYPE=revo2
        source "$repo_root/scripts/env_set.sh" onboard offline >&2 || exit 1
        BOOSTER_HAND_TYPE=auto "$TELEOP_PYTHON" - <<'PY'
import os

from booster_deploy.controllers.collection_hand_control import resolve_hand_types

hands = resolve_hand_types()
kinds = {kind for kind in hands.values() if kind is not None}
if len(kinds) > 1:
    raise SystemExit(f"T2 VLA requires matching end-effector types: {hands}")
if not kinds and os.getenv("BOOSTER_HAND_CONTROL_ENABLED", "1").lower() not in {"0", "false", "off", "no"}:
    raise SystemExit("No Revo2 or EG2 command subscriber found. Check the onboard hand drivers.")
print(next(iter(kinds), "revo2"), hands["left"] or "none", hands["right"] or "none")
PY
    )
    read -r BOOSTER_HAND_TYPE BOOSTER_LEFT_HAND_TYPE BOOSTER_RIGHT_HAND_TYPE <<< "$detected_hands"
    export BOOSTER_HAND_TYPE BOOSTER_LEFT_HAND_TYPE BOOSTER_RIGHT_HAND_TYPE
    echo "Detected end effectors: left=$BOOSTER_LEFT_HAND_TYPE right=$BOOSTER_RIGHT_HAND_TYPE"
fi
source "$repo_root/scripts/env_set.sh" onboard "$input_mode"
source "$repo_root/scripts/data_collection/hand_env.sh"
export BOOSTER_VLA_HAND_CONTROL="$vla_hand_control"
python=$TELEOP_PYTHON
"$python" -c 'import cv2, onnx, onnxruntime, rclpy, zmq; import booster_deploy.controllers.booster_robot_controller; import tasks.t2_gr00t_token_rt; from booster_deploy.data_collection.bridge import Bridge' || {
    echo "Onboard environment is incomplete; run bash scripts/install_env.sh --role onboard --yes" >&2
    exit 2
}

decoder_mode=${T2_GR00T_TOKEN_DECODER_MODE:-direct}
web_control_port=0
if [[ -n "${T2_WEB_CONTROL_TOKEN:-}" ]]; then
    web_control_port=${T2_WEB_CONTROL_PORT:-5566}
elif [[ "${T2_WEB_CONTROL_PORT:-0}" != 0 ]]; then
    echo "T2_WEB_CONTROL_TOKEN is required when enabling web state-machine control" >&2
    exit 2
fi
default_controller_path="$repo_root/booster_deploy/assets/models/BoosterTeleop-multimodal-261120.onnx"
model_selection=${T2_MODEL_SELECTION:-web}
case "$model_selection" in web|off) ;; *) echo "T2_MODEL_SELECTION must be web or off" >&2; exit 2 ;; esac
if [[ "$model_selection" == web && -z "${T2_GR00T_CONTROLLER_ONNX:-}" ]]; then
    selection_ticket=$(mktemp /tmp/booster-vla-selection.XXXXXX)
    echo "Choose the VLA model in the shared console: $console_url/"
    selection=$("$python" "$repo_root/scripts/data_collection/select_model.py" \
        --mode vla --console-url "$console_url" --ticket-file "$selection_ticket")
    IFS=$'\t' read -r selected_profile selected_task selected_model <<< "$selection"
    [[ "$selected_profile" == 261120 ]] || { echo "No valid VLA model was selected" >&2; exit 2; }
    T2_GR00T_CONTROLLER_ONNX="$repo_root/$selected_model"
    decoder_mode=direct
    unset T2_GR00T_MOTION_TOKEN_DECODER_ONNX T2_GR00T_KIN_DECODER_ONNX
fi
controller_path=${T2_GR00T_CONTROLLER_ONNX:-$default_controller_path}
export T2_GR00T_CONTROLLER_ONNX="$controller_path"
direct_decoder=${T2_GR00T_MOTION_TOKEN_DECODER_ONNX:-}

case "$decoder_mode" in
    direct) ;;
    *) echo "T2_GR00T_TOKEN_DECODER_MODE must be direct for multimodal 261120" >&2; exit 2 ;;
esac

if [[ -n "$controller_path" && ! -s "$controller_path" ]]; then
    echo "controller ONNX not found: $controller_path" >&2
    exit 2
fi
if [[ -z "$direct_decoder" ]]; then
    [[ -s "$controller_path" ]] || {
        echo "direct mode needs T2_GR00T_MOTION_TOKEN_DECODER_ONNX or T2_GR00T_CONTROLLER_ONNX" >&2
        exit 2
    }
    direct_decoder="$repo_root/artifacts/t2_motion_token_decoders/$(basename "${controller_path%.onnx}").direct.onnx"
    mkdir -p "$(dirname "$direct_decoder")"
    "$python" scripts/export_t2_motion_token_decoder.py \
        --ensure --source "$controller_path" --output "$direct_decoder"
fi

[[ -s "$direct_decoder" ]] || {
    echo "direct decoder not found: $direct_decoder" >&2
    exit 2
}

bridge_args=(
    --port 5560
    --eg2-native-feedback
    --inference-port "${T2_ROBOT_INFERENCE_PORT:-5568}"
    --policy-connect "${BOOSTER_DATA_POLICY_CONNECT:-tcp://127.0.0.1:5561}"
    --camera-rotate-degrees "${T2_CAMERA_ROTATE_DEGREES:-0}"
)
if [[ "${T2_GR00T_NO_WRIST_CAMERAS:-0}" == 1 ]]; then
    bridge_args+=(--no-wrist-cameras)
fi
"$python" scripts/data_collection/robot_bridge.py "${bridge_args[@]}" &
bridge_pid=$!
pico_pids=()
cleanup() {
    for pico_pid in "${pico_pids[@]}"; do
        kill -TERM "$pico_pid" 2>/dev/null || true
        wait "$pico_pid" 2>/dev/null || true
    done
    kill -TERM "$bridge_pid" 2>/dev/null || true
    wait "$bridge_pid" 2>/dev/null || true
}
trap 'status=$?; cleanup; report_selection_exit "$status"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [[ "$T2_VLA_PICO_INTERVENTION" == 1 ]]; then
    "$python" scripts/teleop/pico_rt_zmq_publisher.py --raw-bind tcp://0.0.0.0:5581 &
    pico_pids+=("$!")
    "$python" scripts/teleop/retarget_rt_zmq_worker.py --input-source pico_rt &
    pico_pids+=("$!")
    if [[ "${T2_VLA_PICO_VISER:-1}" == 1 ]]; then
        pico_viser_bind=${T2_VLA_PICO_VISER_BIND:-0.0.0.0}
        pico_human_viser_port=${T2_VLA_PICO_HUMAN_VISER_PORT:-8080}
        pico_robot_viser_port=${T2_VLA_PICO_ROBOT_VISER_PORT:-8081}
        "$python" scripts/teleop/pico_rt_zmq_human_viewer.py \
            --viser --viser-host "$pico_viser_bind" --viser-port "$pico_human_viser_port" &
        pico_pids+=("$!")
        "$python" scripts/teleop/retarget_rt_zmq_robot_viewer.py \
            --viser-host "$pico_viser_bind" --viser-port "$pico_robot_viser_port" &
        pico_pids+=("$!")
        echo "PICO human Viser: http://<robot-ip>:${pico_human_viser_port} (opens after first PICO frame)."
        echo "PICO retarget Viser: http://<robot-ip>:${pico_robot_viser_port} (read-only reference preview)."
    fi
fi
sleep 1
kill -0 "$bridge_pid" 2>/dev/null || {
    echo "T2 observation bridge exited during startup." >&2
    exit 1
}
for pico_pid in "${pico_pids[@]}"; do
    kill -0 "$pico_pid" 2>/dev/null || {
        echo "A PICO intervention process exited during startup." >&2
        exit 1
    }
done

echo "Shared console: $console_url/ (model, VLA control, monitoring and recording)."
echo "VLA recording events: ${T2_VLA_RECORD_EVENT_ENDPOINT} (start host exporter before Tracking)."

deploy_args=(
    --task t2_gr00t_token_rt
    --real
    --net "$robot_net"
    --token-connect "tcp://${server_ip}:5562"
    --observation-connect tcp://127.0.0.1:5560
    --token-decoder-mode "$decoder_mode"
    --token-timeout-s "${T2_GR00T_TOKEN_TIMEOUT_S:-1.0}"
    --token-output-port 5563
    --token-target-connect tcp://127.0.0.1:5563
    --token-control-port 5565
    --t2-web-control-bind "${T2_WEB_CONTROL_BIND:-0.0.0.0}"
    --t2-web-control-port "$web_control_port"
)
deploy_args+=(--motion-token-decoder-onnx "$direct_decoder" --controller-onnx "$controller_path")
"$python" scripts/deploy.py "${deploy_args[@]}"
