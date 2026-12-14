#!/usr/bin/env bash
# Upper-computer entry: deploy the robot session and open the exporter.
set -euo pipefail
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
launch_arguments=("$@")
source "$repo_root/scripts/robot_deploy_common.sh"
robot_ip=${ROBOT_IP:-}
robot_target=${ROBOT_SSH:-}
robot_root=${ROBOT_DEPLOY_ROOT:-$DEFAULT_ROBOT_DEPLOY_ROOT}
robot_env=${ROBOT_PYTHON_ENV:-}
robot_session=""
input_source=${BOOSTER_DATA_INPUT_SOURCE:-pico}
hand_control=${BOOSTER_HAND_CONTROL:-on}
hand_type=${BOOSTER_HAND_TYPE:-}
mocap_local_ip=${BOOSTER_MOCAP_LOCAL_IP:-}
mocap_server_ip=${BOOSTER_MOCAP_SERVER_IP:-}
task_prompt=${TASK_PROMPT:-}
task_file=""
dataset_name=""
output_root="$repo_root/data"
terminal=${BOOSTER_DATA_TERMINAL:-}
model_path=""
teleop_task=""
camera_rotation=0
wrist_cameras=1
console_mode=collection
do_sync=1
open_browser=1
dry_run=0

usage() {
    cat <<'EOF'
Usage: bash scripts/start_t2_data_collection_oneclick.sh --robot-ip IP --task-prompt "TASK" [options]
Run on the upper computer. By default collection syncs this repository and ARM64
dependencies, then starts robot teleoperation and the data bridge with 261120.
The collection page at http://127.0.0.1:8090/ opens directly.
The launcher opens two desktop terminals:
  1. Local exporter: collection status, video, recording and shutdown controls.
  2. Robot SSH shell in the project directory, with a command to view the tmux logs.
Set BOOSTER_MODEL_SELECTION=web for the interactive model and robot dashboard workflow.
Install environments beforehand with scripts/install_env.sh: use --role onboard
on the robot and --role collector on the upper computer. The robot also needs its
ROS interface workspace installed. The one-click launcher never installs packages.

Options:
  --robot-ip IP              Robot IPv4 (required, or set ROBOT_IP).
  --robot-ssh TARGET         SSH target (default: booster@IP).
  --robot-deploy-root PATH   Robot project directory (default: ~/booster_whole_body_teleoperation).
                            Accepts an absolute path or a quoted ~/PROJECT path.
  --robot-env PATH           Override the onboard Python environment.
  --robot-session NAME       Robot tmux session name.
  --input-source SOURCE      pico (default) or mocap; also BOOSTER_DATA_INPUT_SOURCE.
  --hand-type TYPE           auto, revo2, or eg2. PICO collection defaults to auto.
  --hand-control MODE        on (default) or off; forwarded to the upstream launcher.
  --hands MODE               Alias for --hand-control.
  --no-hands                 Alias for --hand-control off.
  --mocap-local-ip IP        Robot NIC receiving PN-Link (default: --robot-ip).
  --mocap-server-ip IP       PN-Link server IPv4 (required for mocap).
                            Mocap IPs also accept BOOSTER_MOCAP_LOCAL_IP/SERVER_IP.
  --task-prompt TEXT         Default task label (required for collection; otherwise demo).
  --mode MODE                teleop, monitor, or collection.
                            Default: teleop for teleop entry, collection for data collection entry.
                            teleop starts without Viser/video; services can resume from the web.
  --task-file PATH           Local file with one task label per line.
  --dataset-name NAME        Dataset directory (default: timestamped).
  --output-root PATH         Local output directory (default: project/data).
  --onnx-model-path PATH     Model within this project (default: multimodal 261120).
  --teleop-task NAME         Robot policy task (t2_gmc_multimodal_rt).
  --no-wrist-cameras         Disable wrist RGB collection.
  --camera-rotate-degrees D  Rotate collected RGB: 0, 90, 180, or 270.
  --terminal APP             gnome-terminal, konsole, xfce4-terminal, mate-terminal, xterm.
  --no-sync                 Use the existing robot checkout.
  --no-browser              Skip automatic browser opening.
  --dry-run                 Print the deployment commands; do not connect or start processes.
EOF
}
die() { echo "Error: $*" >&2; exit 1; }
valid_ipv4() {
    local address=$1 octet
    local -a parts
    [[ "$address" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] || return 1
    IFS=. read -r -a parts <<< "$address"
    for octet in "${parts[@]}"; do
        [[ "$octet" == 0 || "$octet" != 0* ]] || return 1
        (( 10#$octet <= 255 )) || return 1
    done
}
while [[ $# -gt 0 ]]; do
    case "$1" in
        --robot-ip|--robot-ssh|--robot-deploy-root|--robot-env|--robot-session|--input-source|--hand-type|--hand-control|--hands|--mocap-local-ip|--mocap-server-ip|--task-prompt|--task-file|--dataset-name|--output-root|--onnx-model-path|--teleop-task|--camera-rotate-degrees|--terminal|--mode)
            [[ $# -ge 2 ]] || die "$1 requires a value"
            case "$1" in
                --robot-ip) robot_ip=$2 ;; --robot-ssh) robot_target=$2 ;;
                --robot-deploy-root) robot_root=$2 ;; --robot-env) robot_env=$2 ;;
                --robot-session) robot_session=$2 ;; --task-prompt) task_prompt=$2 ;;
                --input-source) input_source=$2 ;;
                --hand-type) hand_type=$2 ;;
                --hand-control|--hands) hand_control=$2 ;;
                --mocap-local-ip) mocap_local_ip=$2 ;; --mocap-server-ip) mocap_server_ip=$2 ;;
                --task-file) task_file=$2 ;; --dataset-name) dataset_name=$2 ;;
                --output-root) output_root=$2 ;; --onnx-model-path) model_path=$2 ;;
                --teleop-task) teleop_task=$2 ;;
                --camera-rotate-degrees) camera_rotation=$2 ;; --terminal) terminal=$2 ;;
                --mode) console_mode=$2 ;;
            esac
            shift 2 ;;
        --no-wrist-cameras) wrist_cameras=0; shift ;;
        --no-hands) hand_control=off; shift ;;
        --no-sync) do_sync=0; shift ;;
        --no-browser) open_browser=0; shift ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown argument: $1" ;;
    esac
done
valid_ipv4 "$robot_ip" || die "Pass --robot-ip with a valid robot IPv4 address"
case "$input_source" in pico|mocap) ;; *) die "--input-source must be pico or mocap" ;; esac
teleop_task=${teleop_task:-t2_gmc_multimodal_rt}
case "$hand_control" in
    1|on|yes|true) hand_control=on ;;
    2|off|no|false) hand_control=off ;;
    *) die "hand control must be on or off" ;;
esac
[[ "$teleop_task" == t2_gmc_multimodal_rt ]] || die "Collection requires t2_gmc_multimodal_rt"
if [[ "$input_source" == mocap ]]; then
    mocap_local_ip=${mocap_local_ip:-$robot_ip}
    valid_ipv4 "$mocap_local_ip" || die "Invalid mocap robot NIC IPv4: $mocap_local_ip"
    [[ -n "$mocap_server_ip" ]] || die "For mocap, pass --mocap-server-ip or set BOOSTER_MOCAP_SERVER_IP"
    valid_ipv4 "$mocap_server_ip" || die "Invalid PN-Link server IPv4: $mocap_server_ip"
fi
robot_session=${robot_session:-booster-data-onboard-${input_source}-real}
case "$console_mode" in teleop|monitor|collection) ;; *) die "--mode must be teleop, monitor, or collection" ;; esac
if [[ "$console_mode/$input_source/$hand_control" == collection/pico/on ]]; then
    hand_type=${hand_type:-auto}
else
    hand_type=${hand_type:-revo2}
    [[ "$hand_type" != auto ]] || die "Automatic hand detection requires PICO collection with hands enabled"
fi
case "$hand_type" in auto|revo2|eg2) ;; *) die "--hand-type must be auto, revo2 or eg2" ;; esac
if [[ "$console_mode" == collection ]]; then
    model_selection=${BOOSTER_MODEL_SELECTION:-off}
else
    model_selection=${BOOSTER_MODEL_SELECTION:-web}
fi
case "$model_selection" in web|off) ;; *) die "BOOSTER_MODEL_SELECTION must be web or off" ;; esac
web_selection=0
if [[ "$model_selection" == web && -z "$model_path" ]]; then web_selection=1; fi
robot_dashboard=1
if [[ "$console_mode" == collection && "${BOOSTER_CONSOLE_DEPLOY_ONLY:-0}" != 1 ]] && (( ! web_selection )); then
    robot_dashboard=0
fi
if [[ -z "$task_prompt" ]]; then
    [[ "$console_mode" != collection ]] || die "--task-prompt is required"
    task_prompt=demo
fi
remote_root=$(quote_robot_deploy_root "$robot_root")
[[ "$robot_session" =~ ^[A-Za-z0-9_.-]+$ ]] || die "Invalid tmux session name"
[[ "$camera_rotation" =~ ^(0|90|180|270)$ ]] || die "Invalid camera rotation"
dataset_name=${dataset_name:-t2_$(date +%Y%m%d_%H%M%S)}
[[ "$dataset_name" =~ ^[A-Za-z0-9_-]+$ ]] || die "Dataset name may contain only letters, digits, underscores and hyphens"
robot_target=${robot_target:-booster@$robot_ip}
[[ "$robot_target" != -* && "$robot_target" != *[[:space:]]* ]] || die "Invalid SSH target"
if [[ "$output_root" != /* ]]; then output_root="$repo_root/$output_root"; fi
[[ "${BOOSTER_CONSOLE_DEPLOY_ONLY:-0}" == 1 || ! -e "$output_root/$dataset_name" ]] || die "Dataset already exists: $output_root/$dataset_name"
exporter_options=(
    --root-output-dir "$output_root" --input-source "$input_source"
    --mode "$console_mode"
    --robot-stop-target "$robot_target"
    --robot-stop-session "$robot_session"
)
if (( robot_dashboard )); then
    exporter_options+=(--teleop-dashboard-url "http://$robot_ip:8095")
fi
if [[ -n "$task_file" ]]; then
    [[ -f "$task_file" ]] || die "Task file not found: $task_file"
    exporter_options+=(--task-file "$(realpath "$task_file")")
fi
(( wrist_cameras )) || exporter_options+=(--no-wrist-cameras)
remote_start="cd $remote_root && source scripts/data_collection/hand_env.sh && "
if [[ "$input_source" == mocap ]]; then
    printf -v mocap_environment 'env BOOSTER_MOCAP_LOCAL_IP=%q BOOSTER_MOCAP_SERVER_IP=%q ' \
        "$mocap_local_ip" "$mocap_server_ip"
    remote_start+="$mocap_environment"
fi
input_path=retarget
[[ "$input_source" != pico ]] || input_path=smpl
printf -v teleop_command 'bash scripts/teleop_tmux.sh onboard %q real --session-name %q --camera-rotate-degrees %q --replay online --input-path %q --task %q --record off --hand-control %q --hand-type %q --no-attach' \
    "$input_source" "$robot_session" "$camera_rotation" "$input_path" "$teleop_task" "$hand_control" "$hand_type"
if (( robot_dashboard )); then
    teleop_command+=" --data-collection --dashboard --dashboard-port 8095 --dashboard-keyboard-overlay"
else
    teleop_command+=" --collection-only"
fi
remote_start+="$teleop_command"
if [[ -n "$robot_env" ]]; then
    printf -v env_option ' --env-path %q' "$robot_env"
    remote_start+="$env_option"
fi
launch_model_path=$model_path
if [[ -z "$launch_model_path" && ( "$model_selection" == off || "$input_source" == mocap ) ]]; then
    launch_model_path=booster_deploy/assets/models/BoosterTeleop-multimodal-261120.onnx
fi
if [[ -n "$launch_model_path" ]]; then
    [[ "$launch_model_path" == /* ]] || launch_model_path="$repo_root/$launch_model_path"
    launch_model_path=$(realpath "$launch_model_path")
    [[ "$launch_model_path" == "$repo_root/"* && -f "$launch_model_path" ]] || die "Model must be a file inside this project"
    printf -v model_option ' --onnx-model-path %q' "${launch_model_path#"$repo_root/"}"
    remote_start+="$model_option"
fi
(( wrist_cameras )) || remote_start+=" --no-wrist-cameras"
printf -v attach_command 'tmux attach-session -t %q' "=$robot_session"
terminal_command=$attach_command
if [[ "$console_mode" == collection ]]; then
    printf -v terminal_command 'cd %s && printf "%%s\\n" %q && exec bash -i' \
        "$remote_root" "View robot service logs: $attach_command"
fi
if [[ "$input_source" == pico ]]; then
    echo "PICO: configure XRoboToolkit to connect directly to the robot IP reachable from the headset; no SSH port forwarding is needed."
fi
if (( dry_run )); then
    (( do_sync == 0 )) || printf 'Sync: %s -> %s:%s\n' "$repo_root" "$robot_target" "$robot_root"
    printf 'Environment setup (run beforehand): install_env.sh --role onboard on the robot, install_env.sh --role collector on this host.\n'
    if (( web_selection )); then
        printf 'Robot startup waits for model selection in the console.\n'
    fi
    printf 'Robot start: %s\n' "$remote_start"
    if [[ "$console_mode" == collection ]]; then
        printf 'Robot shell: ssh -tt %q %q\n' "$robot_target" "$terminal_command"
    fi
    printf 'Exporter: ROBOT_IP=%q TASK_PROMPT=%q DATASET_NAME=%q bash %q' \
        "$robot_ip" "$task_prompt" "$dataset_name" "$repo_root/scripts/data_collection/run_exporter.sh"
    printf ' %q' "${exporter_options[@]}"
    printf '\n'
    exit 0
fi
[[ "$(uname -s)/$(uname -m)" == Linux/x86_64 ]] || die "Run on a Linux x86_64 upper computer"
[[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] || die "A desktop session is required to open the two terminal windows"
for program in ssh tar; do command -v "$program" >/dev/null || die "$program is required"; done
if [[ -z "$terminal" ]]; then
    for app in gnome-terminal konsole xfce4-terminal mate-terminal xterm; do
        if command -v "$app" >/dev/null; then terminal=$app; break; fi
    done
fi
case "$terminal" in gnome-terminal|konsole|xfce4-terminal|mate-terminal|xterm) ;; *) die "Install a supported desktop terminal or pass --terminal" ;; esac
command -v "$terminal" >/dev/null || die "Terminal not found: $terminal"
source "$repo_root/scripts/data_collection/env_path.sh"
data_env=$(data_environment_path)
export BOOSTER_DATA_ENV="$data_env"
startup_step="local exporter checks"
trap 'status=$?; printf "Error: %s failed (exit status %s).\n" "$startup_step" "$status" >&2' ERR
bash "$repo_root/scripts/data_collection/check_env.sh" "$data_env"
open_terminal() {
    local title=$1
    shift
    case "$terminal" in
        gnome-terminal|mate-terminal) "$terminal" --window --title="$title" -- "$@" ;;
        konsole) "$terminal" --separate -p "tabtitle=$title" -e "$@" & ;;
        xfce4-terminal) "$terminal" --disable-server --window --title="$title" --execute "$@" & ;;
        xterm) "$terminal" -T "$title" -e "$@" & ;;
    esac
}
(( open_browser == 0 )) || exporter_options+=(--open-browser)
if [[ "${BOOSTER_CONSOLE_DEPLOY_ONLY:-0}" != 1 ]]; then
    env -u PYTHONHOME -u PYTHONPATH "$data_env/bin/python" - <<'PY'
import socket
with socket.socket() as listener:
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind(("0.0.0.0", 8090))
    except OSError as error:
        raise SystemExit(
            f"Exporter dashboard port 8090 is unavailable: {error}\n"
            "Check the existing dashboard at http://127.0.0.1:8090/. "
            "Save or discard its active episode before stopping that exporter.\n"
            "Inspect the port owner with: ss -ltnp 'sport = :8090'"
        )
PY
fi
if (( web_selection )); then
    startup_step="persistent console startup"
    control_dir=$(mktemp -d /tmp/booster-data-ssh.XXXXXX)
    control_socket="$control_dir/master"
    robot_close_file="$control_dir/robot-terminal-close"
    default_profile=261120
    config_file="$control_dir/deployment.json"
    env -u PYTHONHOME -u PYTHONPATH "$data_env/bin/python" - "$config_file" "$default_profile" \
        bash "$repo_root/scripts/start_t2_data_collection_oneclick.sh" "${launch_arguments[@]}" \
        --dataset-name "$dataset_name" --no-browser <<'PY'
import json
from pathlib import Path
import sys
Path(sys.argv[1]).write_text(json.dumps({"default": sys.argv[2], "command": sys.argv[3:]}))
PY
    exporter_options+=(--deployment-config "$config_file" --robot-stop-close-file "$robot_close_file")
    open_terminal "T2 Teleop Console" env ROBOT_IP="$robot_ip" TASK_PROMPT="$task_prompt" DATASET_NAME="$dataset_name" \
        BOOSTER_DATA_SSH_SOCKET="$control_socket" \
        bash "$repo_root/scripts/data_collection/run_terminal.sh" exporter "${exporter_options[@]}"
    echo "Console: http://127.0.0.1:8090/ (select model, deploy, teleoperate and record in the same page)"
    exit 0
fi
if [[ "${BOOSTER_CONSOLE_DEPLOY_ONLY:-0}" == 1 ]]; then
    control_socket=${BOOSTER_DATA_SSH_SOCKET:?Console SSH socket is required}
    control_dir=$(dirname "$control_socket")
else
    control_dir=$(mktemp -d /tmp/booster-data-ssh.XXXXXX)
    control_socket="$control_dir/master"
fi
robot_close_file="$control_dir/robot-terminal-close"
exporter_options+=(--robot-stop-close-file "$robot_close_file")
cleanup_connection() {
    ssh -S "$control_socket" -O exit "$robot_target" >/dev/null 2>&1 || true
    rmdir -- "$control_dir" 2>/dev/null || true
}
trap cleanup_connection EXIT
startup_step="SSH authentication to $robot_target"
ssh_log="$control_dir/ssh-start.log"
if ssh -M -S "$control_socket" -fnNT -o ControlPersist=300 \
    -o ClearAllForwardings=yes "$robot_target" >"$ssh_log" 2>&1; then
    rm -f -- "$ssh_log"
else
    cat "$ssh_log" >&2
    rm -f -- "$ssh_log"
    die "SSH authentication to $robot_target failed"
fi
printf -v preflight 'set -e
case "$(uname -m)" in
    aarch64|arm64) ;;
    *) echo "Robot requires AArch64" >&2; exit 1 ;;
esac
ros_setup=/opt/booster/BoosterRos2Interface/install/setup.bash
if ! test -f "$ros_setup"; then
    echo "Missing onboard ROS interface workspace: $ros_setup" >&2
    echo "Install/build BoosterRos2Interface on the robot before starting data collection." >&2
    exit 1
fi'
printf -v preflight_command 'bash -lc %q' "$preflight"
startup_step="robot prerequisite check on $robot_target"
ssh -S "$control_socket" -o ClearAllForwardings=yes "$robot_target" "$preflight_command"
if (( do_sync )); then
    startup_step="repository sync to $robot_target"
    ROBOT_SSH="$robot_target" ROBOT_DEPLOY_ROOT="$robot_root" BOOSTER_DATA_SSH_SOCKET="$control_socket" \
        bash "$repo_root/scripts/data_collection/sync_onboard.sh"
fi
printf -v start_command 'bash -lc %q' "$remote_start"
startup_step="robot deployment"
ssh -n -S "$control_socket" -o BatchMode=yes -o ClearAllForwardings=yes "$robot_target" "$start_command"
if [[ "${BOOSTER_CONSOLE_DEPLOY_ONLY:-0}" != 1 ]]; then
    startup_step="opening the exporter terminal"
    exporter_title="T2 Teleop Console"
    if (( ! robot_dashboard )); then exporter_title="T2 Data Collection"; fi
    open_terminal "$exporter_title" env ROBOT_IP="$robot_ip" TASK_PROMPT="$task_prompt" DATASET_NAME="$dataset_name" \
        BOOSTER_DATA_SSH_SOCKET="$control_socket" \
        bash "$repo_root/scripts/data_collection/run_terminal.sh" exporter "${exporter_options[@]}"
fi
startup_step="opening the robot terminal"
robot_terminal_title="T2 Robot Teleoperation"
if [[ "$console_mode" == collection ]]; then robot_terminal_title="T2 Robot Shell"; fi
open_terminal "$robot_terminal_title" \
    env BOOSTER_TERMINAL_CLOSE_FILE="$robot_close_file" \
    bash "$repo_root/scripts/data_collection/run_terminal.sh" robot "$control_socket" "$robot_target" "$terminal_command" "$robot_session" >/dev/null 2>&1
# The robot terminal owns the authenticated SSH connection until its shell closes.
trap - EXIT
echo "Console: http://127.0.0.1:8090/ (teleoperation controls, previews and collection)"
echo "Dataset: $output_root/$dataset_name"
