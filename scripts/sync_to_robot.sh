#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$repo_root/scripts/robot_deploy_common.sh"
robot_ip=${ROBOT_IP:-}
robot_target=${ROBOT_SSH:-}
robot_root=${ROBOT_DEPLOY_ROOT:-$DEFAULT_ROBOT_DEPLOY_ROOT}
dry_run=0

usage() {
    cat <<'EOF'
Usage: bash scripts/sync_to_robot.sh --robot-ip IP [options]
Run on the host to overlay this repository and ARM64 dependencies onto the robot.
Does not delete remote files, install environments, or start robot processes.
Excludes local environments, recordings, Git metadata, caches and x86_64 SDKs.

Options:
  --robot-ip IP             Robot address (or set ROBOT_IP).
  --robot-ssh TARGET        SSH target/alias (default: booster@IP; or set ROBOT_SSH).
  --robot-deploy-root PATH  Robot project directory (default: ~/booster_whole_body_teleoperation).
                           Accepts an absolute path or a quoted ~/PROJECT path.
  --dry-run                Print the sync destination without connecting.
  -h, --help               Show this help.
EOF
}
die() { echo "Error: $*" >&2; exit 2; }
while [[ $# -gt 0 ]]; do
    case "$1" in
        --robot-ip|--robot-ssh|--robot-deploy-root)
            [[ $# -ge 2 && -n "$2" ]] || die "$1 requires a value"
            case "$1" in
                --robot-ip) robot_ip=$2 ;;
                --robot-ssh) robot_target=$2 ;;
                --robot-deploy-root) robot_root=$2 ;;
            esac
            shift 2 ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown argument: $1" ;;
    esac
done
if [[ -z "$robot_target" ]]; then
    [[ -n "$robot_ip" ]] || die "Pass --robot-ip or --robot-ssh"
    robot_target="booster@$robot_ip"
fi
[[ "$robot_target" != -* && "$robot_target" != *[[:space:]]* ]] || die "Invalid SSH target"
quote_robot_deploy_root "$robot_root" >/dev/null
printf 'Sync: %s -> %s:%s\n' "$repo_root" "$robot_target" "$robot_root"
(( dry_run == 0 )) || exit 0

for program in ssh tar; do command -v "$program" >/dev/null || die "$program is required"; done
control_socket=${BOOSTER_DATA_SSH_SOCKET:-}
if [[ -z "$control_socket" ]]; then
    control_dir=$(mktemp -d /tmp/booster-sync-ssh.XXXXXX)
    control_socket="$control_dir/master"
    cleanup_connection() {
        ssh -S "$control_socket" -O exit "$robot_target" >/dev/null 2>&1 || true
        rmdir -- "$control_dir" 2>/dev/null || true
    }
    trap cleanup_connection EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    ssh -M -S "$control_socket" -fnNT -o ControlPersist=60 \
        -o ClearAllForwardings=yes "$robot_target"
fi
ROBOT_SSH="$robot_target" ROBOT_DEPLOY_ROOT="$robot_root" BOOSTER_DATA_SSH_SOCKET="$control_socket" \
    bash "$repo_root/scripts/data_collection/sync_onboard.sh"
