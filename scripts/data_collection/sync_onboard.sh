#!/usr/bin/env bash
# Transfer the project and ARM64 dependencies through the caller's SSH master.
set -euo pipefail
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$repo_root/scripts/robot_deploy_common.sh"
: "${ROBOT_SSH:?Set ROBOT_SSH}"
ROBOT_DEPLOY_ROOT=${ROBOT_DEPLOY_ROOT:-$DEFAULT_ROBOT_DEPLOY_ROOT}
: "${BOOSTER_DATA_SSH_SOCKET:?Set BOOSTER_DATA_SSH_SOCKET}"
remote_root=$(quote_robot_deploy_root "$ROBOT_DEPLOY_ROOT")
if ! connection_status=$(ssh -S "$BOOSTER_DATA_SSH_SOCKET" -O check "$ROBOT_SSH" 2>&1); then
    echo "Shared SSH connection is unavailable: $BOOSTER_DATA_SSH_SOCKET" >&2
    printf '%s\n' "$connection_status" >&2
    exit 1
fi
remote_mkdir="mkdir -p -- $remote_root"
ssh -S "$BOOSTER_DATA_SSH_SOCKET" -o ClearAllForwardings=yes "$ROBOT_SSH" "$remote_mkdir"
remote_extract="tar -C $remote_root -xf -"
# Exclude local runtimes, recorded data, caches, and host-only native binaries.
# Overlay files without deleting remote environments or existing datasets.
tar -C "$repo_root" \
    --exclude='.git' --exclude='./.agents' --exclude='./.codex' --exclude='./.aws' \
    --exclude='.venv*' --exclude='venv' --exclude='__pycache__' --exclude='*.pyc' \
    --exclude='.pytest_cache' --exclude='.ruff_cache' --exclude='.mypy_cache' \
    --exclude='./data' --exclude='./outputs' \
    --exclude='./build' --exclude='./dist' --exclude='*.egg-info' --exclude='*/build' \
    --exclude='./third_party/xrobotoolkit_sdk_x86_64' \
    -cf - . | ssh -S "$BOOSTER_DATA_SSH_SOCKET" -o ClearAllForwardings=yes "$ROBOT_SSH" "$remote_extract"
echo "Synced this repository and ARM64 dependencies to $ROBOT_SSH:$ROBOT_DEPLOY_ROOT"
