#!/usr/bin/env bash
set -euo pipefail
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$repo_root/scripts/data_collection/env_path.sh"
data_env=$(data_environment_path "${1:-}")
[[ -x "$data_env/bin/python" ]] || {
    echo "Missing data environment: $data_env. Run bash scripts/install_env.sh --role collector" >&2
    exit 1
}
env -u PYTHONHOME -u PYTHONPATH "$data_env/bin/python" "$repo_root/scripts/diagnostics/verify_data_collection.py"
env -u PYTHONHOME -u PYTHONPATH "$data_env/bin/python" "$repo_root/scripts/data_collection/run_exporter.py" --help >/dev/null
