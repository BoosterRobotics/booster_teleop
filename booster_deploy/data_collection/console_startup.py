"""Start or reuse the persistent VLA console from the GPU host launcher."""

import argparse
from http.client import HTTPConnection, HTTPException
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import time


def console_config(env):
    robot = env["ROBOT_IP"]
    return {
        "kind": "booster-vla-console",
        "version": 1,
        "robot_endpoint": f"tcp://{robot}:{env.get('T2_ROBOT_OBS_PORT', '5560')}",
        "event_bind": env.get("T2_VLA_RECORD_EVENT_BIND", "tcp://0.0.0.0:5567"),
        "monitor_url": env.get("T2_VLA_MONITOR_URL", "http://127.0.0.1:8091").rstrip("/"),
        "model_selection": env.get("T2_MODEL_SELECTION", "web"),
        "task_prompt": env["TASK_PROMPT"],
        "root_output_dir": str(Path(env.get("T2_VLA_RECORD_ROOT", env["CONSOLE_DEFAULT_ROOT"])).expanduser().resolve()),
    }


def probe_console(host, port, expected, dataset_name=None):
    connection = HTTPConnection(host, port, timeout=2.0)
    try:
        connection.request("GET", "/api/console")
        response = connection.getresponse()
        body = response.read(65537)
        if response.status != 200 or len(body) > 65536:
            raise RuntimeError(f"Port {port} is occupied by an incompatible service")
        actual = json.loads(body)
        if not isinstance(actual, dict) or any(actual.get(key) != value for key, value in expected.items()):
            raise RuntimeError(f"Port {port} belongs to another console/configuration; finish saving and stop it from its web page before changing configuration")
        if dataset_name and actual.get("dataset_name") != dataset_name:
            raise RuntimeError("The running console uses a different DATASET_NAME; finish saving before changing datasets")
        return True
    except ConnectionRefusedError:
        return False
    except (OSError, HTTPException, ValueError) as error:
        raise RuntimeError(f"Cannot identify the service on port {port}: {error}") from error
    finally:
        connection.close()


def ensure_console(repo_root, session, env=None, timeout_s=60.0):
    env = {name: value for name, value in (os.environ if env is None else env).items() if value}
    env["CONSOLE_DEFAULT_ROOT"] = str(repo_root / "data")
    expected = console_config(env)
    if expected["model_selection"] not in {"web", "off"}:
        raise ValueError("T2_MODEL_SELECTION must be web or off")
    port = int(env.get("T2_VLA_RECORD_WEB_PORT", "8090"))
    if not 1 <= port <= 65535:
        raise ValueError("T2_VLA_RECORD_WEB_PORT must be in [1, 65535]")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("Console startup timeout must be positive and finite")
    bind = env.get("T2_VLA_RECORD_WEB_BIND", "0.0.0.0")
    host = "127.0.0.1" if bind == "0.0.0.0" else bind
    dataset_name = env.get("DATASET_NAME")
    if probe_console(host, port, expected, dataset_name):
        print(f"Reusing VLA console: http://{host}:{port}/", flush=True)
        return

    def has_session():
        return subprocess.run(
            ["tmux", "has-session", "-t", f"={session}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        ).returncode == 0

    log_path = None
    if not has_session():
        data_env = Path(env.get("BOOSTER_DATA_ENV", str(repo_root / ".venv_data_collection"))).expanduser()
        if not (data_env / "bin/python").is_file():
            raise RuntimeError(f"Missing collector environment: {data_env}; run bash scripts/install_env.sh --role collector")
        log_path = Path(tempfile.mkdtemp(prefix="booster-vla-console-")) / "console.log"
        names = {
            "ROBOT_IP", "TASK_PROMPT", "DATASET_NAME", "BOOSTER_DATA_ENV",
            "T2_VLA_RECORD_EVENT_BIND", "T2_VLA_RECORD_WEB_BIND", "T2_VLA_RECORD_WEB_PORT",
            "T2_VLA_MONITOR_URL", "T2_MODEL_SELECTION", "T2_VLA_RECORD_ROOT", "T2_ROBOT_OBS_PORT",
        }
        forwarded = {name: env.get(name, "") for name in names}
        command = shlex.join([
            "env", *(f"{name}={value}" for name, value in sorted(forwarded.items())),
            "bash", str(repo_root / "scripts/data_collection/run_vla_exporter.sh"),
        ])
        command = f"exec {command} >>{shlex.quote(str(log_path))} 2>&1"
        result = subprocess.run(
            ["tmux", "new-session", "-d", "-s", session, "-n", "console", "-c", str(repo_root), command],
            capture_output=True, text=True, check=False,
        )
        if result.returncode and not has_session():
            raise RuntimeError(f"Cannot start VLA console: {result.stderr.strip()}")
        print(f"VLA console log: {log_path}", flush=True)

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if probe_console(host, port, expected, dataset_name):
            print(f"VLA console ready: http://{host}:{port}/ (tmux: {session})", flush=True)
            return
        if not has_session():
            details = "" if log_path is None else log_path.read_text(errors="replace")[-6000:]
            raise RuntimeError(f"VLA console exited before becoming ready.\n{details}")
        time.sleep(0.2)
    raise RuntimeError(
        f"VLA console startup timed out; inspect tmux session {session}"
        + (f" and {log_path}" if log_path else "")
        + ". The console was not killed; pending writes are preserved."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()
    try:
        ensure_console(Path(__file__).resolve().parents[2], args.session, timeout_s=args.timeout)
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"VLA console startup failed: {error}\n")
    return 0
