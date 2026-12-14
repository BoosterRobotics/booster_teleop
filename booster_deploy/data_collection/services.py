"""Manage only the optional observer panes of an existing teleoperation session."""

from __future__ import annotations

import json
import queue
import re
import shlex
import subprocess
import threading
from typing import Any


SERVICE_GROUPS = {"viser": ("robot_viewer", "human_viewer"), "bridge": ("bridge",)}


def _tmux(*arguments: str) -> str:
    result = subprocess.run(
        ["tmux", *arguments], capture_output=True, text=True, timeout=5, check=True
    )
    return result.stdout.strip()


def manage_services(session: str, operation: str) -> dict[str, str]:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", session):
        raise ValueError("invalid tmux session")
    if operation not in {"status", "start_viser", "stop_viser", "start_bridge", "stop_bridge"}:
        raise ValueError("unsupported service operation")
    target = f"={session}:"
    panes = set(_tmux("list-panes", "-s", "-t", f"={session}", "-F", "#{pane_id}").splitlines())
    configured: dict[str, tuple[str, str, str]] = {}
    input_path = _tmux("show-options", "-qv", "-t", target, "@booster_input_path")
    for members in SERVICE_GROUPS.values():
        for name in members:
            prefix = f"@booster_service_{name}"
            pane = _tmux("show-options", "-qv", "-t", target, f"{prefix}_pane")
            if not pane:
                continue
            command = _tmux("show-options", "-v", "-t", target, f"{prefix}_command")
            enabled = _tmux("show-options", "-v", "-t", target, f"{prefix}_enabled")
            if pane not in panes or not re.fullmatch(r"%\d+", pane) or not command:
                raise RuntimeError(f"invalid optional service pane: {name}")
            configured[name] = pane, command, enabled
    if operation != "status":
        verb, group = operation.split("_", 1)
        for name in SERVICE_GROUPS[group]:
            if name not in configured:
                continue
            pane, command, enabled = configured[name]
            if name == "robot_viewer":
                wanted = "1" if verb == "start" else "0"
                _tmux("set-option", "-t", target, "@booster_checkpoint_robot_viewer_wanted", wanted)
                if input_path == "smpl" and verb == "start":
                    continue
            dead = _tmux("display-message", "-p", "-t", pane, "#{pane_dead}") == "1"
            if verb == "start" and (dead or enabled != "1"):
                _tmux("respawn-pane", "-k", "-t", pane, command)
            elif verb == "stop" and (not dead or enabled == "1"):
                _tmux("respawn-pane", "-k", "-t", pane, "exec true")
            enabled = "1" if verb == "start" else "0"
            _tmux("set-option", "-t", target, f"@booster_service_{name}_enabled", enabled)
            if name == "robot_viewer":
                _tmux("set-option", "-t", target, "@booster_viewer_robot_cmd", command if enabled == "1" else "exec true")
            configured[name] = pane, command, enabled
    result: dict[str, str] = {}
    for group, members in SERVICE_GROUPS.items():
        states = []
        for name in members:
            if name == "robot_viewer" and input_path == "smpl":
                continue
            if name not in configured:
                continue
            pane, _command, enabled = configured[name]
            dead = _tmux("display-message", "-p", "-t", pane, "#{pane_dead}") == "1"
            states.append("stopped" if enabled != "1" else ("error" if dead else "running"))
        if not states:
            result[group] = "unavailable"
        else:
            result[group] = states[0] if len(set(states)) == 1 else "partial"
    return result


class RobotServices:
    def __init__(self, *, target: str | None, control_socket: str | None, session: str | None) -> None:
        self.available = bool(target and control_socket and session)
        self._target = target
        self._socket = control_socket
        self._session = session
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "available": self.available, "busy": False, "error": None,
            "viser": "unknown", "bridge": "unknown",
        }
        self._requests: queue.Queue[str | None] = queue.Queue(maxsize=1)
        self._results: queue.Queue[tuple[str, bool]] = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="t2-optional-services", daemon=True)

    def start(self) -> None:
        if self.available:
            self._thread.start()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def request(self, operation: str) -> bool:
        if operation not in {"start_viser", "stop_viser", "start_bridge", "stop_bridge", "teleop", "monitor", "collect"}:
            raise ValueError("unsupported service request")
        with self._lock:
            if not self.available or self._stop.is_set() or self._state["busy"]:
                return False
            self._state.update(busy=True, error=None)
            self._requests.put_nowait(operation)
        return True

    def poll_results(self) -> list[tuple[str, bool]]:
        results = []
        while True:
            try:
                results.append(self._results.get_nowait())
            except queue.Empty:
                return results

    def _remote(self, operation: str) -> dict[str, str]:
        target = shlex.quote(f"={self._session}:")
        command = (
            f"script=$(tmux show-options -v -t {target} @booster_service_script) "
            f'&& exec python3 "$script" {shlex.quote(str(self._session))} {shlex.quote(operation)}'
        )
        result = subprocess.run(
            ["ssh", "-S", str(self._socket), "-o", "ControlMaster=no", "-o", "BatchMode=yes",
             "-o", "ClearAllForwardings=yes", "-o", "ConnectTimeout=5", str(self._target), command],
            capture_output=True, text=True, timeout=20, check=False,
        )
        if result.returncode:
            raise RuntimeError((result.stderr or result.stdout).strip()[-512:] or "service command failed")
        state = json.loads(result.stdout)
        statuses = {"running", "stopped", "partial", "error", "unavailable"}
        if not isinstance(state, dict) or any(state.get(key) not in statuses for key in SERVICE_GROUPS):
            raise ValueError("invalid robot service status")
        return {key: state[key] for key in SERVICE_GROUPS}

    def _run(self) -> None:
        poll_interval = 0.0
        while not self._stop.is_set():
            try:
                operation = self._requests.get(timeout=poll_interval)
            except queue.Empty:
                operation = "status"
            poll_interval = 2.0
            if self._stop.is_set() or operation is None:
                break
            success = False
            try:
                operations = {
                    "teleop": ("stop_viser", "stop_bridge"),
                    "monitor": ("start_bridge", "start_viser"),
                    "collect": ("start_bridge",),
                }.get(operation, (operation,))
                for step in operations:
                    if self._stop.is_set():
                        raise RuntimeError("service control stopped")
                    state = self._remote(step)
                    with self._lock:
                        self._state.update(state, error=None)
                    if operation == "monitor" and step == "start_viser" and state["viser"] == "unavailable":
                        continue
                    if step.startswith("start_") and state[step[6:]] != "running":
                        raise RuntimeError(f"{step[6:]} did not start; inspect its tmux pane")
                success = True
            except Exception as error:
                with self._lock:
                    self._state.update(error=str(error)[:512], viser="unknown", bridge="unknown")
            finally:
                if operation != "status":
                    self._results.put((operation, success))
                    with self._lock:
                        self._state["busy"] = False

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            try:
                self._requests.put_nowait(None)
            except queue.Full:
                pass

    def close(self) -> None:
        self.stop()
        if self._thread.is_alive():
            self._thread.join()
