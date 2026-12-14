"""Deployment lifecycle owned by the persistent host console."""

from collections import deque
from dataclasses import asdict
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import threading
import time

from booster_deploy.data_collection.model_selection import PROFILES, model_profile, validate_model_files


class DeploymentConflict(ValueError):
    pass


class ConsoleDeployment:
    def __init__(self, *, root: Path, input_source="pico", config=None, remote=False):
        self.root = root
        self.input_source = input_source
        self.remote = remote
        self.config = config
        self.mode = "vla" if remote else "teleop"
        self.phase = "waiting_robot" if remote else "idle"
        self.selected = None
        self.error = None
        self._lock = threading.RLock()
        self._logs = deque(maxlen=80)
        self._process = None
        self._thread = None
        self._closed = False
        self._ticket = None
        self._available = {}
        self._last_seen = 0

    @classmethod
    def from_file(cls, root, filename, input_source):
        config = json.loads(Path(filename).read_text())
        command = config.get("command")
        if not isinstance(command, list) or not command or not all(isinstance(part, str) for part in command):
            raise ValueError("Invalid deployment command configuration")
        return cls(root=root, input_source=input_source, config=config)

    def snapshot(self):
        with self._lock:
            connected = not self.remote or self.phase == "starting" or time.monotonic() - self._last_seen < 10
            profiles = []
            for profile in PROFILES:
                if self.mode not in profile.modes:
                    continue
                reason = None
                try:
                    profile = model_profile(profile.key, mode=self.mode, input_source=self.input_source)
                    if self.remote:
                        reason = self._available.get(profile.key, "等待机器人提交模型检查结果")
                    else:
                        validate_model_files(self.root, profile)
                except (OSError, ValueError) as error:
                    reason = str(error)
                profiles.append({**asdict(profile), "available": reason is None, "reason": reason})
            default = (self.config or {}).get("default", "261120")
            return {"mode": self.mode, "input_source": "vla" if self.remote else self.input_source, "phase": self.phase,
                    "selected": self.selected, "error": self.error, "profiles": profiles,
                    "default": default, "logs": list(self._logs), "robot_connected": connected,
                    "can_launch": connected and self.phase in {"idle", "failed"} and not self._closed}

    def launch(self, key, console_mode="collection", *, before_start=None):
        with self._lock:
            state = self.snapshot()
            if not state["can_launch"]:
                raise DeploymentConflict("Deployment is busy, already running, or waiting for the robot")
            profile = model_profile(key, mode=self.mode, input_source=self.input_source)
            choice = next(item for item in state["profiles"] if item["key"] == key)
            if not choice["available"]:
                raise ValueError(choice["reason"])
            if console_mode not in {"teleop", "monitor", "collection"}:
                raise ValueError("Unsupported console mode")
            if before_start is not None:
                before_start()
            self.selected, self.error, self.phase = key, None, "starting"
            self._logs.clear()
            if not self.remote:
                command = [*self.config["command"], "--teleop-task", profile.task,
                           "--onnx-model-path", profile.model_path, "--mode", console_mode]
                self._thread = threading.Thread(target=self._run, args=(command,), daemon=True,
                                                name="console-deployment")
                self._thread.start()
            return self.snapshot()

    def _run(self, command):
        try:
            environment = dict(os.environ, BOOSTER_MODEL_SELECTION="off", BOOSTER_CONSOLE_DEPLOY_ONLY="1")
            with self._lock:
                if self._closed:
                    return
                self._process = subprocess.Popen(command, cwd=self.root, env=environment,
                                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                 text=True, errors="replace")
                process = self._process
            for line in process.stdout:
                with self._lock:
                    self._logs.append(line.rstrip()[-2000:])
            process.stdout.close()
            status = process.wait()
            with self._lock:
                self.phase = "running" if status == 0 else "failed"
                self.error = None if status == 0 else f"部署失败（退出码 {status}），请检查下方日志后重试。"
        except OSError as error:
            with self._lock:
                self.phase, self.error = "failed", str(error)

    def robot_request(self, body):
        with self._lock:
            if not self.remote:
                raise DeploymentConflict("This console is not configured for VLA deployment")
            ticket = body.get("ticket")
            if not isinstance(ticket, str) or len(ticket) != 64:
                raise ValueError("Expected a robot deployment ticket")
            if self._ticket is not None and not secrets.compare_digest(ticket, self._ticket):
                if time.monotonic() - self._last_seen < 10 or self.phase not in {"idle", "failed", "waiting_robot"}:
                    raise DeploymentConflict("Another robot deployment owns this console")
            action = body.get("action")
            if action == "register":
                if self.phase in {"starting", "running"} and ticket != self._ticket:
                    raise DeploymentConflict("Stop the current deployment first")
                available = body.get("profiles")
                if not isinstance(available, dict) or set(available) - {"261120"}:
                    raise ValueError("Invalid VLA model availability")
                if any(reason is not None and not isinstance(reason, str) for reason in available.values()):
                    raise ValueError("Invalid model check result")
                self._available = dict(available)
                if ticket != self._ticket:
                    self.selected, self.error = None, None
                self._ticket = ticket
                if self.phase in {"waiting_robot", "failed"}:
                    self.phase = "idle"
            elif ticket != self._ticket:
                raise DeploymentConflict("Unknown robot deployment ticket")
            elif action in {"failed", "stopped"}:
                self.phase = "failed"
                self.error = str(body.get("error") or "机器人部署已退出，请重新运行机器人启动脚本。")[:2000]
                self._available = {}
                self._ticket = None
            elif action != "poll":
                raise ValueError("Unsupported robot deployment action")
            self._last_seen = time.monotonic()
            profile = model_profile(self.selected, mode="vla") if self.selected else None
            return {"phase": self.phase, "profile": asdict(profile) if profile else None}

    def observe(self, metrics):
        with self._lock:
            age_ms = metrics.get("policy", {}).get("age_ms")
            if self.remote and self.phase in {"starting", "running"} and age_ms is not None and age_ms < 1000:
                self.phase = "running"
                self._last_seen = time.monotonic()

    def _signal_worker(self, process_id, signum):
        try:
            children = Path(f"/proc/{process_id}/task/{process_id}/children").read_text().split()
        except OSError:
            children = []
        for child in children:
            self._signal_worker(int(child), signum)
        try:
            os.kill(process_id, signum)
        except ProcessLookupError:
            pass

    def close(self):
        with self._lock:
            self._closed = True
            process = self._process
            if process is not None and process.poll() is None:
                self._signal_worker(process.pid, signal.SIGTERM)
        if self._thread is not None:
            self._thread.join(timeout=10)
            if self._thread.is_alive() and process is not None:
                self._signal_worker(process.pid, signal.SIGKILL)
                self._thread.join(timeout=2)
