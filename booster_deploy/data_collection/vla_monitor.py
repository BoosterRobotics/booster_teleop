"""Bounded HTTP access to the VLA adapter's status and control API."""

import json
import time
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from typing import Any
from urllib.parse import urlparse


def validate_http_origin(value: str) -> str:
    parsed = urlparse(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.port == 0
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("URL must be an HTTP(S) origin without credentials")
    return value.rstrip("/")


def validate_monitor_url(value: str) -> str:
    return validate_http_origin(value)


class JsonApiClient:
    paths = frozenset({"/api/status", "/api/control"})

    def __init__(self, url: str) -> None:
        self.url = validate_http_origin(url)

    def request(self, path: str, body: dict[str, Any] | None = None, *, timeout_s: float = 1.5) -> tuple[int, dict[str, Any]]:
        if path not in self.paths:
            raise ValueError("unsupported API path")
        parsed = urlparse(self.url)
        connection_type = HTTPSConnection if parsed.scheme == "https" else HTTPConnection
        connection = connection_type(parsed.hostname, parsed.port, timeout=timeout_s)
        try:
            connection.request(
                "GET" if body is None else "POST", path,
                body=None if body is None else json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "Accept": "application/json"},
            )
            response = connection.getresponse()
            payload = response.read(131073)
            if len(payload) > 131072:
                raise ValueError("API response exceeds 128 KiB")
            result = json.loads(payload)
            if not isinstance(result, dict):
                raise HTTPException("expected a JSON object")
            return response.status, result
        finally:
            connection.close()

class TeleopDashboardClient(JsonApiClient):
    paths = JsonApiClient.paths | {"/api/checkpoints"}
    def shutdown(self, *, timeout_s: float = 180.0) -> None:
        status, result = self.request("/api/control", {"action": "shutdown_stack"})
        if status != 200 or not result.get("ok"):
            raise RuntimeError(result.get("error", "Robot shutdown request failed"))
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            status, snapshot = self.request("/api/status")
            if status != 200:
                raise RuntimeError(f"Robot shutdown status returned HTTP {status}")
            shutdown = snapshot.get("shutdown") or {}
            if shutdown.get("phase") == "closed":
                return
            if shutdown.get("phase") == "failed":
                raise RuntimeError(shutdown.get("detail") or "Robot shutdown failed")
            time.sleep(0.25)
        raise TimeoutError("Robot shutdown is still pending; inspect the robot dashboard")


class VlaMonitorClient(JsonApiClient):
    paths = frozenset({"/api/status", "/api/prompt", "/api/robot"})

    def snapshot(self) -> dict[str, Any]:
        snapshot = {}
        for name, path in (("status", "/api/status"), ("prompt", "/api/prompt"), ("robot", "/api/robot")):
            status, payload = self.request(path)
            if status != 200:
                raise ValueError(f"VLA {name} returned HTTP {status}")
            snapshot[name] = payload
        return snapshot
