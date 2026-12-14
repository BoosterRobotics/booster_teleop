"""Robot-side client for model selection in the host's existing console."""

import argparse
from dataclasses import asdict
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import secrets
import sys
import time
from urllib.parse import urlparse

from booster_deploy.data_collection.model_selection import PROFILES, validate_model_files


def request_console(url, body):
    origin = urlparse(url)
    if origin.scheme != "http" or not origin.hostname or origin.path not in {"", "/"} or origin.query or origin.fragment or origin.username or origin.password:
        raise ValueError("Console URL must be an HTTP origin")
    connection = HTTPConnection(origin.hostname, origin.port or 80, timeout=5)
    try:
        connection.request("POST", "/api/deployment/robot", json.dumps(body),
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        payload = json.loads(response.read(16385))
        if response.status != 200:
            raise ValueError(payload.get("error", f"Console returned HTTP {response.status}"))
        return payload
    finally:
        connection.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("vla",), default="vla")
    parser.add_argument("--console-url", required=True)
    parser.add_argument("--ticket-file", required=True)
    parser.add_argument("--report", choices=("failed", "stopped"))
    args = parser.parse_args(argv)
    ticket_file = Path(args.ticket_file)
    if args.report:
        try:
            ticket = ticket_file.read_text().strip()
            request_console(args.console_url, {"action": args.report, "ticket": ticket})
        except (OSError, HTTPException, ValueError) as error:
            print(f"Console status report failed: {error}", file=sys.stderr)
            return 1
        return 0
    root = Path(__file__).resolve().parents[2]
    available = {}
    for profile in PROFILES:
        if "vla" not in profile.modes:
            continue
        try:
            validate_model_files(root, profile)
            available[profile.key] = None
        except (OSError, ValueError) as error:
            available[profile.key] = str(error)
    ticket = secrets.token_hex(32)
    descriptor = os.open(ticket_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        stream.write(ticket)
    print(f"Choose the VLA model in the shared console: {args.console_url}/", file=sys.stderr, flush=True)
    action = "register"
    last_warning = -float("inf")
    try:
        while True:
            try:
                result = request_console(args.console_url, {"action": action, "ticket": ticket, "profiles": available})
                action = "poll"
                if result["phase"] in {"starting", "running"} and result.get("profile"):
                    selected = next((profile for profile in PROFILES
                                     if "vla" in profile.modes and profile.key == result["profile"].get("key")), None)
                    if selected is None or json.loads(json.dumps(asdict(selected))) != result["profile"] or available[selected.key] is not None:
                        raise ValueError("Console selected an unavailable or invalid robot model")
                    print(f"{selected.key}\t{selected.task}\t{selected.model_path}", flush=True)
                    return 0
                if result["phase"] == "failed":
                    raise ValueError("Console deployment failed; restart the robot launcher")
            except (OSError, HTTPException) as error:
                if time.monotonic() - last_warning >= 5:
                    print(f"Waiting for host console: {error}", file=sys.stderr, flush=True)
                    last_warning = time.monotonic()
            time.sleep(.5)
    except KeyboardInterrupt:
        return 130
    except (ValueError, KeyError) as error:
        print(str(error), file=sys.stderr)
        return 2
