#!/usr/bin/env python3
"""Start/stop optional observers without touching the teleoperation control panes."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from booster_deploy.data_collection.services import manage_services

if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: manage_services.py SESSION status|start_viser|stop_viser|start_bridge|stop_bridge")
    print(json.dumps(manage_services(sys.argv[1], sys.argv[2])))
