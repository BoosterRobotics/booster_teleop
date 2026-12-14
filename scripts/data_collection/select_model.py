#!/usr/bin/env python3
"""Wait for model selection in the host console; never start a web server."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from booster_deploy.data_collection.console_robot import main


if __name__ == "__main__":
    raise SystemExit(main())
