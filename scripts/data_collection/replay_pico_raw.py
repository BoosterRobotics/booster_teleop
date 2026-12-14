#!/usr/bin/env python3
"""Replay a recorded pre-retarget PICO episode to an isolated local simulator."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from booster_deploy.inputs.pico.replay import main


if __name__ == "__main__":
    main()
