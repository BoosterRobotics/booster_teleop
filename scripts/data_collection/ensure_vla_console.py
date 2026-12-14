#!/usr/bin/env python3
"""Internal console startup hook used by the existing GPU-host VLA launcher."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from booster_deploy.data_collection.console_startup import main


if __name__ == "__main__":
    raise SystemExit(main())
