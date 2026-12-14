#!/usr/bin/env python3
"""Print decoded PICO raw archive records as JSON Lines."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from booster_deploy.data_collection.pico_raw import read_pico_archive

KINDS = ("archive_event", "start", "stop", "metadata", "sdk", "body", "control")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="capture directory or packets.bin")
    parser.add_argument("--kind", choices=KINDS, help="show only this packet or archive event kind")
    args = parser.parse_args(argv)
    path = args.archive / "packets.bin" if args.archive.is_dir() else args.archive
    try:
        for wall_ns, mono_ns, packet in read_pico_archive(path):
            event = packet.get("archive_event")
            record_kind = "archive_event" if event is not None else packet.get("kind")
            if args.kind and args.kind not in {record_kind, event.get("kind") if event else None}:
                continue
            print(json.dumps({
                "collector_wall_ns": wall_ns,
                "collector_monotonic_ns": mono_ns,
                "packet": packet,
            }, ensure_ascii=False, allow_nan=False))
    except (OSError, UnicodeError, ValueError) as error:
        parser.exit(1, f"PICO raw reader: {error}\n")


if __name__ == "__main__":
    main()
