#!/usr/bin/env python3
"""Convert this repository's LeRobot v3 recordings to v2.1 without modifying them."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import shutil
from typing import Any

import pyarrow.parquet as pq


V21_DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
V21_VIDEO_PATH = (
    "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
)


def read_episode_records(source: Path) -> list[dict[str, Any]]:
    episode_files = sorted((source / "meta/episodes").glob("chunk-*/file-*.parquet"))
    if not episode_files:
        raise FileNotFoundError(
            f"No v3 episode metadata found in {source / 'meta/episodes'}"
        )
    records = [row for path in episode_files for row in pq.read_table(path).to_pylist()]
    records.sort(key=lambda row: int(row["episode_index"]))
    indices = [int(row["episode_index"]) for row in records]
    if indices != list(range(len(records))):
        raise ValueError("Episode indices must be contiguous and start at zero")
    return records


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_episode_stats(record: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in record.items():
        if not key.startswith("stats/"):
            continue
        parts = key.split("/")[1:]
        current = result
        for part in parts[:-1]:
            current = current.setdefault(part, {})
        current[parts[-1]] = value
    return result


def convert_data(
    source: Path,
    destination: Path,
    source_info: dict[str, Any],
    records: list[dict[str, Any]],
    chunk_size: int,
) -> None:
    source_template = source_info.get("data_path")
    if not source_template:
        raise ValueError("LeRobot v3 info.json is missing data_path")

    groups: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for record in records:
        key = (int(record["data/chunk_index"]), int(record["data/file_index"]))
        groups.setdefault(key, []).append(record)

    for (chunk_index, file_index), file_records in groups.items():
        source_path = source / source_template.format(
            chunk_index=chunk_index, file_index=file_index
        )
        if not source_path.is_file():
            raise FileNotFoundError(f"Missing v3 data file: {source_path}")
        table = pq.read_table(source_path)
        file_records.sort(key=lambda row: int(row["dataset_from_index"]))
        file_offset = int(file_records[0]["dataset_from_index"])
        for record in file_records:
            episode_index = int(record["episode_index"])
            start = int(record["dataset_from_index"]) - file_offset
            stop = int(record["dataset_to_index"]) - file_offset
            if start < 0 or stop <= start or stop > table.num_rows:
                raise ValueError(f"Invalid frame range for episode {episode_index}")
            episode_table = table.slice(start, stop - start)
            if "episode_index" in episode_table.column_names:
                values = set(episode_table["episode_index"].to_pylist())
                if values != {episode_index}:
                    raise ValueError(
                        f"Episode index mismatch in source parquet: {episode_index}"
                    )
            output_path = destination / V21_DATA_PATH.format(
                episode_chunk=episode_index // chunk_size,
                episode_index=episode_index,
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(episode_table, output_path, compression="zstd")


def convert_videos(
    source: Path,
    destination: Path,
    source_info: dict[str, Any],
    records: list[dict[str, Any]],
    video_keys: list[str],
    chunk_size: int,
) -> None:
    if not video_keys:
        return
    source_template = source_info.get("video_path")
    if not source_template:
        raise ValueError("Video features are present but info.json has no video_path")
    fps = float(source_info["fps"])

    seen_sources: set[tuple[str, int, int]] = set()
    for record in records:
        episode_index = int(record["episode_index"])
        length = int(record["length"])
        for video_key in video_keys:
            chunk_key = f"videos/{video_key}/chunk_index"
            file_key = f"videos/{video_key}/file_index"
            if chunk_key not in record or file_key not in record:
                raise ValueError(
                    f"Episode {episode_index} has no video reference for {video_key}"
                )
            chunk_index, file_index = int(record[chunk_key]), int(record[file_key])
            source_id = (video_key, chunk_index, file_index)
            if source_id in seen_sources:
                raise ValueError(
                    "A v3 video is shared by multiple episodes; this converter "
                    "supports the per-episode videos written by this repository"
                )
            seen_sources.add(source_id)
            start = float(record.get(f"videos/{video_key}/from_timestamp", 0.0))
            end = float(
                record.get(f"videos/{video_key}/to_timestamp", length / fps)
            )
            expected_duration = length / fps
            if abs(start) > 1e-6 or abs(end - expected_duration) > 1e-3:
                raise ValueError(
                    f"Episode {episode_index} video is not a full per-episode file; "
                    "video clipping is not supported"
                )
            source_path = source / source_template.format(
                video_key=video_key,
                chunk_index=chunk_index,
                file_index=file_index,
            )
            if not source_path.is_file():
                raise FileNotFoundError(f"Missing v3 video file: {source_path}")
            output_path = destination / V21_VIDEO_PATH.format(
                episode_chunk=episode_index // chunk_size,
                video_key=video_key,
                episode_index=episode_index,
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, output_path)


def copy_ancillary_files(source: Path, destination: Path) -> None:
    for child in source.iterdir():
        if child.name in {"data", "meta", "videos"}:
            continue
        target = destination / child.name
        if child.is_dir():
            shutil.copytree(child, target)
        else:
            shutil.copy2(child, target)


def convert_dataset(source: Path, destination: Path) -> None:
    source = source.expanduser().resolve()
    destination = destination.expanduser().resolve()
    if not source.is_dir():
        raise NotADirectoryError(f"Dataset directory does not exist: {source}")
    if source == destination or source in destination.parents:
        raise ValueError("Output must not be the source directory or inside it")
    if destination.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite: {destination}"
        )

    info_path = source / "meta/info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing dataset metadata: {info_path}")
    source_info = json.loads(info_path.read_text(encoding="utf-8"))
    if source_info.get("codebase_version") != "v3.0":
        raise ValueError(
            "Expected LeRobot v3.0, got "
            f"{source_info.get('codebase_version', 'unknown')}"
        )

    records = read_episode_records(source)
    features = source_info.get("features", {})
    video_keys = [
        key for key, feature in features.items() if feature.get("dtype") == "video"
    ]
    chunk_size = int(source_info.get("chunks_size", 1000))
    if chunk_size < 1:
        raise ValueError(f"Invalid chunks_size: {chunk_size}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir()
    try:
        copy_ancillary_files(source, destination)
        shutil.copytree(source / "meta", destination / "meta")
        for name in (
            "tasks.parquet",
            "episodes",
            "tasks.jsonl",
            "episodes.jsonl",
            "episodes_stats.jsonl",
        ):
            path = destination / "meta" / name
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()

        tasks_path = source / "meta/tasks.parquet"
        if not tasks_path.is_file():
            raise FileNotFoundError(f"Missing task metadata: {tasks_path}")
        task_rows = pq.read_table(tasks_path).to_pylist()
        task_rows.sort(key=lambda row: int(row["task_index"]))
        write_jsonl(destination / "meta/tasks.jsonl", task_rows)

        legacy_episodes = []
        episode_stats_rows = []
        for record in records:
            legacy_episodes.append(
                {
                    key: value
                    for key, value in record.items()
                    if not key.startswith(("data/", "videos/", "stats/", "meta/"))
                    and key not in {"dataset_from_index", "dataset_to_index"}
                }
            )
            episode_stats_rows.append(
                {
                    "episode_index": int(record["episode_index"]),
                    "stats": build_episode_stats(record),
                }
            )
        write_jsonl(destination / "meta/episodes.jsonl", legacy_episodes)
        write_jsonl(destination / "meta/episodes_stats.jsonl", episode_stats_rows)

        converted_info = copy.deepcopy(source_info)
        converted_info["codebase_version"] = "v2.1"
        converted_info["data_path"] = V21_DATA_PATH
        converted_info["video_path"] = V21_VIDEO_PATH if video_keys else None
        converted_info.pop("data_files_size_in_mb", None)
        converted_info.pop("video_files_size_in_mb", None)
        for feature in converted_info.get("features", {}).values():
            if feature.get("dtype") != "video":
                feature.pop("fps", None)
        converted_info["total_episodes"] = len(records)
        converted_info["total_chunks"] = math.ceil(len(records) / chunk_size)
        converted_info["total_videos"] = len(records) * len(video_keys)
        (destination / "meta/info.json").write_text(
            json.dumps(converted_info, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )

        convert_data(source, destination, source_info, records, chunk_size)
        convert_videos(
            source, destination, source_info, records, video_keys, chunk_size
        )
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise

    print(f"Converted {len(records)} episodes to LeRobot v2.1: {destination}")
    print(f"Original dataset unchanged: {source}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a local T2 LeRobot v3.0 dataset to v2.1 without "
            "overwriting it."
        )
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="Source v3.0 dataset directory"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="New v2.1 dataset directory (default: <input>_v2.1)",
    )
    args = parser.parse_args()
    output = args.output or args.input.with_name(f"{args.input.name}_v2.1")
    convert_dataset(args.input, output)


if __name__ == "__main__":
    main()
