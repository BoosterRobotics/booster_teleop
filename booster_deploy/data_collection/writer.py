"""Torch-free LeRobot v3 writer for upper-computer data collection."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CHUNK_SIZE = 1000
QUANTILES = (0.01, 0.10, 0.50, 0.90, 0.99)


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(value, encoding="utf-8")
        _publish_file(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _publish_file(temporary: Path, destination: Path) -> None:
    with temporary.open("rb") as source:
        os.fsync(source.fileno())
    os.replace(temporary, destination)
    descriptor = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_parquet(table: pa.Table, path: Path, **kwargs: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        pq.write_table(table, temporary, **kwargs)
        _publish_file(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _stats(values: np.ndarray) -> dict[str, list[float] | list[int]]:
    array = np.asarray(values)
    if array.ndim == 1:
        array = array[:, None]
    numeric = array.astype(np.float64, copy=False)
    result: dict[str, list[float] | list[int]] = {
        "min": np.min(numeric, axis=0).tolist(),
        "max": np.max(numeric, axis=0).tolist(),
        "mean": np.mean(numeric, axis=0).tolist(),
        "std": np.std(numeric, axis=0).tolist(),
        "count": [int(numeric.shape[0])],
    }
    for quantile in QUANTILES:
        result[f"q{int(quantile * 100):02d}"] = np.quantile(
            numeric, quantile, axis=0
        ).tolist()
    return result


class EpisodeVideoWriter:
    """Incrementally encode decoded RGB as lossless RGB H.264."""

    def __init__(
        self,
        root: Path,
        key: str,
        episode_index: int,
        width: int,
        height: int,
        fps: int,
    ) -> None:
        safe_key = key.replace(".", "_")
        self._temporary_root = Path(
            tempfile.mkdtemp(prefix=f".t2_{safe_key}_{episode_index:06d}.", dir=root)
        )
        self.path = self._temporary_root / "episode.mp4"
        self.width, self.height, self.fps = width, height, fps
        self._container: Any = None
        self._stream: Any = None
        self._error: Exception | None = None
        self._frame_count = 0
        self._closed = False
        self._cancelled = False

    def add_frame(self, frame: np.ndarray) -> None:
        """Encode RGB directly without a second JPEG or raw-frame disk spool."""
        if self._error is not None:
            raise RuntimeError("video encoding previously failed") from self._error
        if self._closed:
            raise RuntimeError("video writer is closed")
        value = np.asarray(frame)
        if value.shape != (self.height, self.width, 3) or value.dtype != np.uint8:
            raise ValueError(
                f"video frame must be uint8 {(self.height, self.width, 3)}, got {value.dtype} {value.shape}"
            )
        try:
            if self._container is None:
                self._container = av.open(str(self.path), mode="w")
                self._stream = self._container.add_stream("libx264rgb", rate=self.fps)
                self._stream.width = self.width
                self._stream.height = self.height
                self._stream.pix_fmt = "rgb24"
                self._stream.codec_context.thread_count = min(6, os.cpu_count() or 1)
                self._stream.options = {"crf": "0", "preset": "fast"}
            image = av.VideoFrame.from_ndarray(
                np.ascontiguousarray(value), format="rgb24"
            )
            for packet in self._stream.encode(image):
                self._container.mux(packet)
            self._frame_count += 1
        except Exception as error:
            self._error = error
            raise

    def stop(self) -> Path:
        if self._error is not None:
            raise RuntimeError("video encoding previously failed") from self._error
        if self._cancelled:
            raise RuntimeError("video writer was cancelled")
        if self._closed:
            return self.path
        if self._frame_count == 0:
            raise ValueError("cannot save an empty video")
        try:
            for packet in self._stream.encode():
                self._container.mux(packet)
            self._container.close()
            self._container = None
            self._closed = True
        except Exception as error:
            self._error = error
            raise
        return self.path

    def cancel(self) -> None:
        self._closed = True
        self._cancelled = True
        try:
            if self._container is not None:
                self._container.close()
                self._container = None
        finally:
            shutil.rmtree(self._temporary_root, ignore_errors=True)


@dataclass
class _MetadataView:
    features: dict[str, dict[str, Any]]
    total_episodes: int = 0
    total_frames: int = 0

    @property
    def shapes(self) -> dict[str, tuple[int, ...]]:
        return {key: tuple(value["shape"]) for key, value in self.features.items()}

    @property
    def video_keys(self) -> list[str]:
        return [
            key for key, value in self.features.items() if value["dtype"] == "video"
        ]


class T2Dataset:
    """Small append-only LeRobot v3 writer with no LeRobot/Torch import."""

    def __init__(
        self,
        *,
        root: Path,
        fps: int,
        features: dict[str, dict[str, Any]],
        robot_type: str,
    ) -> None:
        self.root = Path(root)
        self.fps = int(fps)
        self.features = dict(features)
        scalar_int = {"dtype": "int64", "shape": (1,), "names": None}
        self.features.update(
            {
                "timestamp": {"dtype": "float32", "shape": (1,), "names": None},
                "frame_index": scalar_int,
                "episode_index": scalar_int,
                "index": scalar_int,
                "task_index": scalar_int,
            }
        )
        for feature in self.features.values():
            if feature["dtype"] != "video":
                continue
            height, width, channels = feature["shape"]
            feature.setdefault(
                "info",
                {
                    "video.height": height,
                    "video.width": width,
                    "video.codec": "h264",
                    "video.pix_fmt": "gbrp",
                    "video.encoder": "libx264rgb",
                    "video.lossless": True,
                    "video.fps": self.fps,
                    "video.channels": channels,
                    "has_audio": False,
                    "video.video_backend": "pyav",
                    "is_depth_map": False,
                },
            )
        self.robot_type = robot_type
        self.meta = _MetadataView(self.features)
        self._extra_info: dict[str, Any] = {}
        self._tasks: list[str] = []
        self._episode_rows: list[dict[str, Any]] = []
        self._global_values: dict[str, list[np.ndarray]] = {}
        self.root.mkdir(parents=True, exist_ok=False)
        (self.root / "meta").mkdir()
        self.episode_buffer = self.create_episode_buffer()
        self._video_writers = self._create_video_writers()
        self._write_metadata()

    @classmethod
    def create(cls, **kwargs: Any) -> T2Dataset:
        return cls(
            root=Path(kwargs["root"]),
            fps=int(kwargs["fps"]),
            features=kwargs["features"],
            robot_type=str(kwargs.get("robot_type", "booster_t2_eqds")),
        )

    def create_episode_buffer(self) -> dict[str, Any]:
        buffer: dict[str, Any] = {
            "size": 0,
            "task": [],
            "timestamp": [],
            "frame_index": [],
            "episode_index": self.meta.total_episodes,
        }
        reserved = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
        for key in self.features:
            if key not in reserved:
                buffer[key] = []
        return buffer

    def _create_video_writers(self) -> dict[str, EpisodeVideoWriter]:
        writers = {}
        for key in self.meta.video_keys:
            height, width, channels = self.meta.shapes[key]
            if channels != 3:
                raise ValueError(f"only RGB video is supported: {key}")
            writers[key] = EpisodeVideoWriter(
                self.root, key, self.meta.total_episodes, width, height, self.fps
            )
        return writers

    def set_extra_info(self, values: dict[str, Any]) -> None:
        self._extra_info = dict(values)
        self.persist_extra_info()

    def persist_extra_info(self) -> None:
        self._write_info()

    def add_frame(self, frame: dict[str, Any]) -> None:
        reserved = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
        expected = set(self.features) - reserved
        supplied = set(frame) - {"task", "timestamp"}
        if supplied != expected:
            raise ValueError(
                f"frame feature mismatch: missing={sorted(expected - supplied)}, extra={sorted(supplied - expected)}"
            )
        frame_index = int(self.episode_buffer["size"])
        self.episode_buffer["frame_index"].append(frame_index)
        self.episode_buffer["timestamp"].append(
            float(frame.get("timestamp", frame_index / self.fps))
        )
        self.episode_buffer["task"].append(str(frame["task"]))
        for key in expected:
            feature = self.features[key]
            value = frame[key]
            if feature["dtype"] == "video":
                self._video_writers[key].add_frame(value)
            else:
                array = np.asarray(value)
                shape = tuple(feature["shape"])
                if array.shape != shape:
                    raise ValueError(
                        f"{key} must have shape {shape}, got {array.shape}"
                    )
                self.episode_buffer[key].append(array.copy())
        self.episode_buffer["size"] += 1

    @staticmethod
    def _arrow_array(values: np.ndarray, dtype: str) -> pa.Array:
        if values.ndim == 1:
            if dtype == "bool":
                return pa.array(values, type=pa.bool_())
            if dtype.startswith("int"):
                return pa.array(values, type=pa.int64())
            return pa.array(values, type=pa.float32())
        flat_type = pa.int64() if dtype.startswith("int") else pa.float32()
        return pa.FixedSizeListArray.from_arrays(
            pa.array(values.reshape(-1), type=flat_type), values.shape[1]
        )

    def _episode_table(
        self, task_indices: np.ndarray
    ) -> tuple[pa.Table, dict[str, Any]]:
        length = int(self.episode_buffer["size"])
        episode_index = self.meta.total_episodes
        columns: dict[str, pa.Array] = {}
        episode_stats: dict[str, Any] = {}
        for key, feature in self.features.items():
            if feature["dtype"] == "video":
                continue
            if key == "timestamp":
                values = np.asarray(self.episode_buffer["timestamp"], dtype=np.float32)
            elif key == "frame_index":
                values = np.arange(length, dtype=np.int64)
            elif key == "episode_index":
                values = np.full(length, episode_index, dtype=np.int64)
            elif key == "index":
                values = np.arange(
                    self.meta.total_frames,
                    self.meta.total_frames + length,
                    dtype=np.int64,
                )
            elif key == "task_index":
                values = task_indices.astype(np.int64)
            else:
                values = np.stack(self.episode_buffer[key])
                if tuple(feature["shape"]) == (1,):
                    values = values.reshape(length)
            columns[key] = self._arrow_array(values, feature["dtype"])
            episode_stats[key] = _stats(values)
            self._global_values.setdefault(key, []).append(np.asarray(values))
        return pa.Table.from_pydict(columns), episode_stats

    def save_episode(self, *, discarded: bool = False) -> int:
        length = int(self.episode_buffer["size"])
        if length < 1:
            raise ValueError("cannot save an empty episode")
        episode_index = self.meta.total_episodes
        tasks = list(dict.fromkeys(self.episode_buffer["task"]))
        for task in tasks:
            if task not in self._tasks:
                self._tasks.append(task)
        task_indices = np.asarray(
            [self._tasks.index(task) for task in self.episode_buffer["task"]]
        )
        table, episode_stats = self._episode_table(task_indices)
        chunk_index, file_index = divmod(episode_index, CHUNK_SIZE)
        data_path = (
            self.root / f"data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
        )
        data_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_parquet(table, data_path, compression="zstd")

        episode_row: dict[str, Any] = {
            "episode_index": episode_index,
            "tasks": tasks,
            "length": length,
            "data/chunk_index": chunk_index,
            "data/file_index": file_index,
            "dataset_from_index": self.meta.total_frames,
            "dataset_to_index": self.meta.total_frames + length,
        }
        for key, writer in self._video_writers.items():
            destination = (
                self.root
                / f"videos/{key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            _publish_file(writer.stop(), destination)
            writer.cancel()
            episode_row.update(
                {
                    f"videos/{key}/chunk_index": chunk_index,
                    f"videos/{key}/file_index": file_index,
                    f"videos/{key}/from_timestamp": 0.0,
                    f"videos/{key}/to_timestamp": length / self.fps,
                }
            )
        for key, values in episode_stats.items():
            for statistic, value in values.items():
                episode_row[f"stats/{key}/{statistic}"] = value
        self._episode_rows.append(episode_row)
        self.meta.total_episodes += 1
        self.meta.total_frames += length
        if discarded:
            self._extra_info.setdefault("discarded_episode_indices", []).append(
                episode_index
            )
        self._write_metadata()
        self.episode_buffer = self.create_episode_buffer()
        self._video_writers = self._create_video_writers()
        return length

    def cancel_episode(self) -> None:
        for writer in self._video_writers.values():
            writer.cancel()
        self.episode_buffer = self.create_episode_buffer()
        self._video_writers = self._create_video_writers()

    def _write_info(self) -> None:
        info = {
            "codebase_version": "v3.0",
            "fps": self.fps,
            "features": self.features,
            "total_episodes": self.meta.total_episodes,
            "total_frames": self.meta.total_frames,
            "total_tasks": len(self._tasks),
            "chunks_size": CHUNK_SIZE,
            "data_files_size_in_mb": 1.0e-6,
            "video_files_size_in_mb": 1.0e-6,
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "robot_type": self.robot_type,
            "splits": {"train": f"0:{self.meta.total_episodes}"},
        }
        info.update(self._extra_info)
        _atomic_json(self.root / "meta/info.json", info)

    def _write_metadata(self) -> None:
        task_table = pa.Table.from_pydict(
            {
                "task_index": np.arange(len(self._tasks), dtype=np.int64),
                "task": self._tasks,
            }
        )
        _atomic_parquet(task_table, self.root / "meta/tasks.parquet")
        if self._episode_rows:
            episode_path = self.root / "meta/episodes/chunk-000/file-000.parquet"
            episode_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_parquet(
                pa.Table.from_pylist(self._episode_rows),
                episode_path,
                compression="zstd",
            )
        aggregate = {
            key: _stats(np.concatenate(values, axis=0))
            for key, values in self._global_values.items()
        }
        _atomic_json(self.root / "meta/stats.json", aggregate)
        self._write_info()

    def finalize(self) -> None:
        for writer in self._video_writers.values():
            writer.cancel()
        self._write_metadata()
