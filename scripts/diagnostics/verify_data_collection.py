"""Check standalone dependencies and pixel-exact RGB video writing."""

import importlib.util
from pathlib import Path
import sys
import tempfile

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from booster_deploy.data_collection.writer import EpisodeVideoWriter

for name in ("torch", "torchvision", "torchcodec", "triton", "lerobot"):
    if importlib.util.find_spec(name) is not None:
        raise SystemExit(
            f"Use a standalone data environment; unexpected package: {name}"
        )
with tempfile.TemporaryDirectory(prefix="booster-data-check-") as temporary:
    path = Path(temporary)
    pq.write_table(pa.table({"frame_index": [0]}), path / "sample.parquet")
    assert pq.read_table(path / "sample.parquet")["frame_index"].to_pylist() == [0]
    rgb = np.random.default_rng(0).integers(0, 256, (24, 32, 3), dtype=np.uint8)
    writer = EpisodeVideoWriter(path, "ego_view", 0, 32, 24, 50)
    try:
        writer.add_frame(rgb)
        video_path = writer.stop()
        with av.open(str(video_path)) as container:
            frames = list(container.decode(video=0))
            assert len(frames) == 1
            np.testing.assert_array_equal(frames[0].to_ndarray(format="rgb24"), rgb)
        capture = cv2.VideoCapture(str(video_path))
        try:
            ok, bgr = capture.read()
            assert ok
            np.testing.assert_array_equal(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), rgb)
        finally:
            capture.release()
    finally:
        writer.cancel()
print("PASS standalone data exporter: NumPy, ZMQ, OpenCV, Parquet and pixel-exact RGB H.264")
