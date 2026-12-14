"""Export player-friendly, explicitly lossy previews without changing a dataset."""

from __future__ import annotations

import argparse
import html
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av


def export_preview(root: Path, output: Path, *, jobs: int = 2) -> dict:
    root, output = root.resolve(), output.resolve()
    if output == root or root in output.parents:
        raise ValueError("preview output must be outside the source dataset")
    if jobs < 1:
        raise ValueError("jobs must be positive")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to export previews")
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    sources = sorted((root / "videos").rglob("*.mp4"))
    if not sources:
        raise ValueError("dataset has no MP4 videos")
    output.mkdir(parents=True, exist_ok=False)

    def convert(source: Path) -> dict:
        relative = source.relative_to(root)
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.stem}.tmp.mp4")
        subprocess.run(
            [
                ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
                "-i", str(source), "-map", "0:v:0", "-an",
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p",
                "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-threads", "2",
                "-fps_mode", "passthrough", "-movflags", "+faststart", str(temporary),
            ],
            check=True,
        )
        with av.open(str(source)) as original:
            original_stream = original.streams.video[0]
            expected_frames = original_stream.frames
            expected_rate = original_stream.average_rate
        with av.open(str(temporary)) as container:
            stream = container.streams.video[0]
            count = 0
            for frame_index, frame in enumerate(container.decode(video=0)):
                if frame.pts is None or abs(float(frame.pts * frame.time_base) - frame_index / info["fps"]) > 1e-7:
                    raise ValueError(f"preview timestamp mismatch: {relative}")
                count += 1
            if (expected_frames and count != expected_frames) or stream.average_rate != expected_rate:
                raise ValueError(f"preview frame count/rate mismatch: {relative}")
            if stream.codec_context.format.name != "yuv420p":
                raise ValueError(f"unexpected preview pixel format: {relative}")
        temporary.replace(destination)
        print(f"PREVIEW {relative}: {count} frames", flush=True)
        return {"path": relative.as_posix(), "frames": count, "bytes": destination.stat().st_size}

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        videos = list(pool.map(convert, sources))
    manifest = {
        "source_dataset": str(root),
        "purpose": "playback preview only; not a training dataset",
        "lossless": False,
        "encoder": "libx264",
        "crf": 18,
        "pixel_format": "yuv420p",
        "channel_permutation": "none; source is decoded as RGB, not manually reordered",
        "spatial_transform": "odd dimensions padded with black at right/bottom; no resize or crop",
        "fps": info["fps"],
        "videos": videos,
    }
    (output / "preview.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    entries = "\n".join(
        f'<section><h2>{html.escape(video["path"])}</h2>'
        f'<video controls preload="none" width="640" src="{html.escape(video["path"], quote=True)}"></video></section>'
        for video in videos
    )
    (output / "index.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Video previews</title>'
        '<body style="background:#181818;color:#eee;font-family:sans-serif">'
        '<h1>播放预览 / Playback previews</h1>'
        '<p>仅供播放：有损 yuv420p 副本，不用于训练。原始 RGB 视频和 raw archive 均未修改；未交换 RGB/BGR 通道。</p>'
        + entries + '</body></html>\n',
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    root = args.dataset.resolve()
    output = args.output or root.with_name(root.name + ".preview")
    export_preview(root, output, jobs=args.jobs)
    print(f"Preview index: {output / 'index.html'}")


if __name__ == "__main__":
    main()
