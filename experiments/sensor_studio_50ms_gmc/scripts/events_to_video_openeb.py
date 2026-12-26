#!/usr/bin/env python3
"""Render an OpenEB HDF5 recording using the DSEC events_to_video style.

The rendering function follows DSEC scripts/events_to_video.py:
white background, negative events in red, positive events in blue.

Unlike DSEC's EventReader, this reader consumes OpenEB's HDF5 layout:
  /CD/events  compound(x:uint16, y:uint16, p:int16, t:int64)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault(
    "HDF5_PLUGIN_PATH", "/home/astri/openeb/build/lib/hdf5/plugin"
)

import h5py
import numpy as np


def render(
    x: np.ndarray,
    y: np.ndarray,
    pol: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    """DSEC-compatible event renderer (RGB output)."""
    assert x.size == y.size == pol.size
    assert height > 0
    assert width > 0
    img = np.full((height, width, 3), fill_value=255, dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.int32)
    pol = pol.astype(np.int32, copy=True)
    pol[pol == 0] = -1
    mask1 = (x >= 0) & (y >= 0) & (width > x) & (height > y)
    mask[y[mask1], x[mask1]] = pol[mask1]
    img[mask == 0] = [255, 255, 255]
    img[mask == -1] = [255, 0, 0]
    img[mask == 1] = [0, 0, 255]
    return img


def geometry_from_hdf5(handle: h5py.File) -> tuple[int, int]:
    geometry = handle.attrs.get("geometry")
    if isinstance(geometry, bytes):
        geometry = geometry.decode("ascii")
    if not geometry:
        raise RuntimeError(
            "HDF5缺少geometry属性；请通过 --width/--height 指定尺寸"
        )
    width_text, height_text = str(geometry).lower().split("x", 1)
    return int(height_text), int(width_text)


def iter_event_windows(
    dataset: h5py.Dataset,
    dt_us: int,
    chunk_events: int,
):
    """Yield complete event windows from OpenEB's timestamp-sorted dataset."""
    if dt_us <= 0:
        raise ValueError("dt_us必须大于0")

    total = len(dataset)
    if total == 0:
        return

    first = dataset[0]
    first_t = int(first["t"])
    frame_start_us = (first_t // dt_us) * dt_us
    frame_end_us = frame_start_us + dt_us
    parts: list[np.ndarray] = []
    previous_t: int | None = None
    emitted_frames = 0

    def emit():
        nonlocal parts, emitted_frames
        if parts:
            events = parts[0] if len(parts) == 1 else np.concatenate(parts)
            parts = []
            yield events
        else:
            empty = np.empty(
                0, dtype=np.dtype([("x", "<u2"), ("y", "<u2"), ("p", "<i2"), ("t", "<i8")])
            )
            yield empty
        emitted_frames += 1

    offset = 0
    while offset < total:
        chunk = dataset[offset : min(offset + chunk_events, total)]
        t = np.asarray(chunk["t"])
        if previous_t is not None and t.size and int(t[0]) < previous_t:
            raise RuntimeError("事件时间戳不是非降序")
        if t.size > 1 and np.any(t[1:] < t[:-1]):
            raise RuntimeError("事件时间戳不是非降序")
        previous_t = int(t[-1]) if t.size else previous_t

        pos = 0
        while pos < len(chunk):
            while int(t[pos]) >= frame_end_us:
                for frame_events in emit():
                    yield frame_events
                frame_start_us = frame_end_us
                frame_end_us += dt_us

            cut = int(np.searchsorted(t[pos:], frame_end_us, side="left")) + pos
            if cut > pos:
                parts.append(chunk[pos:cut])
            pos = cut

            if pos < len(chunk):
                for frame_events in emit():
                    yield frame_events
                frame_start_us = frame_end_us
                frame_end_us += dt_us

        offset += len(chunk)

    if parts:
        for frame_events in emit():
            yield frame_events


class FfmpegVideoWriter:
    def __init__(
        self,
        output_path: Path,
        width: int,
        height: int,
        fps: float,
        crf: int,
    ) -> None:
        if output_path.exists():
            raise FileExistsError(f"输出文件已存在: {output_path}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:g}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write(self, frame_rgb: np.ndarray) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(frame_rgb.tobytes())

    def close(self) -> None:
        assert self.process.stdin is not None
        self.process.stdin.close()
        stderr = self.process.stderr.read().decode("utf-8", errors="replace")
        return_code = self.process.wait()
        if return_code != 0:
            raise RuntimeError(f"ffmpeg编码失败 ({return_code}): {stderr}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用DSEC渲染规则将OpenEB HDF5转换为视频"
    )
    parser.add_argument("event_file", type=Path)
    parser.add_argument("output_file", type=Path)
    parser.add_argument(
        "-dt_ms",
        "--delta_time_ms",
        type=float,
        default=50.0,
        help="每个输出帧的时间窗口，单位毫秒（默认50）",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=20.0,
        help="输出视频帧率（默认20；配合50ms窗口保持原始速度）",
    )
    parser.add_argument(
        "--chunk-events",
        type=int,
        default=500_000,
        help="每次从HDF5读取的事件块大小",
    )
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="仅渲染前N帧，0表示完整转换",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    event_path = args.event_file.resolve()
    output_path = args.output_file.resolve()
    if not event_path.is_file():
        print(f"输入文件不存在: {event_path}", file=sys.stderr)
        return 2
    if output_path.exists():
        if not args.overwrite:
            print(f"输出文件已存在，使用 --overwrite 覆盖: {output_path}", file=sys.stderr)
            return 2
        output_path.unlink()

    dt_us = int(args.delta_time_ms * 1000)
    if dt_us <= 0:
        print("--delta_time_ms 必须大于0", file=sys.stderr)
        return 2
    if args.fps <= 0:
        print("--fps 必须大于0", file=sys.stderr)
        return 2

    started = time.monotonic()
    with h5py.File(event_path, "r") as handle:
        if "CD/events" not in handle:
            raise RuntimeError("不是预期的OpenEB HDF5：缺少 CD/events")
        height, width = geometry_from_hdf5(handle)
        dataset = handle["CD/events"]
        print(
            f"input={event_path} events={len(dataset)} geometry={width}x{height} "
            f"dt_us={dt_us} fps={args.fps:g}"
        )
        writer = FfmpegVideoWriter(
            output_path=output_path,
            width=width,
            height=height,
            fps=args.fps,
            crf=args.crf,
        )
        frame_count = 0
        event_count = 0
        try:
            for events in iter_event_windows(
                dataset,
                dt_us=dt_us,
                chunk_events=args.chunk_events,
            ):
                x = np.asarray(events["x"])
                y = np.asarray(events["y"])
                pol = np.asarray(events["p"])
                frame = render(x, y, pol, height=height, width=width)
                writer.write(frame)
                frame_count += 1
                event_count += events.size
                if frame_count % 100 == 0:
                    elapsed = time.monotonic() - started
                    print(
                        f"frames={frame_count} events={event_count} "
                        f"elapsed={elapsed:.1f}s",
                        flush=True,
                    )
                if args.max_frames and frame_count >= args.max_frames:
                    break
        finally:
            writer.close()

    elapsed = time.monotonic() - started
    print(
        f"done: output={output_path} frames={frame_count} "
        f"events={event_count} elapsed={elapsed:.1f}s size={output_path.stat().st_size}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
