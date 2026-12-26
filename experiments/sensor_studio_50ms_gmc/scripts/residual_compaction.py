#!/usr/bin/env python3
"""Edge-normal residual compaction for globally compensated event streams.

This stage is intentionally conservative:

* input and output event counts are identical;
* timestamps and polarities are unchanged;
* every event moves at most ``max_displacement_px``;
* motion is only along the local normal of same-polarity event density;
* the tangential coordinate along an edge is not modified.

It removes residual threshold/noise spread around true edges after the global
affine trajectory has already aligned large motion.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from run_global_compensation import EVENT_DTYPE, EventDatasetWriter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply bounded polarity-aware edge-normal residual compaction"
    )
    parser.add_argument("--input-h5", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window-ms", type=float, default=50.0)
    parser.add_argument("--max-displacement-px", type=float, default=2.0)
    parser.add_argument("--density-sigma", type=float, default=3.0)
    parser.add_argument("--structure-sigma", type=float, default=9.0)
    parser.add_argument("--offset-step", type=float, default=0.25)
    return parser.parse_args()


def bilinear_splat(
    x: np.ndarray,
    y: np.ndarray,
    *,
    width: int,
    height: int,
) -> np.ndarray:
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    inside = (
        (x0 >= 0)
        & (x0 < width - 1)
        & (y0 >= 0)
        & (y0 < height - 1)
    )
    x0 = x0[inside]
    y0 = y0[inside]
    fx = fx[inside]
    fy = fy[inside]
    index = y0 * width + x0
    size = width * height
    return (
        np.bincount(index, (1.0 - fx) * (1.0 - fy), minlength=size)
        + np.bincount(index + 1, fx * (1.0 - fy), minlength=size)
        + np.bincount(index + width, (1.0 - fx) * fy, minlength=size)
        + np.bincount(index + width + 1, fx * fy, minlength=size)
    ).reshape(height, width)


def compact_polarity(
    x: np.ndarray,
    y: np.ndarray,
    selected: np.ndarray,
    *,
    width: int,
    height: int,
    max_displacement: float,
    density_sigma: float,
    structure_sigma: float,
    offset_step: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Move selected events along the local normal toward the density ridge."""
    indices = np.flatnonzero(selected)
    if indices.size < 16:
        return x.copy(), y.copy(), np.zeros(x.shape, dtype=np.float32)

    sx = x[indices]
    sy = y[indices]
    density = gaussian_filter(
        bilinear_splat(sx, sy, width=width, height=height),
        sigma=density_sigma,
    )
    gy, gx = np.gradient(density)

    # The dominant eigenvector of the smoothed structure tensor is normal to
    # the local event ridge.
    jxx = gaussian_filter(gx * gx, sigma=structure_sigma)
    jyy = gaussian_filter(gy * gy, sigma=structure_sigma)
    jxy = gaussian_filter(gx * gy, sigma=structure_sigma)
    trace = jxx + jyy
    discriminant = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy)
    lambda1 = 0.5 * (trace + discriminant)
    lambda2 = 0.5 * (trace - discriminant)
    coherence = (lambda1 - lambda2) / np.maximum(lambda1 + lambda2, 1e-8)
    theta = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    normal_x = np.cos(theta).astype(np.float32)
    normal_y = np.sin(theta).astype(np.float32)
    coordinates = [sy.astype(np.float32), sx.astype(np.float32)]
    sampled_x = map_coordinates(
        normal_x,
        coordinates,
        order=1,
        mode="nearest",
        prefilter=False,
    )
    sampled_y = map_coordinates(
        normal_y,
        coordinates,
        order=1,
        mode="nearest",
        prefilter=False,
    )
    sampled_coherence = map_coordinates(
        coherence.astype(np.float32),
        coordinates,
        order=1,
        mode="nearest",
        prefilter=False,
    )
    norm = np.hypot(sampled_x, sampled_y)
    sampled_x /= norm + 1e-8
    sampled_y /= norm + 1e-8

    offsets = np.arange(
        -max_displacement,
        max_displacement + offset_step * 0.5,
        offset_step,
        dtype=np.float32,
    )
    profiles = np.stack(
        [
            map_coordinates(
                density,
                [sy + sampled_y * offset, sx + sampled_x * offset],
                order=1,
                mode="nearest",
                prefilter=False,
            )
            for offset in offsets
        ],
        axis=1,
    )
    best_index = np.argmax(profiles, axis=1)
    best_offset = offsets[best_index]
    peak = profiles[np.arange(indices.size), best_index]
    current = map_coordinates(
        density,
        coordinates,
        order=1,
        mode="nearest",
        prefilter=False,
    )

    low = float(np.percentile(density, 55))
    high = float(np.percentile(density, 92))
    confidence = np.clip((peak - low) / max(high - low, 1e-8), 0.0, 1.0)
    active = (
        (sampled_coherence >= 0.12)
        & (peak > float(np.percentile(density, 65)))
        & (peak > current * 1.02)
        & (confidence > 0.05)
    )
    displacement = best_offset * confidence
    target_x = np.clip(
        sx + sampled_x * displacement,
        0.0,
        width - 1.0,
    )
    target_y = np.clip(
        sy + sampled_y * displacement,
        0.0,
        height - 1.0,
    )

    output_x = x.copy()
    output_y = y.copy()
    output_x[indices[active]] = target_x[active]
    output_y[indices[active]] = target_y[active]
    magnitude = np.zeros(x.shape, dtype=np.float32)
    magnitude[indices[active]] = np.abs(displacement[active])
    return output_x, output_y, magnitude


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    input_path = args.input_h5.resolve()
    output_path = output_dir / "master_filtered_50ms_gmc_compact.h5"
    rows: list[dict[str, object]] = []

    with h5py.File(input_path, "r") as source:
        geometry = source.attrs.get("geometry")
        if isinstance(geometry, bytes):
            geometry = geometry.decode("ascii")
        width_text, height_text = str(geometry).lower().split("x", 1)
        width, height = int(width_text), int(height_text)
        records = source["CD/events"][:]

    timestamps = np.asarray(records["t"], dtype=np.int64)
    window_us = int(round(args.window_ms * 1000.0))
    if window_us <= 0:
        raise ValueError("window-ms must be positive")
    start = (int(timestamps[0]) // window_us) * window_us
    end = int(timestamps[-1]) + window_us

    with EventDatasetWriter(
        output_path,
        width=width,
        height=height,
    ) as writer:
        for frame_index, frame_start in enumerate(
            range(start, end, window_us)
        ):
            left = int(
                np.searchsorted(
                    timestamps,
                    frame_start,
                    side="left",
                )
            )
            right = int(
                np.searchsorted(
                    timestamps,
                    frame_start + window_us,
                    side="left",
                )
            )
            if right <= left:
                continue
            frame = records[left:right]
            x = frame["x"].astype(np.float32)
            y = frame["y"].astype(np.float32)
            polarity = frame["p"]
            positive = polarity > 0
            negative = ~positive
            x_out, y_out, move_positive = compact_polarity(
                x,
                y,
                positive,
                width=width,
                height=height,
                max_displacement=args.max_displacement_px,
                density_sigma=args.density_sigma,
                structure_sigma=args.structure_sigma,
                offset_step=args.offset_step,
            )
            x_out, y_out, move_negative = compact_polarity(
                x_out,
                y_out,
                negative,
                width=width,
                height=height,
                max_displacement=args.max_displacement_px,
                density_sigma=args.density_sigma,
                structure_sigma=args.structure_sigma,
                offset_step=args.offset_step,
            )
            moved = np.maximum(move_positive, move_negative)
            x_int = np.rint(x_out).astype(np.int32).clip(0, width - 1).astype(np.uint16)
            y_int = np.rint(y_out).astype(np.int32).clip(0, height - 1).astype(np.uint16)
            writer.append(
                x_int,
                y_int,
                frame["p"],
                frame["t"],
            )
            rows.append(
                {
                    "frame": frame_index,
                    "start_us": frame_start,
                    "events": right - left,
                    "moved_events": int(np.count_nonzero(moved > 0.0)),
                    "moved_fraction": f"{float(np.mean(moved > 0.0)):.6f}",
                    "mean_displacement_px": f"{float(np.mean(moved)):.6f}",
                    "p95_displacement_px": f"{float(np.percentile(moved, 95)):.6f}",
                    "max_displacement_px": f"{float(np.max(moved)):.6f}",
                }
            )
            if frame_index % 20 == 0:
                print(
                    f"frame={frame_index:03d} events={right-left:6d} "
                    f"moved={np.mean(moved > 0):.3f} "
                    f"mean_px={np.mean(moved):.3f}",
                    flush=True,
                )

    with (output_dir / "compaction_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer_csv = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer_csv.writeheader()
        writer_csv.writerows(rows)

    with h5py.File(output_path, "r") as output:
        output_count = int(output["CD/events"].shape[0])
    summary = {
        "input_h5": str(input_path),
        "output_h5": str(output_path),
        "input_events": int(records.size),
        "output_events": output_count,
        "event_count_preserved": output_count == int(records.size),
        "window_us": window_us,
        "max_displacement_px": args.max_displacement_px,
        "density_sigma": args.density_sigma,
        "structure_sigma": args.structure_sigma,
        "moved_events": sum(int(row["moved_events"]) for row in rows),
        "moved_fraction": (
            sum(int(row["moved_events"]) for row in rows) / len(records)
        ),
        "mean_displacement_px": float(
            np.mean([float(row["mean_displacement_px"]) for row in rows])
        ),
        "p95_frame_displacement_px": float(
            np.median([float(row["p95_displacement_px"]) for row in rows])
        ),
    }
    (output_dir / "compaction_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
