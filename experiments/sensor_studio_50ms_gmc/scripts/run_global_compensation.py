#!/usr/bin/env python3
"""Global event motion compensation for the Sensor Studio master recording.

Processing order for each output window:

1. apply the preview-equivalent ``mask_20hz`` hot-pixel mask;
2. apply the preview 3x3 neighbor rule in 20 ms preview subwindows;
3. estimate one spatial affine motion trajectory for the complete frame;
4. move every surviving event to the output-window midpoint;
5. preserve events that remain inside the sensor FOV and write them unchanged
   in polarity and timestamp order.

The estimator uses only DVS events. CIS and IMU data are not read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

from gmc_lab import Events, load_dat, render_rgb, write_estimates_csv


EVENT_DTYPE = np.dtype(
    [("x", "<u2"), ("y", "<u2"), ("p", "<i2"), ("t", "<i8")]
)


@dataclass(frozen=True)
class MotionResult:
    model: str
    params: np.ndarray
    contrast_gain: float
    gradient_gain: float
    translation_gain: float
    baseline_contrast: float
    compensated_contrast: float
    baseline_gradient: float
    compensated_gradient: float
    max_displacement: float
    min_linear_determinant: float


class EventDatasetWriter:
    """Append compact EventCD records to an OpenEB-style HDF5 dataset."""

    def __init__(
        self,
        path: Path,
        *,
        width: int,
        height: int,
        chunk_events: int = 100_000,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.handle = h5py.File(path, "w")
        self.handle.attrs["geometry"] = f"{width}x{height}"
        self.dataset = self.handle.create_dataset(
            "CD/events",
            shape=(0,),
            maxshape=(None,),
            chunks=(chunk_events,),
            dtype=EVENT_DTYPE,
            compression="gzip",
            compression_opts=1,
        )
        self.size = 0

    def append(
        self,
        x: np.ndarray,
        y: np.ndarray,
        p: np.ndarray,
        t: np.ndarray,
    ) -> None:
        count = int(t.size)
        if count == 0:
            return
        records = np.empty(count, dtype=EVENT_DTYPE)
        records["x"] = x
        records["y"] = y
        records["p"] = p
        records["t"] = t
        self.dataset.resize(self.size + count, axis=0)
        self.dataset[self.size : self.size + count] = records
        self.size += count

    def close(self) -> None:
        self.handle.close()

    def __enter__(self) -> "EventDatasetWriter":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply hot-mask + 3x3 filtering and global affine trajectory GMC"
    )
    parser.add_argument("--dat", type=Path, required=True)
    parser.add_argument("--hot-mask", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window-ms", type=float, default=100.0)
    parser.add_argument("--preview-ms", type=float, default=20.0)
    parser.add_argument("--search-radius", type=int, default=64)
    parser.add_argument("--coarse-step", type=int, default=8)
    parser.add_argument("--score-border", type=int, default=40)
    parser.add_argument("--max-fev", type=int, default=1200)
    parser.add_argument("--min-events-for-trajectory", type=int, default=1500)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Process only the first N frames (0 means complete recording)",
    )
    parser.add_argument(
        "--no-compensate",
        action="store_true",
        help="Only run filtering and write the baseline HDF5 (for diagnostics)",
    )
    return parser.parse_args()


def _neighbor_count(active: np.ndarray) -> np.ndarray:
    padded = np.pad(active.astype(np.uint8), 1)
    neighbors = np.zeros(active.shape, dtype=np.uint8)
    height, width = active.shape
    for dy in range(3):
        for dx in range(3):
            if dx == 1 and dy == 1:
                continue
            neighbors += padded[dy : dy + height, dx : dx + width]
    return neighbors


def preview_filter(
    events: Events,
    hot_mask: np.ndarray,
    *,
    start_us: int,
    end_us: int,
    width: int,
    height: int,
    preview_us: int,
) -> tuple[Events, dict[str, int]]:
    """
    Match Sensor Studio preview filtering in temporal subwindows.

    A pixel is active when at least one event occurs in the subwindow. Hot
    pixels are removed first. An active pixel survives when at least one of its
    eight neighbors is also active after hot-pixel removal. Every original
    event at a surviving pixel is retained.
    """
    if preview_us <= 0:
        raise ValueError("preview_us must be positive")
    keep = np.zeros(len(events), dtype=bool)
    active_total = 0
    visible_total = 0
    for sub_start in range(start_us, end_us, preview_us):
        sub_end = min(sub_start + preview_us, end_us)
        selected = (events.t >= sub_start) & (events.t < sub_end)
        indices = np.flatnonzero(selected)
        if indices.size == 0:
            continue
        sub = events.subset(indices)
        active = np.zeros((height, width), dtype=bool)
        active[sub.y, sub.x] = True
        active &= ~hot_mask
        neighbors = _neighbor_count(active)
        visible = active & (neighbors >= 1)
        active_total += int(np.count_nonzero(active))
        visible_total += int(np.count_nonzero(visible))
        keep[indices] = visible[sub.y, sub.x]
    filtered = events.subset(keep)
    return filtered, {
        "input_events": len(events),
        "filtered_events": len(filtered),
        "active_pixel_sum": active_total,
        "visible_pixel_sum": visible_total,
    }


def _centered_inputs(
    events: Events,
    *,
    start_us: int,
    end_us: int,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    center_x = (width - 1) / 2.0
    center_y = (height - 1) / 2.0
    x = events.x.astype(np.float64) - center_x
    y = events.y.astype(np.float64) - center_y
    u = (events.t.astype(np.float64) - start_us) / max(end_us - start_us, 1) - 0.5
    weights = np.where(events.p > 0, 1.0, -1.0)
    return x, y, u, weights


def _affine_warp(
    x: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    params: np.ndarray,
    *,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Map each event at normalized time u to the window midpoint.

    The global spatial model is affine. Its four spatial and two translation
    coefficients vary linearly and quadratically in time, so acceleration and
    a change of motion direction within a 100 ms window are represented while
    the model remains global across the image.
    """
    u2 = u * u
    l11 = params[0] * u + params[1] * u2
    l12 = params[2] * u + params[3] * u2
    l21 = params[4] * u + params[5] * u2
    l22 = params[6] * u + params[7] * u2
    tx = params[8] * u + params[9] * u2
    ty = params[10] * u + params[11] * u2
    center_x = (width - 1) / 2.0
    center_y = (height - 1) / 2.0
    x_ref = center_x + (1.0 + l11) * x + l12 * y + tx
    y_ref = center_y + l21 * x + (1.0 + l22) * y + ty
    return x_ref, y_ref


def _translation_warp(
    x: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    velocity: tuple[float, float],
    *,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    params = np.zeros(12, dtype=np.float64)
    params[8] = -velocity[0]
    params[10] = -velocity[1]
    return _affine_warp(x, y, u, params, width=width, height=height)


def _bilinear_signed_image(
    x_ref: np.ndarray,
    y_ref: np.ndarray,
    weights: np.ndarray,
    *,
    width: int,
    height: int,
    border: int,
) -> np.ndarray:
    inside = (
        np.isfinite(x_ref)
        & np.isfinite(y_ref)
        & (x_ref >= 0)
        & (x_ref < width - 1)
        & (y_ref >= 0)
        & (y_ref < height - 1)
    )
    x = x_ref[inside]
    y = y_ref[inside]
    weight = weights[inside]
    if x.size == 0:
        return np.zeros((height - 2 * border, width - 2 * border), dtype=np.float32)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    index = y0 * width + x0
    size = width * height
    image = (
        np.bincount(index, weight * (1.0 - fx) * (1.0 - fy), minlength=size)
        + np.bincount(index + 1, weight * fx * (1.0 - fy), minlength=size)
        + np.bincount(index + width, weight * (1.0 - fx) * fy, minlength=size)
        + np.bincount(index + width + 1, weight * fx * fy, minlength=size)
    ).reshape(height, width)
    return image[border:-border, border:-border].astype(np.float32)


def _image_metrics(
    x_ref: np.ndarray,
    y_ref: np.ndarray,
    weights: np.ndarray,
    *,
    width: int,
    height: int,
    border: int,
) -> tuple[float, float]:
    image = _bilinear_signed_image(
        x_ref,
        y_ref,
        weights,
        width=width,
        height=height,
        border=border,
    )
    smooth = gaussian_filter(image, sigma=1.0, mode="constant", cval=0.0)
    contrast = float(np.var(smooth))
    gy, gx = np.gradient(smooth)
    gradient = float(np.mean(gx * gx + gy * gy))
    return contrast, gradient


def _score_params(
    params: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    weights: np.ndarray,
    *,
    width: int,
    height: int,
    border: int,
    regularize: bool,
) -> float:
    x_ref, y_ref = _affine_warp(
        x,
        y,
        u,
        params,
        width=width,
        height=height,
    )
    contrast, _gradient = _image_metrics(
        x_ref,
        y_ref,
        weights,
        width=width,
        height=height,
        border=border,
    )
    # A small prior on higher-order terms reduces frame-to-frame overfitting.
    # Coefficient impact is evaluated at |u| = 0.5.
    penalty_terms = (
        params[1] * 0.25 * 160.0,
        params[3] * 0.25 * 160.0,
        params[5] * 0.25 * 160.0,
        params[7] * 0.25 * 160.0,
        params[9] * 0.25,
        params[11] * 0.25,
    )
    penalty = 1.5e-4 * float(sum(term * term for term in penalty_terms))
    return contrast - (penalty if regularize else 0.0)


def _trajectory_properties(
    params: np.ndarray,
    *,
    width: int,
    height: int,
) -> tuple[bool, float, float]:
    corners_x = np.asarray(
        [-(width - 1) / 2, (width - 1) / 2, (width - 1) / 2, -(width - 1) / 2]
    )
    corners_y = np.asarray(
        [-(height - 1) / 2, -(height - 1) / 2, (height - 1) / 2, (height - 1) / 2]
    )
    max_displacement = 0.0
    min_determinant = math.inf
    for time_value in (-0.5, 0.0, 0.5):
        u = np.full(corners_x.shape, time_value)
        x_ref, y_ref = _affine_warp(
            corners_x,
            corners_y,
            u,
            params,
            width=width,
            height=height,
        )
        center_x = (width - 1) / 2.0
        center_y = (height - 1) / 2.0
        original_x = corners_x + center_x
        original_y = corners_y + center_y
        displacement = np.hypot(x_ref - original_x, y_ref - original_y)
        max_displacement = max(max_displacement, float(np.max(displacement)))
        u2 = time_value * time_value
        matrix = np.asarray(
            [
                [1.0 + params[0] * time_value + params[1] * u2,
                 params[2] * time_value + params[3] * u2],
                [params[4] * time_value + params[5] * u2,
                 1.0 + params[6] * time_value + params[7] * u2],
            ]
        )
        determinant = float(np.linalg.det(matrix))
        min_determinant = min(min_determinant, determinant)
    valid = (
        np.all(np.isfinite(params))
        and max_displacement <= 88.0
        and min_determinant >= 0.45
    )
    return valid, max_displacement, min_determinant


def estimate_motion(
    events: Events,
    *,
    start_us: int,
    end_us: int,
    width: int,
    height: int,
    search_radius: int,
    coarse_step: int,
    border: int,
    max_fev: int,
    min_events_for_trajectory: int,
) -> MotionResult:
    x, y, u, weights = _centered_inputs(
        events,
        start_us=start_us,
        end_us=end_us,
        width=width,
        height=height,
    )
    zero = np.zeros(12, dtype=np.float64)
    identity_x, identity_y = _affine_warp(
        x,
        y,
        u,
        zero,
        width=width,
        height=height,
    )
    baseline_contrast, baseline_gradient = _image_metrics(
        identity_x,
        identity_y,
        weights,
        width=width,
        height=height,
        border=border,
    )

    def score(params: np.ndarray, *, regularize: bool = False) -> float:
        return _score_params(
            params,
            x,
            y,
            u,
            weights,
            width=width,
            height=height,
            border=border,
            regularize=regularize,
        )

    if len(events) < 400:
        return MotionResult(
            model="identity",
            params=zero,
            contrast_gain=1.0,
            gradient_gain=1.0,
            translation_gain=1.0,
            baseline_contrast=baseline_contrast,
            compensated_contrast=baseline_contrast,
            baseline_gradient=baseline_gradient,
            compensated_gradient=baseline_gradient,
            max_displacement=0.0,
            min_linear_determinant=1.0,
        )

    # Coarse-to-fine constant-velocity translation gives a stable global start.
    grid = np.arange(-search_radius, search_radius + 1, coarse_step)
    best_score = -math.inf
    best_vx = 0.0
    best_vy = 0.0
    for vy in grid:
        for vx in grid:
            candidate = np.zeros(12, dtype=np.float64)
            candidate[8] = -float(vx)
            candidate[10] = -float(vy)
            candidate_score = score(candidate)
            if candidate_score > best_score:
                best_score = candidate_score
                best_vx = float(vx)
                best_vy = float(vy)
    for vy in range(int(best_vy) - coarse_step, int(best_vy) + coarse_step + 1):
        for vx in range(int(best_vx) - coarse_step, int(best_vx) + coarse_step + 1):
            candidate = np.zeros(12, dtype=np.float64)
            candidate[8] = -float(vx)
            candidate[10] = -float(vy)
            candidate_score = score(candidate)
            if candidate_score > best_score:
                best_score = candidate_score
                best_vx = float(vx)
                best_vy = float(vy)

    translation_params = zero.copy()
    translation_params[8] = -best_vx
    translation_params[10] = -best_vy
    translation_x, translation_y = _translation_warp(
        x,
        y,
        u,
        (best_vx, best_vy),
        width=width,
        height=height,
    )
    translation_contrast, translation_gradient = _image_metrics(
        translation_x,
        translation_y,
        weights,
        width=width,
        height=height,
        border=border,
    )
    translation_gain = translation_contrast / max(baseline_contrast, 1e-8)

    chosen_model = "translation"
    chosen_params = translation_params
    chosen_contrast = translation_contrast
    chosen_gradient = translation_gradient
    chosen_max_displacement = 0.5 * math.hypot(best_vx, best_vy)
    chosen_min_determinant = 1.0

    if len(events) >= min_events_for_trajectory:
        start_params = translation_params.copy()
        bounds = [
            (-0.14, 0.14),
            (-0.12, 0.12),
            (-0.14, 0.14),
            (-0.12, 0.12),
            (-0.14, 0.14),
            (-0.12, 0.12),
            (-0.14, 0.14),
            (-0.12, 0.12),
            (-72.0, 72.0),
            (-56.0, 56.0),
            (-72.0, 72.0),
            (-56.0, 56.0),
        ]
        result = minimize(
            lambda params: -score(params, regularize=True),
            start_params,
            method="Powell",
            bounds=bounds,
            options={
                "maxiter": 16,
                "xtol": 0.04,
                "ftol": 1.0e-4,
                "maxfev": max_fev,
            },
        )
        affine_params = np.asarray(result.x, dtype=np.float64)
        affine_valid, affine_max_displacement, affine_min_determinant = (
            _trajectory_properties(
                affine_params,
                width=width,
                height=height,
            )
        )
        affine_x, affine_y = _affine_warp(
            x,
            y,
            u,
            affine_params,
            width=width,
            height=height,
        )
        affine_contrast, affine_gradient = _image_metrics(
            affine_x,
            affine_y,
            weights,
            width=width,
            height=height,
            border=border,
        )
        affine_gain = affine_contrast / max(baseline_contrast, 1e-8)
        if (
            affine_valid
            and affine_gain >= 1.015
            and affine_gain >= translation_gain * 1.01
        ):
            chosen_model = "affine-trajectory"
            chosen_params = affine_params
            chosen_contrast = affine_contrast
            chosen_gradient = affine_gradient
            chosen_max_displacement = affine_max_displacement
            chosen_min_determinant = affine_min_determinant

    if chosen_model == "translation" and translation_gain < 1.008:
        chosen_model = "identity"
        chosen_params = zero
        chosen_contrast = baseline_contrast
        chosen_gradient = baseline_gradient
        chosen_max_displacement = 0.0
        chosen_min_determinant = 1.0

    return MotionResult(
        model=chosen_model,
        params=chosen_params,
        contrast_gain=chosen_contrast / max(baseline_contrast, 1e-8),
        gradient_gain=chosen_gradient / max(baseline_gradient, 1e-8),
        translation_gain=translation_gain,
        baseline_contrast=baseline_contrast,
        compensated_contrast=chosen_contrast,
        baseline_gradient=baseline_gradient,
        compensated_gradient=chosen_gradient,
        max_displacement=chosen_max_displacement,
        min_linear_determinant=chosen_min_determinant,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    started = time.monotonic()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    events = load_dat(args.dat.resolve())
    width = int(events.x.max()) + 1
    height = int(events.y.max()) + 1
    with np.load(args.hot_mask.resolve(), allow_pickle=False) as payload:
        mask_key = "mask_20hz" if "mask_20hz" in payload else "mask"
        hot_mask = np.asarray(payload[mask_key], dtype=bool)
    if hot_mask.shape != (height, width):
        raise ValueError(
            f"Hot mask shape {hot_mask.shape} does not match {(height, width)}"
        )

    window_us = int(round(args.window_ms * 1000.0))
    preview_us = int(round(args.preview_ms * 1000.0))
    if window_us <= 0 or preview_us <= 0:
        raise ValueError("window-ms and preview-ms must be positive")
    frame_start = (int(events.t[0]) // window_us) * window_us
    frame_end = int(events.t[-1]) + window_us
    frame_indices = list(range(frame_start, frame_end, window_us))
    if args.max_frames > 0:
        frame_indices = frame_indices[: args.max_frames]
    panel_indices = set(
        np.linspace(1, max(1, len(frame_indices) - 2), 10, dtype=int).tolist()
    )

    baseline_path = output_dir / f"master_filtered_{int(args.window_ms)}ms_raw.h5"
    compensated_path = output_dir / f"master_filtered_{int(args.window_ms)}ms_gmc.h5"
    rows: list[dict[str, object]] = []
    panels: list[np.ndarray] = []

    with (
        EventDatasetWriter(baseline_path, width=width, height=height) as baseline_h5,
        EventDatasetWriter(
            compensated_path,
            width=width,
            height=height,
        ) as compensated_h5,
    ):
        for frame_index, start_us in enumerate(frame_indices):
            end_us = start_us + window_us
            left = int(np.searchsorted(events.t, start_us, side="left"))
            right = int(np.searchsorted(events.t, end_us, side="left"))
            original = events.subset(np.arange(left, right))
            filtered, filter_stats = preview_filter(
                original,
                hot_mask,
                start_us=start_us,
                end_us=end_us,
                width=width,
                height=height,
                preview_us=preview_us,
            )
            baseline_h5.append(filtered.x, filtered.y, filtered.p, filtered.t)
            if filtered.t.size == 0:
                continue

            x, y, u, _weights = _centered_inputs(
                filtered,
                start_us=start_us,
                end_us=end_us,
                width=width,
                height=height,
            )
            if args.no_compensate:
                motion = MotionResult(
                    model="identity",
                    params=np.zeros(12, dtype=np.float64),
                    contrast_gain=1.0,
                    gradient_gain=1.0,
                    translation_gain=1.0,
                    baseline_contrast=0.0,
                    compensated_contrast=0.0,
                    baseline_gradient=0.0,
                    compensated_gradient=0.0,
                    max_displacement=0.0,
                    min_linear_determinant=1.0,
                )
            else:
                motion = estimate_motion(
                    filtered,
                    start_us=start_us,
                    end_us=end_us,
                    width=width,
                    height=height,
                    search_radius=args.search_radius,
                    coarse_step=args.coarse_step,
                    border=args.score_border,
                    max_fev=args.max_fev,
                    min_events_for_trajectory=args.min_events_for_trajectory,
                )
            x_ref, y_ref = _affine_warp(
                x,
                y,
                u,
                motion.params,
                width=width,
                height=height,
            )
            inside = (
                (x_ref >= 0)
                & (x_ref < width)
                & (y_ref >= 0)
                & (y_ref < height)
            )
            compensated_h5.append(
                np.rint(x_ref[inside]).astype(np.int32).clip(0, width - 1).astype(np.uint16),
                np.rint(y_ref[inside]).astype(np.int32).clip(0, height - 1).astype(np.uint16),
                filtered.p[inside],
                filtered.t[inside],
            )
            inside_fraction = float(np.mean(inside))
            row: dict[str, object] = {
                "frame": frame_index,
                "start_us": start_us,
                "end_us": end_us,
                **filter_stats,
                "inside_events": int(np.count_nonzero(inside)),
                "inside_fraction": f"{inside_fraction:.6f}",
                "model": motion.model,
                "contrast_gain": f"{motion.contrast_gain:.6f}",
                "gradient_gain": f"{motion.gradient_gain:.6f}",
                "translation_gain": f"{motion.translation_gain:.6f}",
                "baseline_contrast": f"{motion.baseline_contrast:.6f}",
                "compensated_contrast": f"{motion.compensated_contrast:.6f}",
                "max_displacement": f"{motion.max_displacement:.5f}",
                "min_linear_determinant": f"{motion.min_linear_determinant:.6f}",
                "params": " ".join(f"{value:.8g}" for value in motion.params),
            }
            rows.append(row)
            print(
                f"frame={frame_index:03d}/{len(frame_indices):03d} "
                f"raw={len(original):6d} filtered={len(filtered):6d} "
                f"model={motion.model:18s} gain={motion.contrast_gain:.3f}x "
                f"inside={inside_fraction:.3f} "
                f"maxdisp={motion.max_displacement:.1f} "
                f"elapsed={time.monotonic() - started:.1f}s",
                flush=True,
            )

            if frame_index in panel_indices and not args.no_compensate:
                raw_image = render_rgb(
                    filtered.x.astype(np.float32),
                    filtered.y.astype(np.float32),
                    filtered.p,
                    width=width,
                    height=height,
                )
                gmc_image = render_rgb(
                    x_ref[inside].astype(np.float32),
                    y_ref[inside].astype(np.float32),
                    filtered.p[inside],
                    width=width,
                    height=height,
                )
                cv2.putText(
                    raw_image,
                    f"filtered {args.window_ms:g} ms | frame {frame_index}",
                    (7, 19),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (0, 90, 0),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    gmc_image,
                    f"global GMC | {motion.contrast_gain:.2f}x | {motion.model}",
                    (7, 19),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (0, 90, 0),
                    1,
                    cv2.LINE_AA,
                )
                panels.append(np.concatenate([raw_image, gmc_image], axis=1))

    write_estimates_csv(output_dir / "motion_metrics.csv", rows)
    if panels:
        columns = 2
        panel_rows = int(math.ceil(len(panels) / columns))
        canvas = np.full((panel_rows * height, columns * width * 2, 3), 255, np.uint8)
        for index, panel in enumerate(panels):
            row_index = index // columns
            column_index = index % columns
            canvas[
                row_index * height : (row_index + 1) * height,
                column_index * width * 2 : (column_index + 1) * width * 2,
            ] = panel
        cv2.imwrite(str(output_dir / "diagnostic_contact_sheet.png"), canvas)

    model_counts: dict[str, int] = {}
    for row in rows:
        model = str(row["model"])
        model_counts[model] = model_counts.get(model, 0) + 1
    with h5py.File(baseline_path, "r") as handle:
        baseline_h5_events = int(handle["CD/events"].shape[0])
    with h5py.File(compensated_path, "r") as handle:
        compensated_h5_events = int(handle["CD/events"].shape[0])
    summary = {
        "dat": str(args.dat.resolve()),
        "dat_sha256": _sha256(args.dat.resolve()),
        "hot_mask": str(args.hot_mask.resolve()),
        "hot_mask_sha256": _sha256(args.hot_mask.resolve()),
        "hot_mask_pixels": int(np.count_nonzero(hot_mask)),
        "width": width,
        "height": height,
        "window_us": window_us,
        "preview_filter_window_us": preview_us,
        "frames_with_events": len(rows),
        "total_events_raw": len(events),
        "total_events_filtered": sum(int(row["filtered_events"]) for row in rows),
        "total_events_compensated_inside": sum(
            int(row["inside_events"]) for row in rows
        ),
        "filtered_inside_fraction": (
            sum(int(row["inside_events"]) for row in rows)
            / max(1, sum(int(row["filtered_events"]) for row in rows))
        ),
        "model_counts": model_counts,
        "mean_contrast_gain": float(
            np.mean([float(row["contrast_gain"]) for row in rows])
        ),
        "median_contrast_gain": float(
            np.median([float(row["contrast_gain"]) for row in rows])
        ),
        "mean_gradient_gain": float(
            np.mean([float(row["gradient_gain"]) for row in rows])
        ),
        "median_gradient_gain": float(
            np.median([float(row["gradient_gain"]) for row in rows])
        ),
        "baseline_h5": str(baseline_path),
        "compensated_h5": str(compensated_path),
        "baseline_h5_events": baseline_h5_events,
        "compensated_h5_events": compensated_h5_events,
        "runtime_seconds": time.monotonic() - started,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
