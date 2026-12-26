#!/usr/bin/env python3
"""Pure-DVS global motion compensation experiments for Sensor Studio recordings.

The motion estimator follows the DSEC experiment's core recipe:

1. split a time window into signed polarity slices;
2. estimate one global early-to-late transform;
3. convert it to an endpoint displacement field;
4. move every original event toward the window midpoint;
5. render all events without polarity filtering or event subsampling.

The DAT input is produced from the original OpenEB RAW file with OpenEB's
``metavision_file_to_dat``. No CIS, IMU, or optical-flow labels are used.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


@dataclass(frozen=True)
class Events:
    x: np.ndarray
    y: np.ndarray
    p: np.ndarray
    t: np.ndarray

    def __len__(self) -> int:
        return int(self.t.size)

    def subset(self, mask: np.ndarray) -> "Events":
        return Events(
            x=self.x[mask],
            y=self.y[mask],
            p=self.p[mask],
            t=self.t[mask],
        )


@dataclass(frozen=True)
class GlobalMotion:
    matrix: np.ndarray
    name: str
    initial: str
    correlation: float
    score: float
    contrast_gain: float
    gradient_gain: float
    valid_fraction: float
    center_dx: float
    center_dy: float
    max_displacement: float
    scale: float
    rotation_deg: float


def load_dat(path: Path) -> Events:
    """Decode an OpenEB EventCD DAT file into compact column arrays."""
    path = Path(path)
    with path.open("rb") as handle:
        while True:
            position = handle.tell()
            line = handle.readline()
            if not line.startswith(b"% "):
                handle.seek(position)
                break
        event_type = int(np.frombuffer(handle.read(1), dtype=np.uint8)[0])
        event_size = int(np.frombuffer(handle.read(1), dtype=np.uint8)[0])
        if event_type != 12 or event_size != 8:
            raise ValueError(
                f"Expected 8-byte EventCD DAT records, got type={event_type}, size={event_size}"
            )
        packed_dtype = np.dtype([("t", "<u4"), ("packed", "<i4")])
        packed = np.fromfile(handle, dtype=packed_dtype)

    word = packed["packed"].astype(np.int32, copy=False)
    x = (word & 0x3FFF).astype(np.uint16)
    y = ((word >> 14) & 0x3FFF).astype(np.uint16)
    p = ((word >> 28) & 0x1).astype(np.int16)
    t = packed["t"].astype(np.int64)
    if t.size > 1 and np.any(t[1:] < t[:-1]):
        raise ValueError("DAT timestamps are not non-decreasing")
    return Events(x=x, y=y, p=p, t=t)


def slice_volume(
    events: Events,
    *,
    width: int,
    height: int,
    bins: int = 9,
) -> np.ndarray:
    """Build signed polarity-count slices in [0, 1), excluding the right edge."""
    if events.t.size == 0:
        return np.zeros((bins, height, width), dtype=np.float32)
    t0 = int(events.t[0])
    span = int(events.t[-1]) - t0 + 1
    normalized = (events.t.astype(np.float64) - t0) / max(span, 1)
    time_index = np.minimum((normalized * bins).astype(np.int32), bins - 1)
    signed = np.where(events.p > 0, 1.0, -1.0).astype(np.float32)
    volume = np.zeros((bins, height, width), dtype=np.float32)
    np.add.at(volume, (time_index, events.y, events.x), signed)
    return volume


def signed_slice_images(
    x: np.ndarray,
    y: np.ndarray,
    p: np.ndarray,
    t: np.ndarray,
    start_us: int,
    end_us: int,
    *,
    width: int,
    height: int,
    bins: int = 9,
) -> np.ndarray:
    """Build exact, equal-duration signed slices over [start_us, end_us)."""
    normalized = (t.astype(np.float64) - start_us) / (end_us - start_us)
    time_index = np.minimum((normalized * bins).astype(np.int32), bins - 1)
    signed = np.where(p > 0, 1.0, -1.0).astype(np.float32)
    volume = np.zeros((bins, height, width), dtype=np.float32)
    np.add.at(volume, (time_index, y, x), signed)
    return volume


def normalized_event_image(group: np.ndarray, *, sigma: float = 1.4) -> np.ndarray:
    image = np.abs(group).sum(axis=0).astype(np.float32)
    image = gaussian_filter(image, sigma=sigma)
    scale = float(np.percentile(image, 99.5))
    if scale <= 1e-8:
        return image
    return np.clip(image / scale, 0.0, 1.0).astype(np.float32)


def phase_correlation_shift(
    reference: np.ndarray,
    moving: np.ndarray,
) -> tuple[float, float, float]:
    """Return content motion and a peak-to-background confidence."""
    height, width = reference.shape
    window = np.outer(np.hanning(height), np.hanning(width)).astype(np.float32)
    ref = (reference - float(np.mean(reference))) * window
    mov = (moving - float(np.mean(moving))) * window
    spectrum = np.fft.fft2(ref) * np.conj(np.fft.fft2(mov))
    spectrum /= np.maximum(np.abs(spectrum), 1e-8)
    correlation = np.fft.ifft2(spectrum).real
    peak_y, peak_x = np.unravel_index(int(np.argmax(correlation)), correlation.shape)
    peak = float(correlation[peak_y, peak_x])
    confidence = (peak - float(np.median(correlation))) / max(
        float(np.std(correlation)),
        1e-8,
    )
    dy = float(
        peak_y if peak_y <= height // 2 else peak_y - height
    )
    dx = float(
        peak_x if peak_x <= width // 2 else peak_x - width
    )
    return -dx, -dy, confidence


def endpoint_displacement(
    matrix: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.indices((height, width), dtype=np.float32)
    denominator = matrix[2, 0] * xx + matrix[2, 1] * yy + matrix[2, 2]
    safe = np.where(np.abs(denominator) >= 0.1, denominator, 1.0)
    projected_x = (
        matrix[0, 0] * xx + matrix[0, 1] * yy + matrix[0, 2]
    ) / safe
    projected_y = (
        matrix[1, 0] * xx + matrix[1, 1] * yy + matrix[1, 2]
    ) / safe
    return (
        (projected_x - xx).astype(np.float32),
        (projected_y - yy).astype(np.float32),
    )


def warp_events(
    events: Events,
    matrix: np.ndarray,
    *,
    start_us: int,
    end_us: int,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Move raw events toward the window midpoint using the endpoint field."""
    x = events.x.astype(np.float32)
    y = events.y.astype(np.float32)
    denominator = matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2]
    valid_matrix = np.abs(denominator) >= 0.1
    safe = np.where(valid_matrix, denominator, 1.0)
    endpoint_vx = (
        (matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2]) / safe
        - x
    )
    endpoint_vy = (
        (matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2]) / safe
        - y
    )
    normalized_time = (events.t.astype(np.float64) - start_us) / max(
        end_us - start_us,
        1,
    )
    coefficient = (0.5 - normalized_time).astype(np.float32)
    x_ref = x + endpoint_vx * coefficient
    y_ref = y + endpoint_vy * coefficient
    inside = (
        valid_matrix
        & (x_ref >= 0)
        & (x_ref < width)
        & (y_ref >= 0)
        & (y_ref < height)
    )
    return x_ref, y_ref, inside


def refocus_volume(
    volume: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    bins, height, width = volume.shape
    yy, xx = np.indices((height, width), dtype=np.float32)
    output = np.zeros((height, width), dtype=np.float32)
    coverage = np.zeros((height, width), dtype=np.float32)
    for index, image in enumerate(volume):
        tau = (index + 0.5) / bins - 0.5
        sample_x = xx + vx * tau
        sample_y = yy + vy * tau
        output += map_coordinates(
            image,
            [sample_y, sample_x],
            order=1,
            mode="constant",
            cval=0.0,
            prefilter=False,
        )
        inside = (
            (sample_x >= 0)
            & (sample_x <= width - 1)
            & (sample_y >= 0)
            & (sample_y <= height - 1)
        )
        coverage += inside
    return output, coverage / bins


def image_metrics(
    image: np.ndarray,
    coverage: np.ndarray,
    *,
    border: int = 16,
) -> tuple[float, float]:
    valid = coverage[border:-border, border:-border] >= 0.999
    smooth = gaussian_filter(image, sigma=1.0, mode="constant", cval=0.0)
    region = smooth[border:-border, border:-border]
    values = region[valid]
    if values.size == 0:
        return 0.0, 0.0
    contrast = float(np.var(values))
    gy, gx = np.gradient(region)
    gradient = float(np.mean((gx[valid] ** 2 + gy[valid] ** 2)))
    return contrast, gradient


def _to_homography(warp: np.ndarray, motion: int) -> np.ndarray:
    if motion == cv2.MOTION_HOMOGRAPHY:
        matrix = np.asarray(warp, dtype=np.float64)
    else:
        matrix = np.vstack(
            [np.asarray(warp, dtype=np.float64), np.asarray([[0.0, 0.0, 1.0]])]
        )
    if abs(matrix[2, 2]) < 1e-8:
        return np.full((3, 3), np.nan)
    return matrix / matrix[2, 2]


def _motion_properties(
    matrix: np.ndarray,
    *,
    width: int,
    height: int,
) -> tuple[bool, float, float, float]:
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        return False, 0.0, 0.0, math.inf
    if matrix[2, 2] <= 0 or matrix[2, 2] < 0.5:
        return False, 0.0, 0.0, math.inf
    linear = matrix[:2, :2]
    singular = np.linalg.svd(linear, compute_uv=False)
    if singular[-1] <= 0:
        return False, 0.0, 0.0, math.inf
    scale = float(np.sqrt(np.linalg.det(linear)))
    rotation = float(math.degrees(math.atan2(linear[1, 0], linear[0, 0])))
    points = np.asarray(
        [
            [0.0, 0.0],
            [width - 1.0, 0.0],
            [width - 1.0, height - 1.0],
            [0.0, height - 1.0],
            [(width - 1.0) / 2.0, (height - 1.0) / 2.0],
        ],
        dtype=np.float64,
    )
    homogeneous = np.column_stack([points, np.ones(len(points))])
    projected = homogeneous @ matrix.T
    denominator = projected[:, 2]
    if np.any(np.abs(denominator) < 0.1):
        return False, scale, rotation, math.inf
    projected = projected[:, :2] / denominator[:, None]
    max_displacement = float(np.max(np.linalg.norm(projected - points, axis=1)))
    valid = (
        0.75 <= scale <= 1.33
        and abs(rotation) <= 30.0
        and max_displacement <= 120.0
    )
    return valid, scale, rotation, max_displacement


def _candidate_warp(
    initial_name: str,
    motion: int,
    wrap: np.ndarray,
) -> np.ndarray:
    if motion == cv2.MOTION_HOMOGRAPHY:
        return np.asarray(wrap, dtype=np.float32).copy()
    return np.asarray(wrap, dtype=np.float32).reshape(2, 3).copy()


def estimate_global_motion(
    volume: np.ndarray,
    *,
    bins: int = 9,
    phase_bins: int = 3,
    gauss_filter_size: int = 7,
    max_iterations: int = 120,
    min_correlation: float = 0.25,
) -> tuple[GlobalMotion, np.ndarray]:
    """Estimate and contrast-select one global early-to-late transform."""
    height, width = volume.shape[1:]
    phase_bins = min(max(2, phase_bins), bins // 2)
    early = volume[:phase_bins]
    late = volume[-phase_bins:]
    template = normalized_event_image(early)
    moving = normalized_event_image(late)
    mask = ((template > 0.02) | (moving > 0.02)).astype(np.uint8)

    phase_dx, phase_dy, _phase_score = phase_correlation_shift(template, moving)
    phase_dx = float(np.clip(phase_dx, -96.0, 96.0))
    phase_dy = float(np.clip(phase_dy, -96.0, 96.0))

    identities: list[tuple[str, np.ndarray]] = [
        ("identity", np.eye(3, dtype=np.float32)),
        (
            "phase",
            np.asarray(
                [[1.0, 0.0, phase_dx], [0.0, 1.0, phase_dy], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            ),
        ),
    ]
    model_specs = (
        ("euclidean", cv2.MOTION_EUCLIDEAN),
        ("affine", cv2.MOTION_AFFINE),
        ("homography", cv2.MOTION_HOMOGRAPHY),
    )
    raw_candidates: list[tuple[str, str, float, np.ndarray]] = [
        ("identity", "fixed", 1.0, np.eye(3, dtype=np.float64))
    ]
    for initial_name, initial_matrix in identities:
        for model_name, motion in model_specs:
            if initial_name == "identity" and model_name == "euclidean":
                # Identity is already represented explicitly.
                pass
            wrap = (
                initial_matrix.copy()
                if motion == cv2.MOTION_HOMOGRAPHY
                else initial_matrix[:2].copy()
            )
            try:
                correlation, refined = cv2.findTransformECC(
                    template,
                    moving,
                    wrap,
                    motion,
                    (
                        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                        max_iterations,
                        1e-6,
                    ),
                    mask,
                    gauss_filter_size,
                )
            except cv2.error:
                continue
            matrix = _to_homography(refined, motion)
            raw_candidates.append(
                (model_name, initial_name, float(correlation), matrix)
            )

    zero_vx = np.zeros((height, width), dtype=np.float32)
    zero_vy = np.zeros((height, width), dtype=np.float32)
    baseline_image, baseline_coverage = refocus_volume(volume, zero_vx, zero_vy)
    baseline_contrast, baseline_gradient = image_metrics(
        baseline_image,
        baseline_coverage,
    )

    evaluated: list[GlobalMotion] = []
    best_image = baseline_image
    for name, initial_name, correlation, matrix in raw_candidates:
        valid, scale, rotation, max_displacement = _motion_properties(
            matrix,
            width=width,
            height=height,
        )
        if not valid:
            continue
        if name != "identity" and correlation < min_correlation:
            continue
        vx, vy = endpoint_displacement(matrix, width, height)
        image, coverage = refocus_volume(volume, vx, vy)
        contrast, gradient = image_metrics(image, coverage)
        contrast_gain = contrast / max(baseline_contrast, 1e-8)
        gradient_gain = gradient / max(baseline_gradient, 1e-8)
        valid_fraction = float(np.mean(coverage[16:-16, 16:-16] >= 0.999))
        # Correlation protects periodic checkerboard alignments; contrast gain
        # is the actual refocusing objective inherited from the DSEC method.
        score = (
            math.log(max(contrast_gain, 1e-8))
            + 0.35 * max(correlation, 0.0)
            + 0.08 * math.log(max(gradient_gain, 1e-8))
        )
        matrix_center = matrix @ np.asarray(
            [(width - 1.0) / 2.0, (height - 1.0) / 2.0, 1.0]
        )
        center_x = matrix_center[0] / matrix_center[2]
        center_y = matrix_center[1] / matrix_center[2]
        estimate = GlobalMotion(
            matrix=matrix,
            name=name,
            initial=initial_name,
            correlation=correlation,
            score=score,
            contrast_gain=contrast_gain,
            gradient_gain=gradient_gain,
            valid_fraction=valid_fraction,
            center_dx=float(center_x - (width - 1.0) / 2.0),
            center_dy=float(center_y - (height - 1.0) / 2.0),
            max_displacement=max_displacement,
            scale=scale,
            rotation_deg=rotation,
        )
        evaluated.append(estimate)

    if not evaluated:
        identity = GlobalMotion(
            matrix=np.eye(3, dtype=np.float64),
            name="identity",
            initial="fixed",
            correlation=1.0,
            score=0.0,
            contrast_gain=1.0,
            gradient_gain=1.0,
            valid_fraction=1.0,
            center_dx=0.0,
            center_dy=0.0,
            max_displacement=0.0,
            scale=1.0,
            rotation_deg=0.0,
        )
        return identity, best_image

    best = max(evaluated, key=lambda item: item.score)
    vx, vy = endpoint_displacement(best.matrix, width, height)
    best_image, _coverage = refocus_volume(volume, vx, vy)
    return best, best_image


def render_rgb(
    x: np.ndarray,
    y: np.ndarray,
    p: np.ndarray,
    *,
    width: int,
    height: int,
) -> np.ndarray:
    """DSEC/OpenEB event renderer: OFF red, ON blue, empty white."""
    x_index = np.rint(x).astype(np.int32)
    y_index = np.rint(y).astype(np.int32)
    inside = (
        (x_index >= 0)
        & (x_index < width)
        & (y_index >= 0)
        & (y_index < height)
    )
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.int8)
    mask[y_index[inside], x_index[inside]] = np.where(
        p[inside] > 0,
        1,
        -1,
    )
    image[mask < 0] = (255, 0, 0)
    image[mask > 0] = (0, 0, 255)
    return image


def write_estimates_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

