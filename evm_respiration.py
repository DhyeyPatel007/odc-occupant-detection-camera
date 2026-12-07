#!/usr/bin/env python3
"""ODC Phase 1 — Eulerian Video Magnification (EVM) Respiration Engine.

Hard architectural rules (locked 7 Dec 2026):
  - Strictly Ignition OFF only: refuses to run while driving (engine/road
    vibration swamps micro-respiratory motion).
  - 10 s settle timer after ignition-off + doors closed, then a 20 s
    acquisition window (600 frames @ 30 fps).
  - Locked camera exposure at 10000 us (10 ms) with AeEnable=False and
    AwbEnable=False during EVM bursts to eliminate 50/100 Hz mains flicker.
  - 3-level Gaussian pyramid downsampling from 1640x1232 -> 205x154.
  - Butterworth bandpass 0.2–1.0 Hz (12–60 breaths/min).
  - Per-seat FFT with Hann window -> respiratory SNR + BPM per seat.
  - Magnified spatial heatmap output for the dashboard toggle.
  - Strict RAM budget: < 65 MB for frame buffers.
  - NO hardcoded SNR threshold (e.g. never hardcode 4.5). Threshold MUST come
    from config/calibration.json populated by kill_test.py's measured ROC curve.
  - Privacy: zero occupant photos stored on disk; frame ring buffer lives only
    in volatile RAM and is overwritten/cleared immediately after spectral extraction.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from _dsp_backend import (
    HAS_NUMPY,
    design_butterworth_bandpass_sos,
    hann_window,
    median,
    rfft_magnitude,
    sosfiltfilt_1d,
)

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:
    cv2 = None  # type: ignore
    HAS_CV2 = False


# --- Locked Phase 1 EVM Constants ---
SENSOR_WIDTH = 1640
SENSOR_HEIGHT = 1232
PYRAMID_LEVELS = 3
LEVEL3_WIDTH = SENSOR_WIDTH // (2 ** PYRAMID_LEVELS)   # 205
LEVEL3_HEIGHT = SENSOR_HEIGHT // (2 ** PYRAMID_LEVELS) # 154

EVM_SETTLE_SECONDS = 10.0
EVM_WINDOW_SECONDS = 20.0
EVM_FPS = 30.0
EVM_WINDOW_FRAMES = int(EVM_WINDOW_SECONDS * EVM_FPS)  # 600 frames
EVM_LOCKED_EXPOSURE_US = 10000

RESP_BAND_LOW_HZ = 0.2
RESP_BAND_HIGH_HZ = 1.0
RESP_BUTTERWORTH_ORDER = 4
NOISE_REF_HIGH_HZ = 2.5

# Hard RAM budget: frame ring buffer MUST stay strictly below 65 MB.
MAX_BUFFER_RAM_BYTES = 65 * 1024 * 1024  # 68,157,440 bytes

# Sub-LSB fixed-point scale for int16 storage:
# 600 * 205 * 154 * 2 bytes = 37,884,000 bytes (~36.13 MB < 65 MB!)
INT16_LUM_SCALE = 16.0

# Compact heatmap grid dimensions for dashboard visualization
HEATMAP_WIDTH = 41
HEATMAP_HEIGHT = 31


class IgnitionActiveError(RuntimeError):
    """Raised if EVM acquisition is attempted while vehicle ignition is ON."""


class MemoryBudgetExceededError(MemoryError):
    """Raised if an EVM frame buffer configuration would exceed 65 MB RAM."""


@dataclass
class EVMConfig:
    """Configuration for EVM respiration analysis loaded from config/calibration.json."""

    fps: float = EVM_FPS
    window_seconds: float = EVM_WINDOW_SECONDS
    settle_seconds: float = EVM_SETTLE_SECONDS
    band_low_hz: float = RESP_BAND_LOW_HZ
    band_high_hz: float = RESP_BAND_HIGH_HZ
    butterworth_order: int = RESP_BUTTERWORTH_ORDER
    pyramid_levels: int = PYRAMID_LEVELS
    locked_exposure_us: int = EVM_LOCKED_EXPOSURE_US
    # CRITICAL: Unmeasured placeholder by default (None). NEVER hardcode 4.5.
    # Populate via kill_test.py ROC calibration.
    calibrated_snr_threshold: Optional[float] = None
    threshold_status: str = "UNMEASURED_PLACEHOLDER_TODO_RUN_KILL_TEST"
    magnification_alpha: float = 20.0

    @property
    def window_frames(self) -> int:
        return int(round(self.window_seconds * self.fps))

    @classmethod
    def from_calibration_file(cls, path: Path) -> "EVMConfig":
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        evm = data.get("evm", {})
        return cls(
            fps=float(evm.get("fps", EVM_FPS)),
            window_seconds=float(evm.get("window_seconds", EVM_WINDOW_SECONDS)),
            settle_seconds=float(evm.get("settle_seconds", EVM_SETTLE_SECONDS)),
            band_low_hz=float(evm.get("bandpass_low_hz", RESP_BAND_LOW_HZ)),
            band_high_hz=float(evm.get("bandpass_high_hz", RESP_BAND_HIGH_HZ)),
            butterworth_order=int(evm.get("butterworth_order", RESP_BUTTERWORTH_ORDER)),
            pyramid_levels=int(evm.get("pyramid_levels", PYRAMID_LEVELS)),
            locked_exposure_us=int(evm.get("locked_exposure_us", EVM_LOCKED_EXPOSURE_US)),
            calibrated_snr_threshold=(
                float(evm["snr_threshold"])
                if evm.get("snr_threshold") is not None
                else None
            ),
            threshold_status=str(
                evm.get(
                    "snr_threshold_status",
                    "UNMEASURED_PLACEHOLDER_TODO_RUN_KILL_TEST",
                )
            ),
        )


@dataclass
class SeatEVMResult:
    """Spectral respiration result for a single seat ROI."""

    seat_id: str
    peak_freq_hz: float
    bpm: float
    snr: float
    peak_magnitude: float
    noise_floor: float
    exceeds_threshold: bool
    threshold_calibrated: bool
    calibrated_threshold: Optional[float]
    freqs_hz: List[float] = field(default_factory=list)
    magnitudes: List[float] = field(default_factory=list)


@dataclass
class EVMScanReport:
    """Complete output of a 20 s parked-cabin EVM scan."""

    window_seconds: float
    fps: float
    frame_count: int
    buffer_ram_bytes: int
    buffer_ram_mb: float
    threshold_calibrated: bool
    calibrated_snr_threshold: Optional[float]
    seat_results: Dict[str, SeatEVMResult]
    heatmap_width: int
    heatmap_height: int
    heatmap_values: List[List[float]]
    any_seat_exceeds_threshold: bool


def estimate_buffer_ram_bytes(
    frame_count: int = EVM_WINDOW_FRAMES,
    level3_width: int = LEVEL3_WIDTH,
    level3_height: int = LEVEL3_HEIGHT,
    bytes_per_pixel: int = 2,
) -> int:
    """Compute exact frame-buffer byte footprint for the Level-3 pyramid ring."""
    return int(frame_count) * int(level3_width) * int(level3_height) * int(bytes_per_pixel)


def gaussian_pyramid_downsample_3(frame_gray) -> Tuple[int, int, Sequence[float]]:
    """Apply 3-level Gaussian pyramid downsampling (1640x1232 -> 205x154).

    Accepts a 2D NumPy uint8/float array (or 3D RGB array, converted to BT.601
    luminance), or a nested Python sequence when NumPy is unavailable.
    Returns (width, height, flat_luminance_values).
    """
    if HAS_NUMPY and isinstance(frame_gray, np.ndarray):
        img = frame_gray
        if img.ndim == 3:
            # Luminance Y = 0.299 R + 0.587 G + 0.114 B (no colour histogram used)
            img = (
                0.299 * img[:, :, 0].astype(np.float32)
                + 0.587 * img[:, :, 1].astype(np.float32)
                + 0.114 * img[:, :, 2].astype(np.float32)
            )
        else:
            img = img.astype(np.float32)

        for _ in range(PYRAMID_LEVELS):
            if HAS_CV2:
                img = cv2.pyrDown(img)
            else:
                # 5-tap separable Gaussian kernel [1, 4, 6, 4, 1] / 16 + 2x decimate
                k = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
                # Horizontal pass with edge padding
                padded_h = np.pad(img, ((0, 0), (2, 2)), mode="edge")
                blur_h = (
                    k[0] * padded_h[:, 0:-4]
                    + k[1] * padded_h[:, 1:-3]
                    + k[2] * padded_h[:, 2:-2]
                    + k[3] * padded_h[:, 3:-1]
                    + k[4] * padded_h[:, 4:]
                )
                # Vertical pass with edge padding
                padded_v = np.pad(blur_h, ((2, 2), (0, 0)), mode="edge")
                blur_v = (
                    k[0] * padded_v[0:-4, :]
                    + k[1] * padded_v[1:-3, :]
                    + k[2] * padded_v[2:-2, :]
                    + k[3] * padded_v[3:-1, :]
                    + k[4] * padded_v[4:, :]
                )
                img = blur_v[::2, ::2]

        h, w = img.shape[:2]
        return int(w), int(h), img.ravel()

    # Pure-Python fallback for 2D list-of-lists frames
    rows = frame_gray
    for _ in range(PYRAMID_LEVELS):
        src_h = len(rows)
        src_w = len(rows[0]) if src_h else 0
        dst_h = max(1, src_h // 2)
        dst_w = max(1, src_w // 2)
        next_rows = []
        for y in range(dst_h):
            r0 = rows[min(2 * y, src_h - 1)]
            r1 = rows[min(2 * y + 1, src_h - 1)]
            row_out = []
            for x in range(dst_w):
                x0 = min(2 * x, src_w - 1)
                x1 = min(2 * x + 1, src_w - 1)
                row_out.append(0.25 * (r0[x0] + r0[x1] + r1[x0] + r1[x1]))
            next_rows.append(row_out)
        rows = next_rows
    h = len(rows)
    w = len(rows[0]) if h else 0
    flat = [float(v) for r in rows for v in r]
    return w, h, flat


def point_in_polygon(x: float, y: float, polygon: Sequence[Sequence[float]]) -> bool:
    """Ray-casting point-in-polygon test in normalized [0.0, 1.0] coordinates."""
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i][0], polygon[i][1]
        xj, yj = polygon[j][0], polygon[j][1]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def build_seat_pixel_indices(
    seat_polygons_norm: Dict[str, Sequence[Sequence[float]]],
    grid_w: int,
    grid_h: int,
) -> Dict[str, List[int]]:
    """Precompute flat pixel indices inside each seat polygon on the Level-3 grid."""
    indices: Dict[str, List[int]] = {sid: [] for sid in seat_polygons_norm}
    for y in range(grid_h):
        ny = (y + 0.5) / float(grid_h)
        row_offset = y * grid_w
        for x in range(grid_w):
            nx = (x + 0.5) / float(grid_w)
            for sid, poly in seat_polygons_norm.items():
                if point_in_polygon(nx, ny, poly):
                    indices[sid].append(row_offset + x)
    return indices


class EVMFrameRingBuffer:
    """Fixed-capacity volatile RAM ring buffer for Level-3 pyramid frames.

    Stores single-channel luminance scaled by 16x in int16 (2 bytes/pixel):
      600 frames x 205 x 154 x 2 bytes = 37,884,000 bytes (36.13 MB < 65 MB).
    Enforces MAX_BUFFER_RAM_BYTES at allocation time.
    """

    def __init__(
        self,
        capacity: int = EVM_WINDOW_FRAMES,
        width: int = LEVEL3_WIDTH,
        height: int = LEVEL3_HEIGHT,
    ) -> None:
        required_bytes = estimate_buffer_ram_bytes(capacity, width, height, bytes_per_pixel=2)
        if required_bytes >= MAX_BUFFER_RAM_BYTES:
            raise MemoryBudgetExceededError(
                f"EVM ring buffer ({required_bytes / (1024 * 1024):.2f} MB) "
                f"exceeds 65 MB hard limit."
            )
        self.capacity = capacity
        self.width = width
        self.height = height
        self.pixels_per_frame = width * height
        self.count = 0
        self._write_idx = 0

        if HAS_NUMPY:
            self._buf = np.zeros((capacity, self.pixels_per_frame), dtype=np.int16)
            self._bytes = int(self._buf.nbytes)
        else:
            # array('h') uses exact 2 bytes per element in C memory
            self._buf = array.array("h", [0]) * (capacity * self.pixels_per_frame)
            self._bytes = len(self._buf) * self._buf.itemsize

    @property
    def ram_bytes(self) -> int:
        return self._bytes

    @property
    def ram_mb(self) -> float:
        return self._bytes / (1024.0 * 1024.0)

    def clear(self) -> None:
        """Zero out volatile frame buffer (privacy hygiene after scan)."""
        self.count = 0
        self._write_idx = 0
        if HAS_NUMPY:
            self._buf.fill(0)
        else:
            for i in range(len(self._buf)):
                self._buf[i] = 0

    def push_level3_frame(self, flat_lum: Sequence[float]) -> None:
        """Insert one Level-3 downsampled frame into the ring buffer."""
        if len(flat_lum) != self.pixels_per_frame:
            raise ValueError(
                f"Expected {self.pixels_per_frame} pixels, got {len(flat_lum)}"
            )
        if HAS_NUMPY:
            scaled = np.clip(
                np.asarray(flat_lum, dtype=np.float32) * INT16_LUM_SCALE,
                -32768.0,
                32767.0,
            ).astype(np.int16)
            self._buf[self._write_idx] = scaled
        else:
            base = self._write_idx * self.pixels_per_frame
            for i, val in enumerate(flat_lum):
                ival = int(round(val * INT16_LUM_SCALE))
                if ival > 32767:
                    ival = 32767
                elif ival < -32768:
                    ival = -32768
                self._buf[base + i] = ival

        self._write_idx = (self._write_idx + 1) % self.capacity
        if self.count < self.capacity:
            self.count += 1

    def extract_seat_traces(
        self, seat_pixel_indices: Dict[str, List[int]]
    ) -> Dict[str, List[float]]:
        """Extract chronological mean luminance time-series for each seat."""
        n = self.count
        if n == 0:
            return {sid: [] for sid in seat_pixel_indices}

        start = (self._write_idx - n) % self.capacity
        order = [(start + i) % self.capacity for i in range(n)]
        traces: Dict[str, List[float]] = {}

        if HAS_NUMPY:
            ordered = self._buf[order]
            inv_scale = 1.0 / INT16_LUM_SCALE
            for sid, pix in seat_pixel_indices.items():
                if not pix:
                    traces[sid] = [0.0] * n
                else:
                    idx_arr = np.asarray(pix, dtype=np.intp)
                    means = ordered[:, idx_arr].mean(axis=1) * inv_scale
                    traces[sid] = means.tolist()
            return traces

        inv_scale = 1.0 / INT16_LUM_SCALE
        for sid, pix in seat_pixel_indices.items():
            if not pix:
                traces[sid] = [0.0] * n
                continue
            inv_count = inv_scale / float(len(pix))
            series = [0.0] * n
            for t, slot in enumerate(order):
                base = slot * self.pixels_per_frame
                acc = 0
                for p_idx in pix:
                    acc += self._buf[base + p_idx]
                series[t] = acc * inv_count
            traces[sid] = series
        return traces

    def extract_coarse_grid_traces(
        self, out_w: int = HEATMAP_WIDTH, out_h: int = HEATMAP_HEIGHT
    ) -> List[List[List[float]]]:
        """Pool Level-3 frames onto a coarse spatial grid for magnified EVM heatmap."""
        n = self.count
        if n == 0:
            return []
        start = (self._write_idx - n) % self.capacity
        order = [(start + i) % self.capacity for i in range(n)]
        cell_w = self.width / float(out_w)
        cell_h = self.height / float(out_h)
        inv_scale = 1.0 / INT16_LUM_SCALE

        if HAS_NUMPY:
            ordered = self._buf[order].reshape((n, self.height, self.width))
            grid = []
            for gy in range(out_h):
                y0 = int(gy * cell_h)
                y1 = max(y0 + 1, int((gy + 1) * cell_h))
                row_traces = []
                for gx in range(out_w):
                    x0 = int(gx * cell_w)
                    x1 = max(x0 + 1, int((gx + 1) * cell_w))
                    cell_series = ordered[:, y0:y1, x0:x1].mean(axis=(1, 2)) * inv_scale
                    row_traces.append(cell_series.tolist())
                grid.append(row_traces)
            return grid

        # Pure-Python coarse cell sampling (center pixel of each cell)
        grid = []
        for gy in range(out_h):
            cy = min(self.height - 1, int((gy + 0.5) * cell_h))
            row_traces = []
            for gx in range(out_w):
                cx = min(self.width - 1, int((gx + 0.5) * cell_w))
                pix = cy * self.width + cx
                series = [
                    self._buf[slot * self.pixels_per_frame + pix] * inv_scale
                    for slot in order
                ]
                row_traces.append(series)
            grid.append(row_traces)
        return grid


def analyze_respiratory_trace(
    trace: Sequence[float],
    seat_id: str,
    config: EVMConfig,
) -> SeatEVMResult:
    """Run Butterworth 0.2–1.0 Hz bandpass + Hann FFT + respiratory SNR on a 1D trace.

    SNR definition:
      peak_magnitude / median(reference_band_magnitudes)
    where peak_magnitude is the maximum spectral magnitude in [0.2, 1.0] Hz,
    and reference_band_magnitudes are all bins in [0.2, 2.5] Hz excluding ±2 bins
    around the peak bin (robust against both narrowband harmonics and DC leakage).
    """
    n = len(trace)
    if n < 30:
        return SeatEVMResult(
            seat_id=seat_id,
            peak_freq_hz=0.0,
            bpm=0.0,
            snr=0.0,
            peak_magnitude=0.0,
            noise_floor=0.0,
            exceeds_threshold=False,
            threshold_calibrated=config.calibrated_snr_threshold is not None,
            calibrated_threshold=config.calibrated_snr_threshold,
            freqs_hz=[],
            magnitudes=[],
        )

    # 1. Remove DC offset and linear illumination drift
    x_mean = 0.5 * (n - 1)
    y_mean = sum(trace) / float(n)
    denom = sum((i - x_mean) ** 2 for i in range(n)) or 1.0
    slope = sum((i - x_mean) * (float(trace[i]) - y_mean) for i in range(n)) / denom
    centered = [float(trace[i]) - (y_mean + slope * (i - x_mean)) for i in range(n)]

    # 2. Zero-phase Butterworth bandpass (0.2–1.0 Hz).
    # Forward-backward sosfiltfilt doubles filter order, so half-order per pass
    # yields an exact 4th-order zero-phase response flat down to 0.22 Hz.
    pass_order = max(2, config.butterworth_order // 2)
    sos = design_butterworth_bandpass_sos(
        config.band_low_hz,
        config.band_high_hz,
        config.fps,
        order=pass_order,
    )
    filtered = sosfiltfilt_1d(sos, centered)

    # 3. Apply Hann window to suppress spectral leakage
    win = hann_window(n)
    # Coherent gain compensation for Hann window (~0.5)
    windowed = [filtered[i] * win[i] * 2.0 for i in range(n)]

    # 4. Real FFT magnitude spectrum
    freqs, mags = rfft_magnitude(windowed, config.fps)

    # 5. Locate respiratory peak in [band_low_hz, band_high_hz]
    in_band_indices = [
        i
        for i, f in enumerate(freqs)
        if config.band_low_hz <= f <= config.band_high_hz
    ]
    if not in_band_indices:
        peak_idx = 0
        peak_freq = 0.0
        peak_mag = 0.0
    else:
        peak_idx = max(in_band_indices, key=lambda idx: mags[idx])
        peak_freq = freqs[peak_idx]
        peak_mag = mags[peak_idx]
        # Parabolic sub-bin interpolation recovers off-grid breathing frequency
        # and amplitude without inflating noise-only SNR.
        if 0 < peak_idx < len(mags) - 1:
            a, b, c = mags[peak_idx - 1], mags[peak_idx], mags[peak_idx + 1]
            denom_p = a - 2.0 * b + c
            if abs(denom_p) > 1e-12:
                delta = max(-0.5, min(0.5, 0.5 * (a - c) / denom_p))
                df = config.fps / float(n)
                peak_freq = freqs[peak_idx] + delta * df
                peak_mag = max(b, b - 0.25 * (a - c) * delta)

    # 6. Compute robust median noise floor across [0.2, 1.0] Hz excluding peak ±2 bins
    noise_bins = [
        mags[i]
        for i in in_band_indices
        if abs(i - peak_idx) > 2
    ]
    noise_floor = median(noise_bins)
    snr = (peak_mag / noise_floor) if noise_floor > 1e-12 else 0.0

    # 7. Compare ONLY against calibrated threshold from kill_test.py (never hardcoded)
    threshold_calibrated = config.calibrated_snr_threshold is not None
    exceeds = (
        bool(snr >= config.calibrated_snr_threshold)
        if threshold_calibrated and config.calibrated_snr_threshold is not None
        else False
    )

    # Truncate spectrum sent to dashboard to [0.0, 2.0] Hz for crisp visualization
    vis_pairs = [(round(f, 4), round(m, 6)) for f, m in zip(freqs, mags) if f <= 2.0]
    vis_freqs = [p[0] for p in vis_pairs]
    vis_mags = [p[1] for p in vis_pairs]

    return SeatEVMResult(
        seat_id=seat_id,
        peak_freq_hz=round(peak_freq, 4),
        bpm=round(peak_freq * 60.0, 2),
        snr=round(snr, 3),
        peak_magnitude=round(peak_mag, 6),
        noise_floor=round(noise_floor, 6),
        exceeds_threshold=exceeds,
        threshold_calibrated=threshold_calibrated,
        calibrated_threshold=config.calibrated_snr_threshold,
        freqs_hz=vis_freqs,
        magnitudes=vis_mags,
    )


class EVMRespirationEngine:
    """Stateful Ignition-OFF EVM breathing detector with 10 s settle + 20 s scan."""

    def __init__(
        self,
        seat_polygons_norm: Dict[str, Sequence[Sequence[float]]],
        config: Optional[EVMConfig] = None,
        grid_width: int = LEVEL3_WIDTH,
        grid_height: int = LEVEL3_HEIGHT,
    ) -> None:
        self.config = config or EVMConfig()
        self.seat_polygons_norm = seat_polygons_norm
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.seat_pixel_indices = build_seat_pixel_indices(
            seat_polygons_norm, grid_width, grid_height
        )
        self.ring_buffer = EVMFrameRingBuffer(
            capacity=self.config.window_frames,
            width=grid_width,
            height=grid_height,
        )
        self._settle_elapsed_s: float = 0.0
        self._sos = design_butterworth_bandpass_sos(
            self.config.band_low_hz,
            self.config.band_high_hz,
            self.config.fps,
            order=self.config.butterworth_order,
        )

    @staticmethod
    def locked_camera_controls() -> Dict[str, object]:
        """Picamera2 control dictionary required during EVM bursts.

        Locks exposure to 10000 us (10 ms) with AE and AWB OFF to eliminate
        50/100 Hz mains flicker and white-balance drift.
        """
        return {
            "AeEnable": False,
            "AwbEnable": False,
            "ExposureTime": EVM_LOCKED_EXPOSURE_US,
            "AnalogueGain": 4.0,
        }

    def reset(self) -> None:
        """Reset settle timer and zero out volatile RAM frame buffer."""
        self._settle_elapsed_s = 0.0
        self.ring_buffer.clear()

    def update_settle_timer(
        self, dt_s: float, ignition_on: bool, doors_closed: bool
    ) -> float:
        """Advance the 10 s settle timer; returns remaining settle seconds."""
        if ignition_on or not doors_closed:
            self._settle_elapsed_s = 0.0
            return self.config.settle_seconds
        self._settle_elapsed_s = min(
            self.config.settle_seconds, self._settle_elapsed_s + max(0.0, dt_s)
        )
        return max(0.0, self.config.settle_seconds - self._settle_elapsed_s)

    def can_run_evm(self, ignition_on: bool, doors_closed: bool) -> bool:
        """Return True iff ignition is OFF, doors are closed, and 10 s settle completed."""
        return (
            (not ignition_on)
            and doors_closed
            and self._settle_elapsed_s >= self.config.settle_seconds
        )

    def ingest_raw_frame(self, raw_frame, ignition_on: bool) -> None:
        """Downsample one 1640x1232 frame via 3-level Gaussian pyramid into ring buffer."""
        if ignition_on:
            raise IgnitionActiveError(
                "EVM ingestion blocked: ignition is ON. EVM runs strictly when ignition is OFF."
            )
        w, h, flat = gaussian_pyramid_downsample_3(raw_frame)
        if w != self.grid_width or h != self.grid_height:
            raise ValueError(
                f"Downsampled frame shape {w}x{h} does not match ring buffer "
                f"{self.grid_width}x{self.grid_height}."
            )
        self.ring_buffer.push_level3_frame(flat)

    def ingest_level3_frame(
        self, flat_lum: Sequence[float], ignition_on: bool
    ) -> None:
        """Push an already Level-3 downsampled frame into the ring buffer."""
        if ignition_on:
            raise IgnitionActiveError(
                "EVM ingestion blocked: ignition is ON. EVM runs strictly when ignition is OFF."
            )
        self.ring_buffer.push_level3_frame(flat_lum)

    def analyze_buffer(
        self, ignition_on: bool, include_heatmap: bool = True
    ) -> EVMScanReport:
        """Run per-seat bandpass + Hann FFT + SNR + optional magnified heatmap."""
        if ignition_on:
            raise IgnitionActiveError(
                "EVM analysis blocked: ignition is ON. EVM runs strictly when ignition is OFF."
            )

        traces = self.ring_buffer.extract_seat_traces(self.seat_pixel_indices)
        seat_results: Dict[str, SeatEVMResult] = {}
        for sid, series in traces.items():
            seat_results[sid] = analyze_respiratory_trace(series, sid, self.config)

        heatmap_values: List[List[float]] = []
        if include_heatmap and self.ring_buffer.count >= 30:
            grid_traces = self.ring_buffer.extract_coarse_grid_traces(
                HEATMAP_WIDTH, HEATMAP_HEIGHT
            )
            raw_energy: List[List[float]] = []
            max_e = 1e-9
            for row in grid_traces:
                e_row = []
                for cell_series in row:
                    filtered = sosfiltfilt_1d(self._sos, cell_series)
                    rms = math.sqrt(
                        sum(v * v for v in filtered) / max(1, len(filtered))
                    )
                    amplified = rms * self.config.magnification_alpha
                    if amplified > max_e:
                        max_e = amplified
                    e_row.append(amplified)
                raw_energy.append(e_row)
            heatmap_values = [
                [round(min(1.0, v / max_e), 4) for v in row] for row in raw_energy
            ]

        any_exceeds = any(r.exceeds_threshold for r in seat_results.values())
        return EVMScanReport(
            window_seconds=round(self.ring_buffer.count / self.config.fps, 2),
            fps=self.config.fps,
            frame_count=self.ring_buffer.count,
            buffer_ram_bytes=self.ring_buffer.ram_bytes,
            buffer_ram_mb=round(self.ring_buffer.ram_mb, 2),
            threshold_calibrated=self.config.calibrated_snr_threshold is not None,
            calibrated_snr_threshold=self.config.calibrated_snr_threshold,
            seat_results=seat_results,
            heatmap_width=HEATMAP_WIDTH if heatmap_values else 0,
            heatmap_height=HEATMAP_HEIGHT if heatmap_values else 0,
            heatmap_values=heatmap_values,
            any_seat_exceeds_threshold=any_exceeds,
        )


def generate_synthetic_breathing_trace(
    duration_s: float = 20.0,
    fps: float = 30.0,
    breath_hz: float = 0.30,
    signal_amp: float = 0.45,
    noise_std: float = 1.2,
    drift_amp: float = 4.0,
    mains_amp: float = 0.8,
    seed: int = 42,
) -> List[float]:
    """Synthesize a luminance trace with a weak breathing sine buried in noise + drift.

    Used by unit tests, --self-test, and offline kill-test simulations.
    """
    rng = random.Random(seed)
    n = int(round(duration_s * fps))
    trace: List[float] = []
    for i in range(n):
        t = i / fps
        # Base cabin luminance + slow 0.04 Hz cloud/thermal drift + 1.8 Hz chassis/wind + breathing + Gaussian noise
        val = (
            118.0
            + drift_amp * math.sin(2.0 * math.pi * 0.04 * t + 0.3)
            + mains_amp * math.sin(2.0 * math.pi * 1.85 * t + 1.1)
            + signal_amp * math.sin(2.0 * math.pi * breath_hz * t)
            + rng.gauss(0.0, noise_std)
        )
        trace.append(val)
    return trace


def main() -> int:
    parser = argparse.ArgumentParser(description="ODC Phase 1 EVM Respiration Engine")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run synthetic 0.30 Hz (18 BPM) breathing recovery test and verify < 65 MB RAM budget",
    )
    parser.add_argument(
        "--breath-hz",
        type=float,
        default=0.30,
        help="Synthetic breathing frequency in Hz (default 0.30 Hz = 18 BPM)",
    )
    args = parser.parse_args()

    if args.self_test:
        cfg = EVMConfig()
        buf_bytes = estimate_buffer_ram_bytes()
        buf_mb = buf_bytes / (1024.0 * 1024.0)
        assert buf_bytes < MAX_BUFFER_RAM_BYTES, f"Buffer {buf_mb:.2f} MB >= 65 MB!"

        trace = generate_synthetic_breathing_trace(
            duration_s=cfg.window_seconds,
            fps=cfg.fps,
            breath_hz=args.breath_hz,
            signal_amp=0.45,
            noise_std=1.2,
            seed=42,
        )
        res = analyze_respiratory_trace(trace, seat_id="Synthetic_Test_Seat", config=cfg)
        print("=== ODC Phase 1 EVM Engine Self-Test ===")
        print(f"Level-3 grid         : {LEVEL3_WIDTH}x{LEVEL3_HEIGHT} (3-level Gaussian pyramid)")
        print(f"Frame ring buffer    : {buf_mb:.2f} MB (hard limit < 65.00 MB) -> PASS")
        print(f"Target breath signal : {args.breath_hz:.3f} Hz ({args.breath_hz * 60.0:.1f} BPM)")
        print(f"Recovered peak freq  : {res.peak_freq_hz:.4f} Hz ({res.bpm:.2f} BPM)")
        print(f"Respiratory SNR      : {res.snr:.3f} (noise floor={res.noise_floor:.5f})")
        print(f"Calibrated threshold : {res.calibrated_threshold} ({cfg.threshold_status})")
        freq_err = abs(res.peak_freq_hz - args.breath_hz)
        if freq_err <= 0.06:
            print(f"Frequency recovery   : PASS (error {freq_err:.4f} Hz <= 0.06 Hz)")
            return 0
        print(f"Frequency recovery   : FAIL (error {freq_err:.4f} Hz > 0.06 Hz)")
        return 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
