#!/usr/bin/env python3
"""ODC Phase 1 + Phase 2 — Eulerian Video Magnification (EVM) Respiration Engine.

Open-source EVM refinement lineage (Phase 2):
  1. Spatial pyramid & temporal filter architecture adapted from PyEVM
     (https://github.com/vgoehler/PyEVM — BSD licence): multi-level Gaussian &
     Laplacian pyramid decomposition (`build_gaussian_pyramid`,
     `build_laplacian_pyramid`) plus selectable temporal bandpass filters
     (zero-phase Butterworth SOS, ideal FFT bandpass, and low-RAM first-order
     streaming IIR bandpass).
  2. Correctness cross-checked against vidmag's MIT-validated NumPy baseline
     (https://github.com/iamkucuk/eulerian-video-magnification-cuda) via
     `tools/vidmag_crosscheck.py`.
  3. Video -> FFT-peak -> physiological rate pattern adapted from
     AlgorithmicPlanet's Eulerian heart-rate repo
     (https://github.com/AlgorithmicPlanet/Eulerian-Heart-rate-measurement-with-video-magnification
     — MIT licence), retuned from heart-rate (0.8–3.0 Hz, face Haar ROI) to the
     0.2–1.0 Hz (12–60 breaths/min) respiratory band over normalized seat ROIs.
  * Citation only (non-commercial licence — NOT shipped): Wu et al.,
    "Eulerian Video Magnification for Revealing Subtle Changes in the World",
    ACM Transactions on Graphics (SIGGRAPH 2012), MIT CSAIL.

Hard architectural rules (locked 7 Dec 2026):
  - Strictly Ignition OFF only: refuses to run while driving (engine/road
    vibration swamps micro-respiratory motion).
  - 10 s settle timer after ignition-off + doors closed, then a 20 s
    acquisition window (600 frames @ 30 fps).
  - Locked camera exposure at 10000 us (10 ms) with AeEnable=False and
    AwbEnable=False during EVM bursts to eliminate 50/100 Hz mains flicker.
  - 3-level Gaussian pyramid downsampling from 1640x1232 -> 205x154.
  - Butterworth bandpass 0.2–1.0 Hz (12–60 breaths/min), with ideal FFT
    bandpass available for magnification & vidmag baseline comparison.
  - Per-seat FFT with Hann window -> respiratory SNR + BPM per seat.
  - Magnified spatial heatmap output for the dashboard toggle.
  - Strict RAM budget: < 65 MB for frame buffers (36.13 MB int16 Level-3 ring).
  - NO hardcoded SNR threshold (never hardcode 4.5). Threshold MUST come from
    config/calibration.json populated by kill_test.py's measured ROC curve.
  - Privacy: zero occupant photos stored on disk; frame ring buffer lives only
    in volatile RAM and is cleared after spectral extraction.
"""

from __future__ import annotations

import argparse
import array
import cmath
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


# --- Locked Phase 1/2 EVM Constants ---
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

# Supported temporal filters (adapted from PyEVM / vidmag)
VALID_TEMPORAL_FILTERS = ("butterworth_sos", "ideal_fft", "iir_first_order")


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
    temporal_filter: str = "butterworth_sos"
    # CRITICAL: Unmeasured placeholder by default (None). NEVER hardcode 4.5.
    # Populate via kill_test.py ROC calibration on real Pi 5 + car hardware.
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
            temporal_filter=str(evm.get("temporal_filter", "butterworth_sos")),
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
    temporal_filter_used: str = "butterworth_sos"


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


# ---------------------------------------------------------------------------
# Spatial Pyramid Decomposition (adapted from vgoehler/PyEVM — BSD licence)
# ---------------------------------------------------------------------------

def _to_2d_luminance_list(frame) -> List[List[float]]:
    """Convert a 2D list or NumPy array into a 2D float luminance matrix."""
    if HAS_NUMPY and isinstance(frame, np.ndarray):
        arr = frame
        if arr.ndim == 3:
            arr = (
                0.299 * arr[:, :, 0].astype(np.float32)
                + 0.587 * arr[:, :, 1].astype(np.float32)
                + 0.114 * arr[:, :, 2].astype(np.float32)
            )
        return arr.astype(np.float32).tolist()
    return [[float(v) for v in row] for row in frame]


def _pyr_down_once_py(rows: List[List[float]]) -> List[List[float]]:
    """5-tap separable binomial Gaussian blur [1, 4, 6, 4, 1]/16 + 2x decimation."""
    src_h = len(rows)
    src_w = len(rows[0]) if src_h else 0
    if src_h == 0 or src_w == 0:
        return []
    # Horizontal 5-tap pass
    h_blur: List[List[float]] = []
    for y in range(src_h):
        r = rows[y]
        out_r = [0.0] * src_w
        for x in range(src_w):
            xm2 = r[max(0, x - 2)]
            xm1 = r[max(0, x - 1)]
            x0 = r[x]
            xp1 = r[min(src_w - 1, x + 1)]
            xp2 = r[min(src_w - 1, x + 2)]
            out_r[x] = (xm2 + 4.0 * xm1 + 6.0 * x0 + 4.0 * xp1 + xp2) * 0.0625
        h_blur.append(out_r)
    # Vertical 5-tap pass + 2x decimation
    dst_h = max(1, (src_h + 1) // 2) if src_h > 1 else 1
    dst_w = max(1, (src_w + 1) // 2) if src_w > 1 else 1
    # Match exact floor(dim/2) for even dimensions (1640->820->410->205, 1232->616->308->154)
    if src_h % 2 == 0:
        dst_h = src_h // 2
    if src_w % 2 == 0:
        dst_w = src_w // 2
    down: List[List[float]] = []
    for dy in range(dst_h):
        y = min(src_h - 1, 2 * dy)
        r_m2 = h_blur[max(0, y - 2)]
        r_m1 = h_blur[max(0, y - 1)]
        r_0 = h_blur[y]
        r_p1 = h_blur[min(src_h - 1, y + 1)]
        r_p2 = h_blur[min(src_h - 1, y + 2)]
        row_out = [0.0] * dst_w
        for dx in range(dst_w):
            x = min(src_w - 1, 2 * dx)
            row_out[dx] = (
                r_m2[x] + 4.0 * r_m1[x] + 6.0 * r_0[x] + 4.0 * r_p1[x] + r_p2[x]
            ) * 0.0625
        down.append(row_out)
    return down


def _pyr_up_once_py(rows: List[List[float]], target_h: int, target_w: int) -> List[List[float]]:
    """Bilinear upsample helper for Laplacian pyramid detail band reconstruction."""
    src_h = len(rows)
    src_w = len(rows[0]) if src_h else 0
    if src_h == 0 or src_w == 0:
        return [[0.0] * target_w for _ in range(target_h)]
    out: List[List[float]] = []
    for y in range(target_h):
        sy = min(src_h - 1, y * 0.5)
        y0 = int(sy)
        y1 = min(src_h - 1, y0 + 1)
        fy = sy - y0
        r0 = rows[y0]
        r1 = rows[y1]
        row_out = [0.0] * target_w
        for x in range(target_w):
            sx = min(src_w - 1, x * 0.5)
            x0 = int(sx)
            x1 = min(src_w - 1, x0 + 1)
            fx = sx - x0
            top = r0[x0] * (1.0 - fx) + r0[x1] * fx
            bot = r1[x0] * (1.0 - fx) + r1[x1] * fx
            row_out[x] = top * (1.0 - fy) + bot * fy
        out.append(row_out)
    return out


def build_gaussian_pyramid(frame_gray, levels: int = PYRAMID_LEVELS) -> List:
    """Build a multi-level Gaussian pyramid (PyEVM GDown pattern).

    Returns list `[L0, L1, ..., L_{levels}]` where `L0` is full-resolution
    luminance and `L_{levels}` is downsampled by `2**levels`.
    """
    if HAS_NUMPY and isinstance(frame_gray, np.ndarray):
        img = frame_gray
        if img.ndim == 3:
            img = (
                0.299 * img[:, :, 0].astype(np.float32)
                + 0.587 * img[:, :, 1].astype(np.float32)
                + 0.114 * img[:, :, 2].astype(np.float32)
            )
        else:
            img = img.astype(np.float32)

        pyr = [img]
        k = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
        for _ in range(levels):
            if HAS_CV2:
                img = cv2.pyrDown(img)
            else:
                padded_h = np.pad(img, ((0, 0), (2, 2)), mode="edge")
                blur_h = (
                    k[0] * padded_h[:, 0:-4]
                    + k[1] * padded_h[:, 1:-3]
                    + k[2] * padded_h[:, 2:-2]
                    + k[3] * padded_h[:, 3:-1]
                    + k[4] * padded_h[:, 4:]
                )
                padded_v = np.pad(blur_h, ((2, 2), (0, 0)), mode="edge")
                blur_v = (
                    k[0] * padded_v[0:-4, :]
                    + k[1] * padded_v[1:-3, :]
                    + k[2] * padded_v[2:-2, :]
                    + k[3] * padded_v[3:-1, :]
                    + k[4] * padded_v[4:, :]
                )
                img = blur_v[::2, ::2]
            pyr.append(img)
        return pyr

    rows = _to_2d_luminance_list(frame_gray)
    pyr_py = [rows]
    for _ in range(levels):
        rows = _pyr_down_once_py(rows)
        pyr_py.append(rows)
    return pyr_py


def build_laplacian_pyramid(frame_gray, levels: int = PYRAMID_LEVELS) -> List:
    """Build a multi-level Laplacian pyramid (PyEVM LDown pattern).

    Each level `i < levels` holds the spatial bandpass residual `G_i - pyrUp(G_{i+1})`,
    and the coarsest level `levels` holds the Gaussian residual `G_{levels}`.
    """
    g_pyr = build_gaussian_pyramid(frame_gray, levels=levels)
    lap: List = []

    if HAS_NUMPY and isinstance(g_pyr[0], np.ndarray):
        for i in range(levels):
            curr = g_pyr[i]
            nxt = g_pyr[i + 1]
            h, w = curr.shape[:2]
            if HAS_CV2:
                up = cv2.pyrUp(nxt, dstsize=(w, h))
            else:
                up = np.repeat(np.repeat(nxt, 2, axis=0), 2, axis=1)[:h, :w]
            lap.append(curr - up)
        lap.append(g_pyr[-1])
        return lap

    for i in range(levels):
        curr = g_pyr[i]
        nxt = g_pyr[i + 1]
        h = len(curr)
        w = len(curr[0]) if h else 0
        up = _pyr_up_once_py(nxt, h, w)
        diff = [
            [curr[y][x] - up[y][x] for x in range(w)]
            for y in range(h)
        ]
        lap.append(diff)
    lap.append(g_pyr[-1])
    return lap


def gaussian_pyramid_downsample_3(frame_gray) -> Tuple[int, int, Sequence[float]]:
    """Apply 3-level Gaussian pyramid downsampling (1640x1232 -> 205x154).

    Returns (width, height, flat_luminance_values).
    """
    pyr = build_gaussian_pyramid(frame_gray, levels=PYRAMID_LEVELS)
    coarsest = pyr[-1]
    if HAS_NUMPY and isinstance(coarsest, np.ndarray):
        h, w = coarsest.shape[:2]
        return int(w), int(h), coarsest.ravel()

    h = len(coarsest)
    w = len(coarsest[0]) if h else 0
    flat = [float(v) for r in coarsest for v in r]
    return w, h, flat


# ---------------------------------------------------------------------------
# Temporal Bandpass Filters (PyEVM + vidmag ideal FFT + Butterworth SOS)
# ---------------------------------------------------------------------------

def linear_detrend(trace: Sequence[float]) -> List[float]:
    """Remove DC offset and linear illumination drift from a 1D luminance trace."""
    n = len(trace)
    if n == 0:
        return []
    x_mean = 0.5 * (n - 1)
    y_mean = sum(trace) / float(n)
    denom = sum((i - x_mean) ** 2 for i in range(n)) or 1.0
    slope = sum((i - x_mean) * (float(trace[i]) - y_mean) for i in range(n)) / denom
    return [float(trace[i]) - (y_mean + slope * (i - x_mean)) for i in range(n)]


def ideal_fft_bandpass_1d(
    trace: Sequence[float], low_hz: float, high_hz: float, fs: float
) -> List[float]:
    """Ideal FFT-domain temporal bandpass filter (PyEVM & vidmag baseline pattern).

    Zeroes all spectral components outside `[low_hz, high_hz]` Hz and transforms
    back to the time domain via inverse real FFT.
    """
    n = len(trace)
    if n == 0:
        return []
    if HAS_NUMPY:
        arr = np.asarray(trace, dtype=np.float64)
        spec = np.fft.rfft(arr)
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        mask = (freqs >= low_hz) & (freqs <= high_hz)
        spec[~mask] = 0.0
        return np.fft.irfft(spec, n=n).tolist()

    # Exact pure-Python DFT -> ideal mask -> inverse real DFT
    half = n // 2
    two_pi_over_n = 2.0 * math.pi / float(n)
    active_bins: List[Tuple[int, complex]] = []
    for k in range(1, half + 1):
        freq = k * fs / float(n)
        if low_hz <= freq <= high_hz:
            theta = -two_pi_over_n * k
            c_step = math.cos(theta)
            s_step = math.sin(theta)
            c, s = 1.0, 0.0
            re, im = 0.0, 0.0
            for val in trace:
                re += val * c
                im += val * s
                c, s = c * c_step - s * s_step, s * c_step + c * s_step
            active_bins.append((k, complex(re, im)))

    out = [0.0] * n
    inv_n = 1.0 / float(n)
    for k, Xk in active_bins:
        weight = inv_n if (n % 2 == 0 and k == half) else (2.0 * inv_n)
        theta = two_pi_over_n * k
        c_step = math.cos(theta)
        s_step = math.sin(theta)
        c, s = 1.0, 0.0
        xr, xi = Xk.real, Xk.imag
        for t in range(n):
            out[t] += weight * (xr * c - xi * s)
            c, s = c * c_step - s * s_step, s * c_step + c * s_step
    return out


def iir_first_order_bandpass_1d(
    trace: Sequence[float], low_hz: float, high_hz: float, fs: float
) -> List[float]:
    """PyEVM streaming first-order IIR bandpass (`lowpass_high - lowpass_low`)."""
    if not trace:
        return []
    r_high = min(0.99, max(0.01, (2.0 * math.pi * high_hz) / (fs + 2.0 * math.pi * high_hz)))
    r_low = min(0.99, max(0.001, (2.0 * math.pi * low_hz) / (fs + 2.0 * math.pi * low_hz)))
    lp_high = float(trace[0])
    lp_low = float(trace[0])
    out: List[float] = []
    for val in trace:
        v = float(val)
        lp_high = (1.0 - r_high) * lp_high + r_high * v
        lp_low = (1.0 - r_low) * lp_low + r_low * v
        out.append(lp_high - lp_low)
    return out


def temporal_bandpass_1d(
    trace: Sequence[float], config: EVMConfig
) -> List[float]:
    """Dispatch temporal filtering (Butterworth SOS, ideal FFT, or first-order IIR)."""
    centered = linear_detrend(trace)
    mode = config.temporal_filter
    if mode == "ideal_fft":
        return ideal_fft_bandpass_1d(
            centered, config.band_low_hz, config.band_high_hz, config.fps
        )
    if mode == "iir_first_order":
        return iir_first_order_bandpass_1d(
            centered, config.band_low_hz, config.band_high_hz, config.fps
        )
    # Default: zero-phase 4th-order Butterworth SOS (half-order forward+backward)
    pass_order = max(2, config.butterworth_order // 2)
    sos = design_butterworth_bandpass_sos(
        config.band_low_hz,
        config.band_high_hz,
        config.fps,
        order=pass_order,
    )
    return sosfiltfilt_1d(sos, centered)


# ---------------------------------------------------------------------------
# Seat ROI Geometry & <65 MB Volatile Ring Buffer
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# FFT -> Peak -> BPM + Per-Seat SNR (AlgorithmicPlanet MIT pattern retuned
# from heart-rate band to 0.2-1.0 Hz respiratory band over seat ROIs)
# ---------------------------------------------------------------------------

def extract_respiratory_rate_from_fft(
    freqs: Sequence[float],
    mags: Sequence[float],
    band_low_hz: float,
    band_high_hz: float,
    fps: float,
    sample_count: int,
) -> Tuple[float, float, float, float, float]:
    """Extract (peak_freq_hz, bpm, snr, peak_mag, noise_floor) from FFT magnitudes.

    Retunes AlgorithmicPlanet's `find_heart_rate` FFT-peak -> BPM pattern from
    cardiac frequencies (0.8–3.0 Hz) to breathing (0.2–1.0 Hz = 12–60 BPM),
    adding parabolic sub-bin interpolation and passband-median SNR calculation.
    """
    in_band_indices = [
        i
        for i, f in enumerate(freqs)
        if band_low_hz <= f <= band_high_hz
    ]
    if not in_band_indices:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    peak_idx = max(in_band_indices, key=lambda idx: mags[idx])
    peak_freq = float(freqs[peak_idx])
    peak_mag = float(mags[peak_idx])

    # Parabolic sub-bin interpolation recovers off-grid breathing frequencies
    # cleanly without inflating noise-only SNR.
    if 0 < peak_idx < len(mags) - 1:
        a, b, c = float(mags[peak_idx - 1]), float(mags[peak_idx]), float(mags[peak_idx + 1])
        denom_p = a - 2.0 * b + c
        if abs(denom_p) > 1e-12:
            delta = max(-0.5, min(0.5, 0.5 * (a - c) / denom_p))
            df = fps / float(max(1, sample_count))
            peak_freq = float(freqs[peak_idx]) + delta * df
            peak_mag = max(b, b - 0.25 * (a - c) * delta)

    # Robust median noise floor inside respiratory band excluding peak ± 2 bins
    noise_bins = [
        float(mags[i])
        for i in in_band_indices
        if abs(i - peak_idx) > 2
    ]
    noise_floor = median(noise_bins)
    snr = (peak_mag / noise_floor) if noise_floor > 1e-12 else 0.0
    bpm = peak_freq * 60.0
    return peak_freq, bpm, snr, peak_mag, noise_floor


def analyze_respiratory_trace(
    trace: Sequence[float],
    seat_id: str,
    config: EVMConfig,
) -> SeatEVMResult:
    """Run temporal bandpass (0.2–1.0 Hz) + Hann FFT + respiratory SNR on a 1D trace."""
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
            temporal_filter_used=config.temporal_filter,
        )

    # 1. Temporal bandpass filter (PyEVM / Butterworth SOS / ideal FFT)
    filtered = temporal_bandpass_1d(trace, config)

    # 2. Apply Hann window to suppress spectral leakage
    win = hann_window(n)
    windowed = [filtered[i] * win[i] * 2.0 for i in range(n)]

    # 3. Real FFT magnitude spectrum
    freqs, mags = rfft_magnitude(windowed, config.fps)

    # 4. FFT-peak -> BPM + SNR (AlgorithmicPlanet pattern retuned to 0.2-1.0 Hz)
    peak_freq, bpm, snr, peak_mag, noise_floor = extract_respiratory_rate_from_fft(
        freqs=freqs,
        mags=mags,
        band_low_hz=config.band_low_hz,
        band_high_hz=config.band_high_hz,
        fps=config.fps,
        sample_count=n,
    )

    # 5. Compare ONLY against calibrated threshold from kill_test.py (never hardcoded)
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
        bpm=round(bpm, 2),
        snr=round(snr, 3),
        peak_magnitude=round(peak_mag, 6),
        noise_floor=round(noise_floor, 6),
        exceeds_threshold=exceeds,
        threshold_calibrated=threshold_calibrated,
        calibrated_threshold=config.calibrated_snr_threshold,
        freqs_hz=vis_freqs,
        magnitudes=vis_mags,
        temporal_filter_used=config.temporal_filter,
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
                    filtered = temporal_bandpass_1d(cell_series, self.config)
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
    """Synthesize a luminance trace with a weak breathing sine buried in noise + drift."""
    rng = random.Random(seed)
    n = int(round(duration_s * fps))
    trace: List[float] = []
    for i in range(n):
        t = i / fps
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
    parser = argparse.ArgumentParser(description="ODC Phase 1/2 EVM Respiration Engine")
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
    parser.add_argument(
        "--filter",
        choices=VALID_TEMPORAL_FILTERS,
        default="butterworth_sos",
        help="Temporal bandpass filter mode",
    )
    args = parser.parse_args()

    if args.self_test:
        cfg = EVMConfig(temporal_filter=args.filter)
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
        print("=== ODC Phase 2 Refined EVM Engine Self-Test ===")
        print(f"Temporal filter      : {cfg.temporal_filter} (PyEVM / Butterworth SOS)")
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
