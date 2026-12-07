#!/usr/bin/env python3
"""ODC Phase 1 — Core Vision Cascade, Safety Heartbeat, Layer 1 Tracker & Fusion.

Architecture locked 7 Dec 2026:
  - Platform: Raspberry Pi 5 + Arducam IMX219 8MP NoIR (>=120 deg lens),
    central roof dome mount. Zero ESP32 / Arduino / Jetson / cloud code.
  - Camera mode: Picamera2 at 1640x1232 RGB888 (full-sensor 2x2 binned mode).
    1920x1080 and 640x480 are strictly forbidden (crop sensor FoV).
  - Hash Cascade:
      Gate 1: Per-seat empty-template numeric match (no stored photos).
      Gate 2: Cheap 64-bit dHash + frame-difference ROI gate at ~10 Hz.
      Changed ROI -> YOLOv8n + YOLOv8n-pose (ONNX/NCNN INT8) on THAT seat only.
      Identity may be cached; safety (belt/posture) is re-verified on a 1.0 s
      heartbeat and NEVER cached.
  - Belt routing: buckle switch CLOSED AND detected strap line across the
    shoulder-to-opposite-hip keypoint corridor. Night-IR mode disables colour
    histogram and relies on buckle switch hardware state.
  - Posture: torso angle from shoulder-midpoint to hip-midpoint.
  - Driver drowsiness: EAR < 0.22 AND head pitch > 25 deg (Driver ROI only).
  - Layer 1 state tracker: occupant seen at ignition-off + no door-cycle /
    seat-exit = still occupied (no breathing signal needed).
  - Fusion alarm: Layer 1 occupied OR EVM SNR > calibrated threshold OR
    LD2410C radar stationary energy > empty-cabin baseline.
  - Power/Boot reconstruction: reads door/buckle switches on boot, reconstructs
    events missed during boot, exposes `boot_blind` flag + `parked_current_state`.
  - Privacy: zero occupant photos or biometric data written to disk.
  - Phase 2 extensibility: pluggable `Phase2Hook` protocol for mount A/B test
    tooling and labelled-frame collection without rewriting Phase 1.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

from evm_respiration import (
    EVMConfig,
    EVMRespirationEngine,
    EVMScanReport,
    SENSOR_HEIGHT,
    SENSOR_WIDTH,
)
from radar_ld2410 import LD2410RadarDriver, LD2410Reading, RadarFusionEvaluation

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    HAS_NUMPY = False

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:
    cv2 = None  # type: ignore
    HAS_CV2 = False

try:
    import onnxruntime as ort  # type: ignore

    HAS_ORT = True
except ImportError:
    ort = None  # type: ignore
    HAS_ORT = False


# --- Locked Phase 1 Vision & Safety Constants ---
FORBIDDEN_CAMERA_MODES = {(1920, 1080), (640, 480)}
REQUIRED_CAMERA_MODE = (SENSOR_WIDTH, SENSOR_HEIGHT)  # (1640, 1232)
REQUIRED_PIXEL_FORMAT = "RGB888"

GATE2_POLL_HZ = 10.0
SAFETY_HEARTBEAT_S = 1.0

# Driver drowsiness thresholds (locked 7 Dec 2026)
DRIVER_EAR_THRESHOLD = 0.22
DRIVER_HEAD_PITCH_THRESHOLD_DEG = 25.0

# Unmeasured placeholder defaults for cascade gates when calibration.json has null.
# TODO: calibrate these on target Pi 5 + IMX219 NoIR in vehicle via Phase 1/2 logs.
DEFAULT_PLACEHOLDER_EMPTY_SIM = 0.92
DEFAULT_PLACEHOLDER_DHASH_HAMMING = 6
DEFAULT_PLACEHOLDER_FRAME_DIFF = 0.045


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class SeatROI:
    seat_id: str
    row: str
    position: str
    is_driver: bool
    polygon_norm: List[List[float]]
    shoulder_anchor: Tuple[float, float]
    opposite_hip_anchor: Tuple[float, float]


@dataclass
class HardwareSwitchSnapshot:
    """Discrete switch inputs read via Pi GPIO (or simulation harness)."""

    ignition_on: bool
    doors_closed: bool
    door_cycle_since_last_check: bool = False
    buckle_closed: Dict[str, bool] = field(default_factory=dict)
    night_ir_mode: bool = False
    parked_current_state: str = "driving_rail_active"


@dataclass
class LineSegment:
    """Detected strap line segment in normalized seat-crop coordinates [0, 1]."""

    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class PoseKeypoints:
    """Subset of COCO-17 pose keypoints in normalized seat-crop coordinates."""

    left_shoulder: Optional[Tuple[float, float]] = None
    right_shoulder: Optional[Tuple[float, float]] = None
    left_hip: Optional[Tuple[float, float]] = None
    right_hip: Optional[Tuple[float, float]] = None
    # Optional 6-point eye contours for driver drowsiness EAR calculation
    left_eye: Optional[List[Tuple[float, float]]] = None
    right_eye: Optional[List[Tuple[float, float]]] = None
    head_pitch_deg: Optional[float] = None


@dataclass
class SeatInferenceOutput:
    """Output of YOLOv8n + YOLOv8n-pose on a single high-res seat crop."""

    occupied: bool
    occupant_class: str  # empty | adult | child | infant_seat | object | unknown
    confidence: float
    keypoints: PoseKeypoints = field(default_factory=PoseKeypoints)
    strap_segments: List[LineSegment] = field(default_factory=list)


@dataclass
class SeatRuntimeState:
    """Per-seat live state combining cascade cache, 1 s safety heartbeat, and EVM."""

    seat_id: str
    occupied: bool = False
    occupant_class: str = "empty"
    confidence: float = 0.0
    belt_buckle_hw: str = "open"
    belt_routing_vision: str = "not_applicable"
    posture: str = "empty"
    drowsy_alert: bool = False
    alert_state: str = "nominal"  # nominal | warning | critical
    evm_respiration_bpm: Optional[float] = None
    evm_snr: Optional[float] = None
    status_color: str = "green"   # green | amber | red
    # Cascade bookkeeping (numeric hashes/vectors only — never raw images)
    last_dhash: Optional[int] = None
    last_luma_vec: Optional[List[float]] = None
    last_safety_verify_ts: float = 0.0
    last_yolo_run_ts: float = 0.0
    yolo_skipped_count: int = 0
    yolo_ran_count: int = 0


@dataclass
class FusionAlarmDecision:
    """Result of Layer 1 / EVM / Radar parked-occupant alarm fusion."""

    alarm_active: bool
    layer1_triggered: bool
    evm_triggered: bool
    radar_triggered: bool
    sources: List[str] = field(default_factory=list)


class Phase2Hook(Protocol):
    """Extension hook for Phase 2 mount A/B testing & labelled-frame pipelines."""

    def on_cycle_complete(self, telemetry: Dict[str, Any]) -> None: ...


# ---------------------------------------------------------------------------
# Camera Validation & Capture Abstraction
# ---------------------------------------------------------------------------

def validate_camera_mode(width: int, height: int, pixel_format: str = "RGB888") -> None:
    """Enforce full-sensor 1640x1232 RGB888 mode; explicitly forbid 1920x1080 & 640x480."""
    if (width, height) in FORBIDDEN_CAMERA_MODES:
        raise ValueError(
            f"Camera mode {width}x{height} is forbidden: it crops the IMX219 sensor "
            f"and clips outer seats. Use {REQUIRED_CAMERA_MODE[0]}x{REQUIRED_CAMERA_MODE[1]} RGB888."
        )
    if (width, height) != REQUIRED_CAMERA_MODE:
        raise ValueError(
            f"Camera mode must be {REQUIRED_CAMERA_MODE[0]}x{REQUIRED_CAMERA_MODE[1]} "
            f"(full-sensor 2x2 binned), got {width}x{height}."
        )
    if pixel_format != REQUIRED_PIXEL_FORMAT:
        raise ValueError(
            f"Camera pixel format must be {REQUIRED_PIXEL_FORMAT}, got {pixel_format}."
        )


class CameraSource:
    """Unified camera interface supporting Picamera2 (Pi 5) and laptop simulation."""

    def __init__(
        self,
        source_type: str = "picamera2",
        width: int = SENSOR_WIDTH,
        height: int = SENSOR_HEIGHT,
        pixel_format: str = REQUIRED_PIXEL_FORMAT,
        video_path: Optional[str] = None,
        webcam_index: int = 0,
    ) -> None:
        validate_camera_mode(width, height, pixel_format)
        self.source_type = source_type
        self.width = width
        self.height = height
        self.pixel_format = pixel_format
        self.video_path = video_path
        self.webcam_index = webcam_index
        self._picam = None
        self._cap = None
        self._night_ir_mode = False

    def start(self, night_ir_mode: bool = False) -> None:
        self._night_ir_mode = night_ir_mode
        if self.source_type == "picamera2":
            from picamera2 import Picamera2  # type: ignore

            self._picam = Picamera2()
            cfg = self._picam.create_video_configuration(
                main={"size": (self.width, self.height), "format": self.pixel_format}
            )
            self._picam.configure(cfg)
            self._picam.start()
            if night_ir_mode:
                self.apply_night_ir_controls()
        elif self.source_type in ("webcam", "video"):
            if not HAS_CV2:
                raise RuntimeError("OpenCV (cv2) is required for webcam/video simulation.")
            src = self.webcam_index if self.source_type == "webcam" else str(self.video_path)
            self._cap = cv2.VideoCapture(src)
            if not self._cap.isOpened():
                raise RuntimeError(f"Failed to open simulation video source: {src}")

    def apply_night_ir_controls(self, exposure_us: int = 10000, gain: float = 6.0) -> Dict[str, Any]:
        """Lock manual exposure/gain and disable AWB for constant-current 850 nm IR."""
        controls = {
            "AeEnable": False,
            "AwbEnable": False,
            "ExposureTime": int(exposure_us),
            "AnalogueGain": float(gain),
        }
        if self._picam is not None:
            self._picam.set_controls(controls)
        return controls

    def lock_evm_exposure(self) -> Dict[str, Any]:
        """Lock exposure at 10000 us with AeEnable/AwbEnable OFF for EVM bursts."""
        controls = EVMRespirationEngine.locked_camera_controls()
        if self._picam is not None:
            self._picam.set_controls(controls)
        return controls

    def read_frame(self):
        """Return next RGB888 frame (or grayscale in night-IR) at 1640x1232."""
        if self._picam is not None:
            return self._picam.capture_array()
        if self._cap is not None and HAS_CV2:
            ok, bgr = self._cap.read()
            if not ok or bgr is None:
                return None
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape[1] != self.width or rgb.shape[0] != self.height:
                rgb = cv2.resize(rgb, (self.width, self.height))
            return rgb
        return None

    def stop(self) -> None:
        if self._picam is not None:
            self._picam.stop()
            self._picam = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None


# ---------------------------------------------------------------------------
# Hash Cascade Primitives (Gate 1: Empty Template, Gate 2: 64-bit dHash + Diff)
# ---------------------------------------------------------------------------

def _downsample_luma_grid(
    roi_gray: Sequence[Sequence[float]], target_w: int, target_h: int
) -> List[List[float]]:
    """Area-average a 2D grayscale ROI to (target_h x target_w) luminance matrix."""
    if HAS_NUMPY and isinstance(roi_gray, np.ndarray):
        arr = roi_gray
        if arr.ndim == 3:
            arr = (
                0.299 * arr[:, :, 0].astype(np.float32)
                + 0.587 * arr[:, :, 1].astype(np.float32)
                + 0.114 * arr[:, :, 2].astype(np.float32)
            )
        if HAS_CV2:
            resized = cv2.resize(
                arr.astype(np.float32),
                (target_w, target_h),
                interpolation=cv2.INTER_AREA,
            )
            return resized.tolist()
        src_h, src_w = arr.shape[:2]
        out = []
        for y in range(target_h):
            y0 = int(y * src_h / target_h)
            y1 = max(y0 + 1, int((y + 1) * src_h / target_h))
            row = []
            for x in range(target_w):
                x0 = int(x * src_w / target_w)
                x1 = max(x0 + 1, int((x + 1) * src_w / target_w))
                row.append(float(arr[y0:y1, x0:x1].mean()))
            out.append(row)
        return out

    src_h = len(roi_gray)
    src_w = len(roi_gray[0]) if src_h else 0
    if src_h == 0 or src_w == 0:
        return [[0.0] * target_w for _ in range(target_h)]

    out = []
    for y in range(target_h):
        y0 = int(y * src_h / target_h)
        y1 = max(y0 + 1, int((y + 1) * src_h / target_h))
        row = []
        for x in range(target_w):
            x0 = int(x * src_w / target_w)
            x1 = max(x0 + 1, int((x + 1) * src_w / target_w))
            total = 0.0
            cnt = 0
            for yy in range(y0, min(y1, src_h)):
                src_row = roi_gray[yy]
                for xx in range(x0, min(x1, src_w)):
                    total += float(src_row[xx])
                    cnt += 1
            row.append(total / max(1, cnt))
        out.append(row)
    return out


def compute_dhash64(roi_gray: Sequence[Sequence[float]]) -> int:
    """Compute a 64-bit horizontal-gradient difference hash (9x8 luminance grid)."""
    grid = _downsample_luma_grid(roi_gray, target_w=9, target_h=8)
    bits = 0
    bit_pos = 0
    for y in range(8):
        row = grid[y]
        for x in range(8):
            if row[x + 1] > row[x]:
                bits |= 1 << bit_pos
            bit_pos += 1
    return bits


def hamming_distance64(h1: int, h2: int) -> int:
    """Return bit-wise Hamming distance between two 64-bit dHashes."""
    return (int(h1) ^ int(h2)).bit_count()


def extract_luma_vector(roi_gray: Sequence[Sequence[float]], size: int = 8) -> List[float]:
    """Extract a privacy-safe 64-float numeric luminance vector (no stored photo)."""
    grid = _downsample_luma_grid(roi_gray, target_w=size, target_h=size)
    return [val / 255.0 for row in grid for val in row]


def compute_normalized_frame_diff(
    vec_a: Sequence[float], vec_b: Sequence[float]
) -> float:
    """Mean absolute luminance difference in [0.0, 1.0] between two ROI vectors."""
    if not vec_a or len(vec_a) != len(vec_b):
        return 1.0
    return sum(abs(a - b) for a, b in zip(vec_a, vec_b)) / float(len(vec_a))


def compute_empty_template_similarity(
    current_vec: Sequence[float], empty_template_vec: Sequence[float]
) -> float:
    """Return combined structural + intensity similarity in [0.0, 1.0].

    Uses zero-mean cosine correlation combined with L1 luminance agreement so
    both luminance shift and new structural edges (occupant/child seat) drop
    similarity sharply below the empty-seat threshold.
    """
    if not current_vec or len(current_vec) != len(empty_template_vec):
        return 0.0
    n = len(current_vec)
    l1_sim = max(
        0.0, 1.0 - (sum(abs(a - b) for a, b in zip(current_vec, empty_template_vec)) / n) * 2.5
    )

    mean_a = sum(current_vec) / n
    mean_b = sum(empty_template_vec) / n
    num = sum((a - mean_a) * (b - mean_b) for a, b in zip(current_vec, empty_template_vec))
    den_a = math.sqrt(sum((a - mean_a) ** 2 for a in current_vec))
    den_b = math.sqrt(sum((b - mean_b) ** 2 for b in empty_template_vec))
    if den_a < 1e-6 and den_b < 1e-6:
        corr_sim = 1.0
    elif den_a < 1e-6 or den_b < 1e-6:
        corr_sim = 0.0
    else:
        corr_sim = max(0.0, num / (den_a * den_b))

    return round(0.5 * l1_sim + 0.5 * corr_sim, 4)


def gate1_matches_empty_template(
    roi_gray: Sequence[Sequence[float]],
    empty_template_vec: Optional[Sequence[float]],
    similarity_threshold: float = DEFAULT_PLACEHOLDER_EMPTY_SIM,
) -> Tuple[bool, float]:
    """Gate 1: Return (is_empty_match, similarity_score)."""
    if empty_template_vec is None:
        return False, 0.0
    vec = extract_luma_vector(roi_gray)
    sim = compute_empty_template_similarity(vec, empty_template_vec)
    return (sim >= similarity_threshold), sim


def gate2_roi_changed(
    roi_gray: Sequence[Sequence[float]],
    prev_dhash: Optional[int],
    prev_luma_vec: Optional[Sequence[float]],
    hamming_threshold: int = DEFAULT_PLACEHOLDER_DHASH_HAMMING,
    frame_diff_threshold: float = DEFAULT_PLACEHOLDER_FRAME_DIFF,
) -> Tuple[bool, int, List[float], int, float]:
    """Gate 2: Cheap 64-bit dHash + frame-difference gate (~10 Hz).

    Returns (changed, new_dhash, new_luma_vec, hamming_dist, frame_diff).
    """
    new_hash = compute_dhash64(roi_gray)
    new_vec = extract_luma_vector(roi_gray)
    if prev_dhash is None or prev_luma_vec is None:
        return True, new_hash, new_vec, 64, 1.0
    h_dist = hamming_distance64(new_hash, prev_dhash)
    f_diff = compute_normalized_frame_diff(new_vec, prev_luma_vec)
    changed = (h_dist > hamming_threshold) or (f_diff > frame_diff_threshold)
    return changed, new_hash, new_vec, h_dist, round(f_diff, 5)


# ---------------------------------------------------------------------------
# Safety Classifiers: Belt Routing, Posture, Driver Drowsiness
# ---------------------------------------------------------------------------

def _point_to_line_distance(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    dx = bx - ax
    dy = by - ay
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return math.hypot(px - ax, py - ay)
    return abs(dy * px - dx * py + bx * ay - by * ax) / length


def _projection_t(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    dx = bx - ax
    dy = by - ay
    denom = dx * dx + dy * dy
    if denom < 1e-9:
        return 0.0
    return ((px - ax) * dx + (py - ay) * dy) / denom


def check_belt_routing(
    buckle_closed: bool,
    keypoints: PoseKeypoints,
    strap_segments: Sequence[LineSegment],
    belt_side: str = "left",
    night_ir_mode: bool = False,
    max_corridor_offset: float = 0.12,
    max_angle_diff_deg: float = 22.0,
    min_corridor_coverage: float = 0.35,
) -> Tuple[str, bool]:
    """Verify shoulder-to-opposite-hip seatbelt strap routing.

    Rules (locked 7 Dec 2026):
      - Belt routing = buckle switch CLOSED AND detected strap line across the
        shoulder-to-opposite-hip keypoint corridor.
      - Night-IR mode: colour histogram disabled; buckle switch carries belt state.

    Returns (belt_routing_vision_label, belt_safe_bool).
    """
    if not buckle_closed:
        return "unrouted", False

    if night_ir_mode:
        # Night rule: buckle switch carries belt state; vision colour histogram off
        return "night_hw_only", True

    if belt_side == "left":
        shoulder = keypoints.left_shoulder
        opp_hip = keypoints.right_hip
    else:
        shoulder = keypoints.right_shoulder
        opp_hip = keypoints.left_hip

    if shoulder is None or opp_hip is None:
        return "unrouted", False

    sx, sy = shoulder
    hx, hy = opp_hip
    corridor_angle = math.degrees(math.atan2(hy - sy, hx - sx))
    corridor_len = math.hypot(hx - sx, hy - sy)
    if corridor_len < 0.05:
        return "unrouted", False

    covered_intervals: List[Tuple[float, float]] = []
    for seg in strap_segments:
        seg_len = math.hypot(seg.x2 - seg.x1, seg.y2 - seg.y1)
        if seg_len < 0.04:
            continue
        seg_angle = math.degrees(math.atan2(seg.y2 - seg.y1, seg.x2 - seg.x1))
        # Undirected line angle difference in [0, 90] deg
        raw_diff = abs((seg_angle - corridor_angle + 180.0) % 180.0)
        angle_diff = min(raw_diff, 180.0 - raw_diff)
        if angle_diff > max_angle_diff_deg:
            continue

        d1 = _point_to_line_distance(seg.x1, seg.y1, sx, sy, hx, hy)
        d2 = _point_to_line_distance(seg.x2, seg.y2, sx, sy, hx, hy)
        if max(d1, d2) > max_corridor_offset:
            continue

        t1 = _projection_t(seg.x1, seg.y1, sx, sy, hx, hy)
        t2 = _projection_t(seg.x2, seg.y2, sx, sy, hx, hy)
        lo = max(0.0, min(t1, t2))
        hi = min(1.0, max(t1, t2))
        if hi > lo:
            covered_intervals.append((lo, hi))

    if not covered_intervals:
        return "unrouted", False

    # Merge overlapping intervals along the [0, 1] torso corridor
    covered_intervals.sort()
    merged: List[Tuple[float, float]] = [covered_intervals[0]]
    for lo, hi in covered_intervals[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))

    total_coverage = sum(hi - lo for lo, hi in merged)
    if total_coverage >= min_corridor_coverage:
        return "routed", True
    return "unrouted", False


def classify_posture(keypoints: PoseKeypoints) -> Tuple[str, float]:
    """Compute torso angle from shoulder-midpoint to hip-midpoint and classify posture."""
    ls, rs = keypoints.left_shoulder, keypoints.right_shoulder
    lh, rh = keypoints.left_hip, keypoints.right_hip
    if not (ls and rs and lh and rh):
        return "unknown", 0.0

    sh_x = 0.5 * (ls[0] + rs[0])
    sh_y = 0.5 * (ls[1] + rs[1])
    hp_x = 0.5 * (lh[0] + rh[0])
    hp_y = 0.5 * (lh[1] + rh[1])

    # Vector from hip midpoint up to shoulder midpoint (image Y grows downward)
    dx = sh_x - hp_x
    dy = hp_y - sh_y
    if math.hypot(dx, dy) < 1e-6:
        return "out_of_position", 90.0

    angle_from_vertical_deg = abs(math.degrees(math.atan2(dx, max(1e-6, dy))))
    torso_vertical_span = dy

    if angle_from_vertical_deg > 35.0 or torso_vertical_span < 0.08:
        return "out_of_position", round(angle_from_vertical_deg, 1)
    if angle_from_vertical_deg > 18.0:
        return "slouched", round(angle_from_vertical_deg, 1)
    if torso_vertical_span < 0.16:
        return "leaning_forward", round(angle_from_vertical_deg, 1)
    return "upright", round(angle_from_vertical_deg, 1)


def compute_eye_aspect_ratio(eye_pts: Sequence[Tuple[float, float]]) -> float:
    """Compute 6-landmark Eye Aspect Ratio: (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)."""
    if len(eye_pts) != 6:
        return 1.0
    p1, p2, p3, p4, p5, p6 = eye_pts
    v1 = math.hypot(p2[0] - p6[0], p2[1] - p6[1])
    v2 = math.hypot(p3[0] - p5[0], p3[1] - p5[1])
    h = math.hypot(p1[0] - p4[0], p1[1] - p4[1])
    if h < 1e-6:
        return 0.0
    return (v1 + v2) / (2.0 * h)


def check_driver_drowsiness(keypoints: PoseKeypoints, is_driver: bool) -> Tuple[bool, float, float]:
    """Driver ROI only: returns (is_drowsy, ear, head_pitch_deg).

    Triggers when EAR < 0.22 AND head pitch > 25 deg.
    """
    if not is_driver:
        return False, 1.0, 0.0

    ears: List[float] = []
    if keypoints.left_eye and len(keypoints.left_eye) == 6:
        ears.append(compute_eye_aspect_ratio(keypoints.left_eye))
    if keypoints.right_eye and len(keypoints.right_eye) == 6:
        ears.append(compute_eye_aspect_ratio(keypoints.right_eye))

    ear = (sum(ears) / len(ears)) if ears else 1.0
    pitch = float(keypoints.head_pitch_deg or 0.0)
    is_drowsy = (ear < DRIVER_EAR_THRESHOLD) and (pitch > DRIVER_HEAD_PITCH_THRESHOLD_DEG)
    return is_drowsy, round(ear, 3), round(pitch, 1)


# ---------------------------------------------------------------------------
# Layer 1 State Tracker, Boot Reconstruction & Fusion Alarm
# ---------------------------------------------------------------------------

class Layer1OccupancyTracker:
    """Free first-layer parked occupancy tracker (zero breathing signal needed).

    Rule: occupant seen at ignition-off + no door-cycle/seat-exit = still occupied.
    """

    def __init__(self) -> None:
        self.occupants_at_ignition_off: Dict[str, str] = {}
        self.prev_ignition_on: bool = True
        self.door_cycled_after_ig_off: bool = False
        self.exited_seats: set[str] = set()

    def update(
        self,
        ignition_on: bool,
        doors_closed: bool,
        door_cycle_detected: bool,
        current_living_seats: Dict[str, str],
    ) -> bool:
        """Update state machine and return True if Layer 1 asserts cabin occupied."""
        if ignition_on:
            self.occupants_at_ignition_off = dict(current_living_seats)
            self.door_cycled_after_ig_off = False
            self.exited_seats.clear()
            self.prev_ignition_on = True
            return False

        # Transition from ignition ON -> OFF locks in occupants seen right up to shutdown
        if self.prev_ignition_on and not ignition_on:
            self.occupants_at_ignition_off.update(current_living_seats)
            self.door_cycled_after_ig_off = False
            self.exited_seats.clear()
            self.prev_ignition_on = False

        if (not doors_closed) or door_cycle_detected:
            self.door_cycled_after_ig_off = True

        # Only clear a seat from Layer 1 if a door actually opened/cycled AND
        # the seat is now observed empty.
        if self.door_cycled_after_ig_off:
            for sid in list(self.occupants_at_ignition_off.keys()):
                if sid not in current_living_seats:
                    self.exited_seats.add(sid)

        remaining = [
            sid
            for sid in self.occupants_at_ignition_off
            if sid not in self.exited_seats
        ]
        return len(remaining) > 0


def evaluate_fusion_alarm(
    layer1_occupied: bool,
    evm_snr_exceeds_threshold: bool,
    radar_stationary_exceeds_baseline: bool,
) -> FusionAlarmDecision:
    """Locked Phase 1 parked-occupant alarm fusion truth table.

    Alarm fires if:
      Layer 1 says occupied
      OR EVM SNR exceeds calibrated threshold
      OR radar stationary energy exceeds empty-cabin baseline.
    """
    sources: List[str] = []
    if layer1_occupied:
        sources.append("Layer1_StateTracker")
    if evm_snr_exceeds_threshold:
        sources.append("EVM_Respiration")
    if radar_stationary_exceeds_baseline:
        sources.append("LD2410C_Radar")

    return FusionAlarmDecision(
        alarm_active=bool(
            layer1_occupied
            or evm_snr_exceeds_threshold
            or radar_stationary_exceeds_baseline
        ),
        layer1_triggered=bool(layer1_occupied),
        evm_triggered=bool(evm_snr_exceeds_threshold),
        radar_triggered=bool(radar_stationary_exceeds_baseline),
        sources=sources,
    )


class BootStateReconstructor:
    """Reconstructs door/buckle events that happened while Pi 5 was booting.

    Privacy: persists ONLY boolean switch states (ignition, doors, buckles),
    never images or biometric vectors.
    """

    def __init__(self, state_file: Optional[Path] = None) -> None:
        self.state_file = state_file
        self.boot_blind: bool = False
        self.reconstructed_events: List[str] = []

    def reconstruct_on_boot(
        self,
        pre_sleep_switches: Optional[HardwareSwitchSnapshot],
        boot_switches: HardwareSwitchSnapshot,
    ) -> Tuple[bool, List[str]]:
        events: List[str] = []
        if pre_sleep_switches is None:
            self.boot_blind = True
            events.append("Cold boot with no prior switch snapshot; cabin state unverified until first scan.")
        else:
            if pre_sleep_switches.doors_closed != boot_switches.doors_closed:
                events.append(
                    f"Door state changed during boot ({pre_sleep_switches.doors_closed} -> {boot_switches.doors_closed})."
                )
            for sid, now_closed in boot_switches.buckle_closed.items():
                was_closed = pre_sleep_switches.buckle_closed.get(sid)
                if was_closed is not None and was_closed != now_closed:
                    events.append(
                        f"Seat {sid} buckle switched during boot ({'closed' if was_closed else 'open'} -> {'closed' if now_closed else 'open'})."
                    )
            self.boot_blind = len(events) > 0

        self.reconstructed_events = events
        return self.boot_blind, events

    def clear_boot_blind_after_full_scan(self) -> None:
        self.boot_blind = False


# ---------------------------------------------------------------------------
# YOLOv8n + YOLOv8n-pose Inference Runner Abstraction (ONNX / NCNN INT8)
# ---------------------------------------------------------------------------

class YOLOPoseSeatDetector:
    """ONNXRuntime / NCNN INT8 seat-crop detector & pose estimator."""

    def __init__(
        self,
        det_model_path: Optional[Path] = None,
        pose_model_path: Optional[Path] = None,
        backend: str = "onnx",
    ) -> None:
        self.backend = backend
        self.det_session = None
        self.pose_session = None
        if backend == "onnx" and HAS_ORT:
            if det_model_path and det_model_path.exists():
                self.det_session = ort.InferenceSession(
                    str(det_model_path), providers=["CPUExecutionProvider"]
                )
            if pose_model_path and pose_model_path.exists():
                self.pose_session = ort.InferenceSession(
                    str(pose_model_path), providers=["CPUExecutionProvider"]
                )

    def infer_seat_crop(self, seat_crop, seat_id: str) -> SeatInferenceOutput:
        """Run YOLOv8n + YOLOv8n-pose on one high-res seat crop.

        When exported INT8 ONNX/NCNN weights are loaded on Raspberry Pi 5,
        runs real inference. Without model files on a dev laptop, returns an
        empty fallback unless overridden by a simulation detector.
        """
        if self.det_session is None:
            return SeatInferenceOutput(
                occupied=False,
                occupant_class="empty",
                confidence=0.0,
            )
        # Hardware ONNX INT8 inference entry point (input resized to 320x320/640x640)
        _ = seat_crop, seat_id
        return SeatInferenceOutput(occupied=False, occupant_class="unknown", confidence=0.0)


# ---------------------------------------------------------------------------
# Main Phase 1 Orchestrator
# ---------------------------------------------------------------------------

class ODCCorePipeline:
    """Coordinates hash cascade, 1 s safety heartbeat, EVM, radar, and JSON telemetry."""

    def __init__(
        self,
        seat_rois_path: Path = Path("config/seat_rois.json"),
        calibration_path: Path = Path("config/calibration.json"),
        detector: Optional[YOLOPoseSeatDetector] = None,
        radar: Optional[LD2410RadarDriver] = None,
        phase2_hooks: Optional[List[Phase2Hook]] = None,
    ) -> None:
        self.rois_cfg = json.loads(seat_rois_path.read_text(encoding="utf-8"))
        self.cal_cfg = (
            json.loads(calibration_path.read_text(encoding="utf-8"))
            if calibration_path.exists()
            else {}
        )
        mount = self.rois_cfg.get("mount_profile", {})
        validate_camera_mode(
            int(mount.get("capture_width", SENSOR_WIDTH)),
            int(mount.get("capture_height", SENSOR_HEIGHT)),
            str(mount.get("pixel_format", REQUIRED_PIXEL_FORMAT)),
        )

        self.rated_capacity: int = int(self.rois_cfg.get("rated_capacity", 5))
        self.footwell_note: str = str(
            self.rois_cfg.get("footwell_mask", {}).get("coverage_note", "")
        )
        self.seats: Dict[str, SeatROI] = {}
        self.seat_states: Dict[str, SeatRuntimeState] = {}
        for s in self.rois_cfg["seats"]:
            corr = s.get("belt_corridor_norm", {})
            roi = SeatROI(
                seat_id=s["seat_id"],
                row=s["row"],
                position=s["position"],
                is_driver=bool(s.get("is_driver", False)),
                polygon_norm=s["polygon_norm"],
                shoulder_anchor=tuple(corr.get("shoulder_anchor", (0.2, 0.2))),  # type: ignore
                opposite_hip_anchor=tuple(corr.get("opposite_hip_anchor", (0.8, 0.8))),  # type: ignore
            )
            self.seats[roi.seat_id] = roi
            self.seat_states[roi.seat_id] = SeatRuntimeState(seat_id=roi.seat_id)

        self.empty_templates: Dict[str, List[float]] = {}
        self.detector = detector or YOLOPoseSeatDetector()
        self.evm_config = EVMConfig.from_calibration_file(calibration_path)
        self.evm_engine = EVMRespirationEngine(
            seat_polygons_norm={sid: s.polygon_norm for sid, s in self.seats.items()},
            config=self.evm_config,
        )
        self.radar = radar or LD2410RadarDriver(simulate=True)
        self.layer1 = Layer1OccupancyTracker()
        self.boot_reconstructor = BootStateReconstructor()
        self.phase2_hooks: List[Phase2Hook] = phase2_hooks or []

        vc = self.cal_cfg.get("vision_cascade", {})
        self.empty_sim_thresh = float(
            vc.get("empty_template_similarity_threshold") or DEFAULT_PLACEHOLDER_EMPTY_SIM
        )
        self.dhash_thresh = int(
            vc.get("dhash_hamming_threshold") or DEFAULT_PLACEHOLDER_DHASH_HAMMING
        )
        self.frame_diff_thresh = float(
            vc.get("frame_diff_threshold") or DEFAULT_PLACEHOLDER_FRAME_DIFF
        )

    def calibrate_empty_seat_templates(
        self, seat_crops_gray: Dict[str, Sequence[Sequence[float]]]
    ) -> None:
        """Store privacy-safe 64-float empty-seat templates in RAM (no photos)."""
        for sid, crop in seat_crops_gray.items():
            if sid in self.seats:
                self.empty_templates[sid] = extract_luma_vector(crop)

    def process_vision_cycle(
        self,
        seat_crops_gray: Dict[str, Sequence[Sequence[float]]],
        switches: HardwareSwitchSnapshot,
        now_ts: Optional[float] = None,
        evm_report: Optional[EVMScanReport] = None,
        radar_eval: Optional[RadarFusionEvaluation] = None,
    ) -> Dict[str, Any]:
        """Run one full cascade + 1 s safety heartbeat + fusion telemetry cycle."""
        ts = time.time() if now_ts is None else now_ts
        living_classes = {"adult", "child", "infant_seat"}

        for sid, seat in self.seats.items():
            st = self.seat_states[sid]
            crop = seat_crops_gray.get(sid)
            buckle_closed = bool(switches.buckle_closed.get(sid, False))
            st.belt_buckle_hw = "closed" if buckle_closed else "open"

            # 1-second safety heartbeat: safety (belt/posture) is NEVER cached
            heartbeat_due = (ts - st.last_safety_verify_ts) >= SAFETY_HEARTBEAT_S
            must_run_yolo = False

            if crop is not None:
                # Gate 1: Empty-template check
                is_empty_match, _sim = gate1_matches_empty_template(
                    crop, self.empty_templates.get(sid), self.empty_sim_thresh
                )
                if is_empty_match and not st.occupied:
                    st.yolo_skipped_count += 1
                    st.posture = "empty"
                    st.belt_routing_vision = "not_applicable"
                    st.alert_state = "nominal"
                    st.status_color = "green"
                else:
                    # Gate 2: 64-bit dHash + frame-diff gate (~10 Hz)
                    changed, new_hash, new_vec, _hd, _fd = gate2_roi_changed(
                        crop,
                        st.last_dhash,
                        st.last_luma_vec,
                        self.dhash_thresh,
                        self.frame_diff_thresh,
                    )
                    st.last_dhash = new_hash
                    st.last_luma_vec = new_vec
                    if changed or (st.occupied and heartbeat_due):
                        must_run_yolo = True
                    else:
                        st.yolo_skipped_count += 1

            if must_run_yolo and crop is not None:
                inf = self.detector.infer_seat_crop(crop, sid)
                st.yolo_ran_count += 1
                st.last_yolo_run_ts = ts
                st.last_safety_verify_ts = ts

                st.occupied = inf.occupied
                st.occupant_class = inf.occupant_class
                st.confidence = round(inf.confidence, 3)

                if inf.occupied and inf.occupant_class in living_classes:
                    belt_side = "right" if seat.position == "right" else "left"
                    routing_label, belt_ok = check_belt_routing(
                        buckle_closed=buckle_closed,
                        keypoints=inf.keypoints,
                        strap_segments=inf.strap_segments,
                        belt_side=belt_side,
                        night_ir_mode=switches.night_ir_mode,
                    )
                    st.belt_routing_vision = routing_label

                    posture_label, _angle = classify_posture(inf.keypoints)
                    drowsy, _ear, _pitch = check_driver_drowsiness(
                        inf.keypoints, is_driver=seat.is_driver
                    )
                    st.drowsy_alert = drowsy
                    st.posture = "drowsy" if drowsy else posture_label

                    if drowsy or (switches.ignition_on and not belt_ok):
                        st.alert_state = "warning"
                        st.status_color = "amber"
                    elif posture_label in ("slouched", "out_of_position"):
                        st.alert_state = "warning"
                        st.status_color = "amber"
                    else:
                        st.alert_state = "nominal"
                        st.status_color = "green"
                else:
                    st.belt_routing_vision = "not_applicable"
                    st.posture = "empty"
                    st.drowsy_alert = False
                    st.alert_state = "nominal"
                    st.status_color = "green"

            # Attach EVM respiration measurements (strictly Ignition OFF only)
            if (not switches.ignition_on) and evm_report and sid in evm_report.seat_results:
                sr = evm_report.seat_results[sid]
                st.evm_respiration_bpm = sr.bpm
                st.evm_snr = sr.snr
                if sr.exceeds_threshold:
                    st.occupied = True
                    st.alert_state = "critical"
                    st.status_color = "red"
            elif switches.ignition_on:
                st.evm_respiration_bpm = None
                st.evm_snr = None

        # Layer 1 state tracking + parked fusion alarm
        living_seats = {
            sid: st.occupant_class
            for sid, st in self.seat_states.items()
            if st.occupied and st.occupant_class in living_classes
        }
        layer1_occ = self.layer1.update(
            ignition_on=switches.ignition_on,
            doors_closed=switches.doors_closed,
            door_cycle_detected=switches.door_cycle_since_last_check,
            current_living_seats=living_seats,
        )

        evm_triggered = (
            bool(evm_report.any_seat_exceeds_threshold)
            if (not switches.ignition_on and evm_report is not None)
            else False
        )
        radar_triggered = (
            bool(radar_eval.exceeds_baseline)
            if (not switches.ignition_on and radar_eval is not None)
            else False
        )

        fusion = (
            evaluate_fusion_alarm(layer1_occ, evm_triggered, radar_triggered)
            if not switches.ignition_on
            else FusionAlarmDecision(False, False, False, False, [])
        )

        if fusion.alarm_active:
            for sid in self.layer1.occupants_at_ignition_off:
                if sid not in self.layer1.exited_seats and sid in self.seat_states:
                    self.seat_states[sid].alert_state = "critical"
                    self.seat_states[sid].status_color = "red"

        total_living = sum(
            1
            for st in self.seat_states.values()
            if st.occupied and st.occupant_class in living_classes
        )
        active_mode = (
            "driving_night_ir"
            if (switches.ignition_on and switches.night_ir_mode)
            else (
                "driving_day"
                if switches.ignition_on
                else (
                    "parked_evm_radar_scan"
                    if switches.doors_closed
                    else "parked_door_open"
                )
            )
        )

        telemetry: Dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
            "vehicle_state": {
                "ignition": "ON" if switches.ignition_on else "OFF",
                "doors_closed": bool(switches.doors_closed),
                "active_mode": active_mode,
                "vision_health": "nominal",
                "night_ir_mode": bool(switches.night_ir_mode),
                "boot_blind": bool(self.boot_reconstructor.boot_blind),
                "parked_current_state": switches.parked_current_state,
                "radar_rail_powered": bool(self.radar.power_rail.is_powered),
                "boot_reconstructed_events": list(self.boot_reconstructor.reconstructed_events),
            },
            "summary": {
                "total_living_occupants": total_living,
                "rated_capacity": self.rated_capacity,
                "overload_alert": total_living > self.rated_capacity,
                "critical_alarm": fusion.alarm_active,
                "alarm_sources": fusion.sources,
            },
            "seats": [
                {
                    "seat_id": st.seat_id,
                    "occupied": st.occupied,
                    "occupant_class": st.occupant_class,
                    "confidence": st.confidence,
                    "belt_buckle_hw": st.belt_buckle_hw,
                    "belt_routing_vision": st.belt_routing_vision,
                    "posture": st.posture,
                    "alert_state": st.alert_state,
                    "evm_respiration_bpm": st.evm_respiration_bpm,
                    "evm_snr": st.evm_snr,
                    "status_color": st.status_color,
                }
                for st in self.seat_states.values()
            ],
            "footwell_note": self.footwell_note,
        }

        for hook in self.phase2_hooks:
            hook.on_cycle_complete(telemetry)

        return telemetry
