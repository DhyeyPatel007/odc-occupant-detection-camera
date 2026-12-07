#!/usr/bin/env python3
"""Interactive seat-polygon ROI calibration helper for ODC Phase 1.

Loads a transient frame (from Picamera2 at 1640x1232 RGB888, a local calibration
image, or a webcam) in RAM only — never writes occupant photos to disk — and
lets the operator click 4+ polygon corners for each of the 5 seats plus the
footwell mask, saving normalized [0.0, 1.0] coordinates to config/seat_rois.json.

Usage:
    python3 config/calibrate_rois.py --source picamera2 --output config/seat_rois.json
    python3 config/calibrate_rois.py --source path/to/empty_cabin_frame.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

REQUIRED_WIDTH = 1640
REQUIRED_HEIGHT = 1232
SEAT_ORDER = ["Driver", "Front_Pass", "Rear_Left", "Rear_Center", "Rear_Right"]
FOOTWELL_ZONE = "Rear_Footwell"


def normalize_polygon(
    points_px: Sequence[Tuple[float, float]], width: int, height: int
) -> List[List[float]]:
    """Convert pixel (x, y) vertices to normalized [0.0, 1.0] coordinates."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid frame dimensions: {width}x{height}")
    if len(points_px) < 3:
        raise ValueError("A seat polygon requires at least 3 vertices.")
    normalized: List[List[float]] = []
    for x, y in points_px:
        nx = round(min(max(float(x) / float(width), 0.0), 1.0), 4)
        ny = round(min(max(float(y) / float(height), 0.0), 1.0), 4)
        normalized.append([nx, ny])
    return normalized


def validate_rois_config(config: Dict) -> List[str]:
    """Validate seat ROI configuration schema and normalized coordinate bounds."""
    errors: List[str] = []
    mount = config.get("mount_profile", {})
    w = mount.get("capture_width")
    h = mount.get("capture_height")
    if (w, h) != (REQUIRED_WIDTH, REQUIRED_HEIGHT):
        errors.append(
            f"Camera capture mode must be {REQUIRED_WIDTH}x{REQUIRED_HEIGHT} RGB888 "
            f"(got {w}x{h}). 1920x1080 and 640x480 crop the IMX219 sensor."
        )

    seats = config.get("seats", [])
    seat_ids = [s.get("seat_id") for s in seats]
    for expected in SEAT_ORDER:
        if expected not in seat_ids:
            errors.append(f"Missing required seat polygon: {expected}")

    for seat in seats:
        poly = seat.get("polygon_norm", [])
        if len(poly) < 3:
            errors.append(f"Seat {seat.get('seat_id')} has fewer than 3 vertices.")
        for pt in poly:
            if len(pt) != 2 or not (0.0 <= pt[0] <= 1.0 and 0.0 <= pt[1] <= 1.0):
                errors.append(
                    f"Seat {seat.get('seat_id')} has out-of-range vertex {pt}."
                )

    footwell = config.get("footwell_mask", {})
    fw_poly = footwell.get("polygon_norm", [])
    if len(fw_poly) < 3:
        errors.append("footwell_mask must contain at least 3 vertices.")
    return errors


def _capture_transient_frame(source: str):
    """Grab one transient calibration frame into RAM (no photo saved to disk)."""
    import cv2  # type: ignore

    if source == "picamera2":
        from picamera2 import Picamera2  # type: ignore

        picam = Picamera2()
        cfg = picam.create_still_configuration(
            main={"size": (REQUIRED_WIDTH, REQUIRED_HEIGHT), "format": "RGB888"}
        )
        picam.configure(cfg)
        picam.start()
        frame = picam.capture_array()
        picam.stop()
        return frame

    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read calibration frame from camera {source}")
        return frame

    frame = cv2.imread(source)
    if frame is None:
        raise FileNotFoundError(f"Could not read image at {source}")
    return frame


def run_interactive_calibration(source: str, output_path: Path) -> None:
    """Open an OpenCV window to click polygon corners for all 5 seats + footwell."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    existing = json.loads(output_path.read_text(encoding="utf-8"))
    frame = _capture_transient_frame(source)
    height, width = frame.shape[:2]

    zones = SEAT_ORDER + [FOOTWELL_ZONE]
    collected: Dict[str, List[Tuple[int, int]]] = {z: [] for z in zones}
    idx = 0
    window = "ODC Phase 1 ROI Calibration (Click corners | n=next | u=undo | s=save | q=quit)"

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and idx < len(zones):
            collected[zones[idx]].append((int(x), int(y)))

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)

    while True:
        canvas = frame.copy()
        for z_i, zone_name in enumerate(zones):
            pts = collected[zone_name]
            color = (0, 220, 130) if z_i < idx else ((0, 180, 255) if z_i == idx else (120, 120, 120))
            for px, py in pts:
                cv2.circle(canvas, (px, py), 5, color, -1)
            if len(pts) >= 2:
                cv2.polylines(
                    canvas,
                    [np.array(pts, dtype=np.int32)],
                    isClosed=(z_i < idx),
                    color=color,
                    thickness=2,
                )

        current_label = zones[idx] if idx < len(zones) else "COMPLETE (press 's' to save)"
        cv2.putText(
            canvas,
            f"Active zone: {current_label} | Vertices: {len(collected.get(current_label, []))}",
            (20, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(window, canvas)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("u") and idx < len(zones) and collected[zones[idx]]:
            collected[zones[idx]].pop()
        elif key == ord("n") and idx < len(zones):
            if len(collected[zones[idx]]) >= 3:
                idx += 1
        elif key == ord("s"):
            seat_by_id = {s["seat_id"]: s for s in existing["seats"]}
            for seat_id in SEAT_ORDER:
                if len(collected[seat_id]) >= 3:
                    seat_by_id[seat_id]["polygon_norm"] = normalize_polygon(
                        collected[seat_id], width, height
                    )
            if len(collected[FOOTWELL_ZONE]) >= 3:
                existing["footwell_mask"]["polygon_norm"] = normalize_polygon(
                    collected[FOOTWELL_ZONE], width, height
                )
            errors = validate_rois_config(existing)
            if errors:
                print("Validation errors:", errors, file=sys.stderr)
            else:
                output_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
                print(f"Saved normalized ROI polygons to {output_path} (no frame image saved).")
                break

    cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description="ODC Phase 1 Seat ROI Calibration Helper")
    parser.add_argument(
        "--source",
        default="picamera2",
        help="Capture source: 'picamera2', camera index (e.g. '0'), or path to an empty-cabin image",
    )
    parser.add_argument(
        "--output",
        default="config/seat_rois.json",
        help="Path to seat_rois.json to update",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate an existing seat_rois.json without opening a GUI window",
    )
    args = parser.parse_args()
    out_path = Path(args.output)

    if args.validate_only:
        cfg = json.loads(out_path.read_text(encoding="utf-8"))
        errors = validate_rois_config(cfg)
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        print(f"OK: {out_path} passed schema and 1640x1232 sensor-mode validation.")
        return 0

    run_interactive_calibration(args.source, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
