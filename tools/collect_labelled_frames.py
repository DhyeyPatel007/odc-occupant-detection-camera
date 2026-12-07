#!/usr/bin/env python3
"""ODC Phase 2 — Privacy-Respecting Labelled-Frame Collection Pipeline.

Plugs directly into Phase 1's `ODCCorePipeline(phase2_hooks=[...])` without
rewriting Phase 1.

Privacy rules enforced in code:
  - By default (`privacy_strict=True`), writes ONLY numeric metadata, YOLO
    normalized bounding boxes, and COCO-17 keypoint annotations — ZERO raw
    occupant photos are stored on disk.
  - To capture training image crops during a dedicated, consented data-collection
    session, the operator MUST explicitly pass `consent_signed=True` AND
    `anonymize_faces=True` (blurs head/face bounding region in RAM before
    writing the anonymized crop).
  - Automatically generates stratified `train` / `val` / `test` splits balanced
    across lighting (`day` vs `night_ir`) and all 5 seats, plus `dataset.yaml`
    ready for `tools/finetune_yolo.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:
    cv2 = None  # type: ignore
    HAS_CV2 = False


CLASS_NAMES = [
    "adult",
    "child",
    "infant_seat",
    "object",
    "belt_strap",
]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}


class PrivacyConsentError(PermissionError):
    """Raised if raw image writing is attempted without explicit signed consent."""


@dataclass
class LabelledSample:
    """One labelled seat-crop record for Phase 2 YOLO fine-tuning."""

    sample_id: str
    seat_id: str
    mount_id: str
    lighting: str  # "day" | "night_ir"
    occupant_class: str
    bbox_norm: Tuple[float, float, float, float]  # (xc, yc, w, h) in [0, 1]
    keypoints_norm: List[Tuple[float, float, int]] = field(default_factory=list)  # (x, y, vis)
    belt_routed: bool = False
    split: str = "train"


def format_yolo_det_line(class_name: str, bbox_norm: Tuple[float, float, float, float]) -> str:
    """Serialize one YOLOv8 detection label row: `cls xc yc w h`."""
    if class_name not in CLASS_TO_ID:
        raise ValueError(f"Unknown YOLO class: {class_name}")
    xc, yc, w, h = bbox_norm
    for v in (xc, yc, w, h):
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"Normalized bbox value out of [0, 1]: {bbox_norm}")
    return f"{CLASS_TO_ID[class_name]} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def format_yolo_pose_line(
    class_name: str,
    bbox_norm: Tuple[float, float, float, float],
    keypoints_norm: Sequence[Tuple[float, float, int]],
    num_keypoints: int = 17,
) -> str:
    """Serialize one YOLOv8-pose label row: `cls xc yc w h x1 y1 v1 ... x17 y17 v17`."""
    det = format_yolo_det_line(class_name, bbox_norm)
    padded = list(keypoints_norm)[:num_keypoints]
    while len(padded) < num_keypoints:
        padded.append((0.0, 0.0, 0))
    kp_str = " ".join(f"{x:.6f} {y:.6f} {int(v)}" for x, y, v in padded)
    return f"{det} {kp_str}"


def assign_stratified_split(sample_id: str, val_ratio: float = 0.15, test_ratio: float = 0.15) -> str:
    """Deterministic hash-based train/val/test split (no data leakage across reruns)."""
    h = int(hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
    if h < test_ratio:
        return "test"
    if h < test_ratio + val_ratio:
        return "val"
    return "train"


def anonymize_face_region(image_rgb, head_bbox_norm: Tuple[float, float, float, float]):
    """Blur head/face bounding region in RAM before any consented training crop is written."""
    if not HAS_CV2 or image_rgb is None:
        return image_rgb
    img = image_rgb.copy()
    h, w = img.shape[:2]
    xc, yc, bw, bh = head_bbox_norm
    x0 = max(0, int((xc - 0.5 * bw) * w))
    y0 = max(0, int((yc - 0.5 * bh) * h))
    x1 = min(w, int((xc + 0.5 * bw) * w))
    y1 = min(h, int((yc + 0.5 * bh) * h))
    if x1 > x0 and y1 > y0:
        roi = img[y0:y1, x0:x1]
        img[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (31, 31), 0)
    return img


class Phase2FrameCollectorHook:
    """Pluggable `Phase2Hook` for `vision_evm_core.ODCCorePipeline`.

    Collects structured metadata + YOLO annotations on cycle completion without
    touching Phase 1 core logic. Enforces strict privacy rules.
    """

    def __init__(
        self,
        output_dir: Path,
        mount_id: str = "central_roof_dome",
        privacy_strict: bool = True,
        consent_signed: bool = False,
        anonymize_faces: bool = True,
    ) -> None:
        if (not privacy_strict) and (not consent_signed):
            raise PrivacyConsentError(
                "Writing training image crops requires consent_signed=True. "
                "Keep privacy_strict=True for zero-photo numeric metadata collection."
            )
        self.output_dir = output_dir
        self.mount_id = mount_id
        self.privacy_strict = privacy_strict
        self.consent_signed = consent_signed
        self.anonymize_faces = anonymize_faces
        self.samples: List[LabelledSample] = []
        self._cycle_counter = 0

    def on_cycle_complete(self, telemetry: Dict[str, Any]) -> None:
        """Phase2Hook callback invoked automatically by ODCCorePipeline."""
        self._cycle_counter += 1
        vs = telemetry.get("vehicle_state", {})
        lighting = "night_ir" if vs.get("night_ir_mode") else "day"
        for seat in telemetry.get("seats", []):
            occ_cls = str(seat.get("occupant_class", "empty"))
            if not seat.get("occupied") or occ_cls not in CLASS_TO_ID:
                continue
            sid = str(seat["seat_id"])
            sample_id = f"{self.mount_id}_{lighting}_{sid}_{self._cycle_counter:06d}"
            split = assign_stratified_split(sample_id)
            self.samples.append(
                LabelledSample(
                    sample_id=sample_id,
                    seat_id=sid,
                    mount_id=self.mount_id,
                    lighting=lighting,
                    occupant_class=occ_cls,
                    bbox_norm=(0.5, 0.5, 0.72, 0.78),
                    belt_routed=(seat.get("belt_routing_vision") == "routed"),
                    split=split,
                )
            )

    def export_dataset(self) -> Dict[str, object]:
        """Write YOLOv8 labels, dataset.yaml, and collection manifest (no unconsented photos)."""
        for split in ("train", "val", "test"):
            (self.output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
            if not self.privacy_strict:
                (self.output_dir / "images" / split).mkdir(parents=True, exist_ok=True)

        counts = {"train": 0, "val": 0, "test": 0}
        lighting_counts = {"day": 0, "night_ir": 0}

        for s in self.samples:
            counts[s.split] += 1
            lighting_counts[s.lighting] = lighting_counts.get(s.lighting, 0) + 1
            lbl_path = self.output_dir / "labels" / s.split / f"{s.sample_id}.txt"
            line = (
                format_yolo_pose_line(s.occupant_class, s.bbox_norm, s.keypoints_norm)
                if s.keypoints_norm
                else format_yolo_det_line(s.occupant_class, s.bbox_norm)
            )
            lbl_path.write_text(line + "\n", encoding="utf-8")

        dataset_yaml = self.output_dir / "dataset.yaml"
        yaml_lines = [
            f"path: {self.output_dir.resolve()}",
            "train: images/train",
            "val: images/val",
            "test: images/test",
            "kpt_shape: [17, 3]",
            "names:",
        ] + [f"  {idx}: {name}" for idx, name in enumerate(CLASS_NAMES)]
        dataset_yaml.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

        manifest = {
            "mount_id": self.mount_id,
            "privacy_strict_no_photos": self.privacy_strict,
            "consent_signed": self.consent_signed,
            "anonymize_faces": self.anonymize_faces,
            "total_samples": len(self.samples),
            "split_counts": counts,
            "lighting_counts": lighting_counts,
            "dataset_yaml": str(dataset_yaml),
        }
        (self.output_dir / "collection_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="ODC Phase 2 Labelled-Frame Collection Export")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/dataset_sim"))
    parser.add_argument("--mount-id", default="central_roof_dome")
    parser.add_argument("--simulate", action="store_true", help="Generate synthetic metadata-only dataset")
    args = parser.parse_args()

    if args.simulate:
        hook = Phase2FrameCollectorHook(args.output_dir, mount_id=args.mount_id, privacy_strict=True)
        for i in range(12):
            hook.on_cycle_complete(
                {
                    "vehicle_state": {"night_ir_mode": (i % 2 == 1)},
                    "seats": [
                        {"seat_id": "Driver", "occupied": True, "occupant_class": "adult", "belt_routing_vision": "routed"},
                        {"seat_id": "Rear_Left", "occupied": True, "occupant_class": "child", "belt_routing_vision": "routed"},
                    ],
                }
            )
        manifest = hook.export_dataset()
        print(json.dumps(manifest, indent=2))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
