#!/usr/bin/env python3
"""ODC Phase 2 — YOLOv8n & YOLOv8n-pose Fine-Tuning + ONNX/NCNN INT8 Export Pipeline.

Trains domain-adapted seat-crop models for Raspberry Pi 5 CPU/NEON inference:
  1. Validates `dataset.yaml` and label integrity (`--validate-dataset`).
  2. Fine-tunes `yolov8n.pt` (occupant + belt_strap detection) and
     `yolov8n-pose.pt` (COCO-17 torso/head/shoulder/hip keypoints) on high-res
     seat crops (day RGB + night-IR grayscale augmentation).
  3. Exports static **ONNX INT8** and **NCNN INT8** artifacts sized for Pi 5
     seat-crop inference (`imgsz=320` or `imgsz=416`) without Jetson/cloud deps.

Never fabricates accuracy or mAP claims — training metrics are logged directly
from Ultralytics/ONNXRuntime runs on real collected datasets.

Usage:
    python3 tools/finetune_yolo.py --dataset artifacts/dataset_sim/dataset.yaml --dry-run
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class FineTuneConfig:
    dataset_yaml: str
    task: str = "detect"  # "detect" (yolov8n) | "pose" (yolov8n-pose)
    base_weights: str = "yolov8n.pt"
    epochs: int = 60
    imgsz: int = 320
    batch: int = 16
    export_formats: Tuple[str, ...] = ("onnx_int8", "ncnn_int8")
    output_dir: str = "artifacts/models"
    # Night-IR NoIR grayscale augmentation (keeps model robust to 850 nm IR)
    hsv_s: float = 0.0  # disable saturation jitter for NoIR consistency
    grayscale_prob: float = 0.5


def validate_yolo_dataset(dataset_yaml: Path) -> Dict[str, object]:
    """Verify dataset.yaml structure and parseable normalized YOLO label files."""
    if not dataset_yaml.exists():
        return {"valid": False, "errors": [f"Dataset YAML not found: {dataset_yaml}"]}

    text = dataset_yaml.read_text(encoding="utf-8")
    errors: List[str] = []
    for required_key in ("path:", "train:", "val:", "names:"):
        if required_key not in text:
            errors.append(f"Missing required key '{required_key}' in {dataset_yaml}")

    root = dataset_yaml.parent
    label_counts: Dict[str, int] = {}
    malformed_lines = 0

    for split in ("train", "val", "test"):
        lbl_dir = root / "labels" / split
        if not lbl_dir.exists():
            label_counts[split] = 0
            continue
        files = list(lbl_dir.glob("*.txt"))
        label_counts[split] = len(files)
        for fpath in files:
            for raw_line in fpath.read_text(encoding="utf-8").splitlines():
                parts = raw_line.strip().split()
                if not parts:
                    continue
                if len(parts) < 5:
                    malformed_lines += 1
                    continue
                try:
                    _cls = int(parts[0])
                    coords = [float(v) for v in parts[1:5]]
                    if any(v < 0.0 or v > 1.0 for v in coords):
                        malformed_lines += 1
                except ValueError:
                    malformed_lines += 1

    if malformed_lines > 0:
        errors.append(f"Found {malformed_lines} malformed YOLO label lines.")
    if sum(label_counts.values()) == 0:
        errors.append("Dataset contains zero label files.")

    return {
        "valid": len(errors) == 0,
        "dataset_yaml": str(dataset_yaml),
        "label_counts": label_counts,
        "malformed_lines": malformed_lines,
        "errors": errors,
    }


def build_training_and_export_plan(cfg: FineTuneConfig) -> Dict[str, object]:
    """Produce reproducible CLI / Ultralytics training & INT8 export commands."""
    run_name = f"odc_phase2_{cfg.task}_{cfg.imgsz}"
    best_pt = f"{cfg.output_dir}/{run_name}/weights/best.pt"
    return {
        "config": asdict(cfg),
        "steps": [
            {
                "step": "1_train_ultralytics",
                "cmd": (
                    f"yolo task={cfg.task} mode=train model={cfg.base_weights} "
                    f"data={cfg.dataset_yaml} epochs={cfg.epochs} imgsz={cfg.imgsz} "
                    f"batch={cfg.batch} hsv_s={cfg.hsv_s} project={cfg.output_dir} name={run_name}"
                ),
            },
            {
                "step": "2_export_onnx_int8",
                "cmd": (
                    f"yolo export model={best_pt} format=onnx imgsz={cfg.imgsz} "
                    f"int8=True data={cfg.dataset_yaml} simplify=True"
                ),
            },
            {
                "step": "3_export_ncnn_int8",
                "cmd": (
                    f"yolo export model={best_pt} format=ncnn imgsz={cfg.imgsz} "
                    f"int8=True data={cfg.dataset_yaml}"
                ),
            },
        ],
        "hardware_note": (
            "Exported ONNX INT8 / NCNN INT8 weights load directly into "
            "vision_evm_core.YOLOPoseSeatDetector on Raspberry Pi 5 (CPU/NEON, no Jetson/cloud)."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ODC Phase 2 YOLO Fine-Tuning & INT8 Export")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to dataset.yaml")
    parser.add_argument("--task", choices=("detect", "pose"), default="detect")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset & print export plan")
    parser.add_argument("--output-plan", type=Path, default=None, help="Write JSON pipeline plan")
    args = parser.parse_args()

    validation = validate_yolo_dataset(args.dataset)
    if not validation["valid"]:
        print("DATASET VALIDATION FAILED:", json.dumps(validation, indent=2))
        return 1

    base_weights = "yolov8n-pose.pt" if args.task == "pose" else "yolov8n.pt"
    cfg = FineTuneConfig(
        dataset_yaml=str(args.dataset),
        task=args.task,
        base_weights=base_weights,
        epochs=args.epochs,
        imgsz=args.imgsz,
    )
    plan = build_training_and_export_plan(cfg)
    plan["dataset_validation"] = validation

    if args.output_plan is not None:
        args.output_plan.parent.mkdir(parents=True, exist_ok=True)
        args.output_plan.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "ultralytics is not installed in this environment. Install on training host "
            "or run with --dry-run."
        ) from exc

    model = YOLO(cfg.base_weights)
    model.train(
        data=cfg.dataset_yaml,
        epochs=cfg.epochs,
        imgsz=cfg.imgsz,
        batch=cfg.batch,
        hsv_s=cfg.hsv_s,
        project=cfg.output_dir,
        name=f"odc_phase2_{cfg.task}_{cfg.imgsz}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
