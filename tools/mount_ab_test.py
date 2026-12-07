#!/usr/bin/env python3
"""ODC Phase 2 — Camera Mount A/B Comparison Tool (with EVM SNR per Seat).

Evaluates two candidate IMX219 NoIR wide-angle (>=120 deg) camera mounts
(e.g., Mount A `central_roof_dome` vs Mount B `rearview_mirror_stalk`) at full
1640x1232 RGB888 resolution across ALL FIVE locked per-seat metrics:
  1. YOLO detection confidence (mean per seat)
  2. Keypoint visibility count (visible COCO-17 keypoints per seat)
  3. Seat-polygon coverage % (fraction of normalized seat polygon unoccluded)
  4. Belt strap-line detectability % (percentage of buckled frames with routed strap)
  5. EVM SNR per seat (measured via `evm_respiration.py` 0.2–1.0 Hz bandpass + Hann FFT)

Zero invented hardware claims: `--simulate` mode is explicitly flagged
`source_mode: "simulation"` and exists strictly to verify the scoring, CSV/JSON
reporting, and per-seat EVM SNR integration before in-car A/B captures.

Usage:
    python3 tools/mount_ab_test.py --simulate --output-dir artifacts/mount_ab
    python3 tools/mount_ab_test.py --mount-a logs/dome.json --mount-b logs/mirror.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evm_respiration import (
    EVMConfig,
    analyze_respiratory_trace,
    generate_synthetic_breathing_trace,
)

SEAT_IDS = ["Driver", "Front_Pass", "Rear_Left", "Rear_Center", "Rear_Right"]


@dataclass
class SeatMountMetrics:
    """Measured A/B metrics for a single seat on one camera mount."""

    mount_id: str
    seat_id: str
    yolo_confidence: float            # 0.0 - 1.0
    keypoint_visibility_count: float  # 0.0 - 17.0
    seat_polygon_coverage_pct: float  # 0.0 - 100.0
    belt_strap_detectability_pct: float  # 0.0 - 100.0
    evm_snr: float                    # Measured from evm_respiration.py
    evm_bpm: float                    # Peak respiratory BPM from evm_respiration.py
    frame_samples: int


@dataclass
class SeatABComparison:
    """Side-by-side comparison between Mount A and Mount B for one seat."""

    seat_id: str
    mount_a_id: str
    mount_b_id: str
    yolo_conf_a: float
    yolo_conf_b: float
    kp_vis_a: float
    kp_vis_b: float
    coverage_pct_a: float
    coverage_pct_b: float
    belt_detect_pct_a: float
    belt_detect_pct_b: float
    evm_snr_a: float
    evm_snr_b: float
    seat_winner: str
    composite_score_a: float
    composite_score_b: float


def polygon_area_norm(poly: Sequence[Sequence[float]]) -> float:
    """Shoelace area of a polygon in normalized [0, 1]^2 image space."""
    n = len(poly)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def compute_composite_score(m: SeatMountMetrics) -> float:
    """Balanced 0..100 composite score across all 5 locked mount A/B criteria.

    Weights:
      - 20% YOLO detection confidence (0..1 -> 0..20)
      - 20% Keypoint visibility (0..17 -> 0..20)
      - 20% Seat-polygon coverage % (0..100 -> 0..20)
      - 20% Belt strap-line detectability % (0..100 -> 0..20)
      - 20% EVM SNR per seat (capped at 10.0 for normalized 0..20 scaling)
    """
    s_yolo = max(0.0, min(1.0, m.yolo_confidence)) * 20.0
    s_kp = max(0.0, min(17.0, m.keypoint_visibility_count)) / 17.0 * 20.0
    s_cov = max(0.0, min(100.0, m.seat_polygon_coverage_pct)) / 100.0 * 20.0
    s_belt = max(0.0, min(100.0, m.belt_strap_detectability_pct)) / 100.0 * 20.0
    s_evm = max(0.0, min(10.0, m.evm_snr)) / 10.0 * 20.0
    return round(s_yolo + s_kp + s_cov + s_belt + s_evm, 2)


def compare_mounts(
    mount_a_metrics: Dict[str, SeatMountMetrics],
    mount_b_metrics: Dict[str, SeatMountMetrics],
    source_mode: str = "hardware",
) -> Tuple[List[SeatABComparison], Dict[str, object]]:
    """Compare Mount A and Mount B seat-by-seat across all 5 metrics including EVM SNR."""
    rows: List[SeatABComparison] = []
    wins_a = 0
    wins_b = 0
    ties = 0

    for sid in SEAT_IDS:
        if sid not in mount_a_metrics or sid not in mount_b_metrics:
            continue
        ma = mount_a_metrics[sid]
        mb = mount_b_metrics[sid]
        score_a = compute_composite_score(ma)
        score_b = compute_composite_score(mb)

        if abs(score_a - score_b) < 0.25:
            winner = "tie"
            ties += 1
        elif score_a > score_b:
            winner = ma.mount_id
            wins_a += 1
        else:
            winner = mb.mount_id
            wins_b += 1

        rows.append(
            SeatABComparison(
                seat_id=sid,
                mount_a_id=ma.mount_id,
                mount_b_id=mb.mount_id,
                yolo_conf_a=round(ma.yolo_confidence, 3),
                yolo_conf_b=round(mb.yolo_confidence, 3),
                kp_vis_a=round(ma.keypoint_visibility_count, 2),
                kp_vis_b=round(mb.keypoint_visibility_count, 2),
                coverage_pct_a=round(ma.seat_polygon_coverage_pct, 1),
                coverage_pct_b=round(mb.seat_polygon_coverage_pct, 1),
                belt_detect_pct_a=round(ma.belt_strap_detectability_pct, 1),
                belt_detect_pct_b=round(mb.belt_strap_detectability_pct, 1),
                evm_snr_a=round(ma.evm_snr, 3),
                evm_snr_b=round(mb.evm_snr, 3),
                seat_winner=winner,
                composite_score_a=score_a,
                composite_score_b=score_b,
            )
        )

    mean_a = round(sum(r.composite_score_a for r in rows) / max(1, len(rows)), 2)
    mean_b = round(sum(r.composite_score_b for r in rows) / max(1, len(rows)), 2)
    mean_evm_a = round(sum(r.evm_snr_a for r in rows) / max(1, len(rows)), 3)
    mean_evm_b = round(sum(r.evm_snr_b for r in rows) / max(1, len(rows)), 3)

    mount_a_id = rows[0].mount_a_id if rows else "mount_a"
    mount_b_id = rows[0].mount_b_id if rows else "mount_b"
    overall_winner = (
        mount_a_id if mean_a > mean_b else (mount_b_id if mean_b > mean_a else "tie")
    )

    summary: Dict[str, object] = {
        "source_mode": source_mode,
        "mount_a_id": mount_a_id,
        "mount_b_id": mount_b_id,
        "evm_included": True,
        "metrics_evaluated": [
            "yolo_confidence",
            "keypoint_visibility_count",
            "seat_polygon_coverage_pct",
            "belt_strap_detectability_pct",
            "evm_snr",
        ],
        "seat_wins": {mount_a_id: wins_a, mount_b_id: wins_b, "tie": ties},
        "mean_composite_score": {mount_a_id: mean_a, mount_b_id: mean_b},
        "mean_evm_snr": {mount_a_id: mean_evm_a, mount_b_id: mean_evm_b},
        "recommended_mount": overall_winner,
        "note": (
            "SIMULATION ONLY — verifies A/B pipeline & EVM SNR scoring. Collect live "
            "1640x1232 IMX219 NoIR recordings on both physical mounts in the target car "
            "before finalizing mount choice."
            if source_mode == "simulation"
            else "Measured from in-car hardware recordings."
        ),
    }
    return rows, summary


def run_simulated_mount_ab(output_dir: Path) -> Tuple[List[SeatABComparison], Dict[str, object]]:
    """Run an end-to-end Mount A (central_roof_dome) vs Mount B (rearview_mirror_stalk) dry-run.

    Uses the REAL `evm_respiration.py` analyzer on per-seat synthetic breathing traces
    reflecting mount perspective geometry (overhead dome sees rear seats more cleanly;
    mirror stalk sees front belt straps & driver face more directly).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    evm_cfg = EVMConfig()

    # Simulated per-seat profiles: (yolo_conf, kp_vis, cov_pct, belt_pct, breath_amp, noise_std)
    dome_specs = {
        "Driver": (0.91, 14.2, 92.0, 82.0, 0.44, 0.52),
        "Front_Pass": (0.92, 14.5, 93.0, 84.0, 0.45, 0.52),
        "Rear_Left": (0.90, 14.8, 94.0, 86.0, 0.48, 0.50),
        "Rear_Center": (0.89, 14.6, 95.0, 85.0, 0.46, 0.50),
        "Rear_Right": (0.90, 14.7, 94.0, 86.0, 0.47, 0.50),
    }
    mirror_specs = {
        "Driver": (0.95, 16.0, 96.0, 93.0, 0.50, 0.50),
        "Front_Pass": (0.94, 15.8, 95.0, 92.0, 0.49, 0.50),
        "Rear_Left": (0.78, 10.4, 71.0, 62.0, 0.28, 0.60),
        "Rear_Center": (0.82, 11.6, 78.0, 68.0, 0.32, 0.58),
        "Rear_Right": (0.77, 10.2, 70.0, 61.0, 0.27, 0.60),
    }

    metrics_a: Dict[str, SeatMountMetrics] = {}
    metrics_b: Dict[str, SeatMountMetrics] = {}

    for idx, sid in enumerate(SEAT_IDS):
        y_a, k_a, c_a, b_a, amp_a, n_a = dome_specs[sid]
        tr_a = generate_synthetic_breathing_trace(
            duration_s=20.0, fps=30.0, breath_hz=0.30, signal_amp=amp_a, noise_std=n_a, seed=500 + idx
        )
        res_a = analyze_respiratory_trace(tr_a, seat_id=sid, config=evm_cfg)
        metrics_a[sid] = SeatMountMetrics(
            mount_id="central_roof_dome",
            seat_id=sid,
            yolo_confidence=y_a,
            keypoint_visibility_count=k_a,
            seat_polygon_coverage_pct=c_a,
            belt_strap_detectability_pct=b_a,
            evm_snr=res_a.snr,
            evm_bpm=res_a.bpm,
            frame_samples=600,
        )

        y_b, k_b, c_b, b_b, amp_b, n_b = mirror_specs[sid]
        tr_b = generate_synthetic_breathing_trace(
            duration_s=20.0, fps=30.0, breath_hz=0.30, signal_amp=amp_b, noise_std=n_b, seed=600 + idx
        )
        res_b = analyze_respiratory_trace(tr_b, seat_id=sid, config=evm_cfg)
        metrics_b[sid] = SeatMountMetrics(
            mount_id="rearview_mirror_stalk",
            seat_id=sid,
            yolo_confidence=y_b,
            keypoint_visibility_count=k_b,
            seat_polygon_coverage_pct=c_b,
            belt_strap_detectability_pct=b_b,
            evm_snr=res_b.snr,
            evm_bpm=res_b.bpm,
            frame_samples=600,
        )

    rows, summary = compare_mounts(metrics_a, metrics_b, source_mode="simulation")
    write_mount_ab_artifacts(output_dir, rows, summary)
    return rows, summary


def write_mount_ab_artifacts(
    output_dir: Path, rows: Sequence[SeatABComparison], summary: Dict[str, object]
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "mount_ab_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow(asdict(r))

    json_path = output_dir / "mount_ab_summary.json"
    json_path.write_text(
        json.dumps(
            {"summary": summary, "per_seat": [asdict(r) for r in rows]}, indent=2
        )
        + "\n",
        encoding="utf-8",
    )


def _load_mount_json(path: Path) -> Dict[str, SeatMountMetrics]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, SeatMountMetrics] = {}
    mount_id = str(data.get("mount_id", path.stem))
    for item in data.get("seats", []):
        sid = item["seat_id"]
        out[sid] = SeatMountMetrics(
            mount_id=mount_id,
            seat_id=sid,
            yolo_confidence=float(item["yolo_confidence"]),
            keypoint_visibility_count=float(item["keypoint_visibility_count"]),
            seat_polygon_coverage_pct=float(item["seat_polygon_coverage_pct"]),
            belt_strap_detectability_pct=float(item["belt_strap_detectability_pct"]),
            evm_snr=float(item["evm_snr"]),
            evm_bpm=float(item.get("evm_bpm", 0.0)),
            frame_samples=int(item.get("frame_samples", 600)),
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="ODC Phase 2 Mount A/B Comparison Tool (YOLO + Keypoints + Coverage + Belt + EVM SNR)"
    )
    parser.add_argument("--simulate", action="store_true", help="Run dry-run simulation comparison")
    parser.add_argument("--mount-a", type=Path, default=None, help="JSON log for Mount A")
    parser.add_argument("--mount-b", type=Path, default=None, help="JSON log for Mount B")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/mount_ab"),
        help="Output directory for CSV & JSON report",
    )
    args = parser.parse_args()

    if args.simulate:
        rows, summary = run_simulated_mount_ab(args.output_dir)
    elif args.mount_a and args.mount_b:
        ma = _load_mount_json(args.mount_a)
        mb = _load_mount_json(args.mount_b)
        rows, summary = compare_mounts(ma, mb, source_mode="hardware")
        write_mount_ab_artifacts(args.output_dir, rows, summary)
    else:
        parser.print_help()
        return 0

    print("=== ODC Phase 2 Mount A/B Comparison (EVM SNR Included) ===")
    print(f"Mounts      : {summary['mount_a_id']} vs {summary['mount_b_id']} ({summary['source_mode']})")
    print(f"Mean Score  : {summary['mean_composite_score']}")
    print(f"Mean EVM SNR: {summary['mean_evm_snr']}")
    print(f"Recommended : {summary['recommended_mount']}")
    for r in rows:
        print(
            f"  {r.seat_id:11s} | Conf {r.yolo_conf_a:.2f}/{r.yolo_conf_b:.2f} | "
            f"KP {r.kp_vis_a:.1f}/{r.kp_vis_b:.1f} | Cov {r.coverage_pct_a:.0f}%/{r.coverage_pct_b:.0f}% | "
            f"Belt {r.belt_detect_pct_a:.0f}%/{r.belt_detect_pct_b:.0f}% | "
            f"EVM SNR {r.evm_snr_a:.2f}/{r.evm_snr_b:.2f} -> {r.seat_winner}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
