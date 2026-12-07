#!/usr/bin/env python3
"""ODC Phase 1 — Week 1 Kill-Test Harness & ROC Threshold Calibrator.

Runs the locked 24-trial protocol (4 repeats x 6 conditions, half day / half night-IR):
  1. empty_chair                   (negative)
  2. backpack_on_chair             (negative)
  3. uncovered_stationary_adult    (positive)
  4. adult_under_thick_blanket     (positive)
  5. shallow_child_under_blanket   (positive)
  6. door_slam_wind_perturbation   (negative)

Each trial acquires a 20 s window (600 frames @ 30 fps) with locked exposure,
runs the exact Butterworth 0.2–1.0 Hz bandpass + Hann FFT respiratory SNR engine
(`evm_respiration.py`) and LD2410C stationary energy check (`radar_ld2410.py`),
logs per-trial results to CSV, computes the ROC curve (`roc_curve.csv`), and
finds the calibrated SNR threshold satisfying:
  - Recall (TPR) >= 90% (>= 0.90)
  - False Positive Rate (FPR) <= 5% (<= 0.05)

Also includes an offline phone-video mode (`--offline-video`) that runs the exact
same EVM analysis on a recorded video file and compares 6 s vs 20 s windows.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from evm_respiration import (
    EVMConfig,
    analyze_respiratory_trace,
    gaussian_pyramid_downsample_3,
    generate_synthetic_breathing_trace,
)
from radar_ld2410 import LD2410RadarDriver

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:
    cv2 = None  # type: ignore
    HAS_CV2 = False


TARGET_MIN_RECALL = 0.90
TARGET_MAX_FPR = 0.05

# Locked 6-condition x 4-repeat = 24-trial matrix
KILL_TEST_CONDITIONS: List[Tuple[str, bool]] = [
    ("empty_chair", False),
    ("backpack_on_chair", False),
    ("uncovered_stationary_adult", True),
    ("adult_under_thick_blanket", True),
    ("shallow_child_under_blanket", True),
    ("door_slam_wind_perturbation", False),
]
REPEATS_PER_CONDITION = 4  # 2 day + 2 night-IR


@dataclass
class TrialResult:
    trial_id: int
    condition: str
    repeat_idx: int
    lighting: str  # "day" | "night_ir"
    expected_occupied: bool
    evm_snr: float
    evm_bpm: float
    peak_freq_hz: float
    radar_stationary_energy: float
    radar_excess_energy: float
    verdict: str  # "TP" | "TN" | "FP" | "FN" | "PENDING_CALIBRATION"


@dataclass
class ROCPoint:
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int
    tpr_recall: float
    fpr: float
    youden_j: float


@dataclass
class ROCSummary:
    total_trials: int
    positives: int
    negatives: int
    auc: float
    meets_target_criteria: bool
    target_min_recall: float
    target_max_fpr: float
    calibrated_snr_threshold: Optional[float]
    operating_recall: Optional[float]
    operating_fpr: Optional[float]
    source_mode: str  # "hardware" | "simulation"
    note: str


def build_24_trial_schedule() -> List[Dict[str, object]]:
    """Build the canonical 24-trial matrix: 6 conditions x 4 repeats (half day, half night-IR)."""
    schedule: List[Dict[str, object]] = []
    tid = 1
    for cond_name, expected_occ in KILL_TEST_CONDITIONS:
        for rep in range(1, REPEATS_PER_CONDITION + 1):
            lighting = "day" if rep <= 2 else "night_ir"
            schedule.append(
                {
                    "trial_id": tid,
                    "condition": cond_name,
                    "repeat_idx": rep,
                    "lighting": lighting,
                    "expected_occupied": expected_occ,
                }
            )
            tid += 1
    return schedule


def compute_roc_curve(trials: Sequence[TrialResult]) -> Tuple[List[ROCPoint], ROCSummary]:
    """Compute ROC curve points, trapezoidal AUC, and optimal calibrated SNR threshold."""
    pos_trials = [t for t in trials if t.expected_occupied]
    neg_trials = [t for t in trials if not t.expected_occupied]
    n_pos = len(pos_trials)
    n_neg = len(neg_trials)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC calculation requires both positive and negative trials.")

    unique_snrs = sorted({t.evm_snr for t in trials}, reverse=True)
    # Include boundary thresholds above max and at 0.0
    thresholds = [round(unique_snrs[0] + 0.5, 4)] + unique_snrs + [0.0]

    points: List[ROCPoint] = []
    for thr in thresholds:
        tp = sum(1 for t in pos_trials if t.evm_snr >= thr)
        fn = n_pos - tp
        fp = sum(1 for t in neg_trials if t.evm_snr >= thr)
        tn = n_neg - fp
        tpr = tp / float(n_pos)
        fpr = fp / float(n_neg)
        points.append(
            ROCPoint(
                threshold=round(thr, 4),
                tp=tp,
                fp=fp,
                tn=tn,
                fn=fn,
                tpr_recall=round(tpr, 4),
                fpr=round(fpr, 4),
                youden_j=round(tpr - fpr, 4),
            )
        )

    # Compute AUC via trapezoidal rule sorted by FPR ascending
    sorted_pts = sorted(points, key=lambda p: (p.fpr, p.tpr_recall))
    auc = 0.0
    for i in range(1, len(sorted_pts)):
        dx = sorted_pts[i].fpr - sorted_pts[i - 1].fpr
        avg_y = 0.5 * (sorted_pts[i].tpr_recall + sorted_pts[i - 1].tpr_recall)
        auc += dx * avg_y

    # Select threshold meeting recall >= 0.90 AND fpr <= 0.05
    feasible = [
        p
        for p in points
        if p.tpr_recall >= TARGET_MIN_RECALL and p.fpr <= TARGET_MAX_FPR
    ]
    if feasible:
        # Pick feasible point with best Youden's J; break ties by centering between
        # max negative SNR and min passing positive SNR for maximum noise margin.
        best = max(feasible, key=lambda p: (p.youden_j, -p.fpr, p.tpr_recall))
        # Midpoint margin refinement if cleanly separated
        neg_below = [t.evm_snr for t in neg_trials if t.evm_snr < best.threshold]
        pos_above = [t.evm_snr for t in pos_trials if t.evm_snr >= best.threshold]
        if neg_below and pos_above and max(neg_below) < min(pos_above):
            calibrated_thr = round(0.5 * (max(neg_below) + min(pos_above)), 3)
        else:
            calibrated_thr = round(best.threshold, 3)

        summary = ROCSummary(
            total_trials=len(trials),
            positives=n_pos,
            negatives=n_neg,
            auc=round(auc, 4),
            meets_target_criteria=True,
            target_min_recall=TARGET_MIN_RECALL,
            target_max_fpr=TARGET_MAX_FPR,
            calibrated_snr_threshold=calibrated_thr,
            operating_recall=best.tpr_recall,
            operating_fpr=best.fpr,
            source_mode="measured",
            note="Threshold satisfies >=90% recall and <=5% FPR on the evaluated trial set.",
        )
    else:
        summary = ROCSummary(
            total_trials=len(trials),
            positives=n_pos,
            negatives=n_neg,
            auc=round(auc, 4),
            meets_target_criteria=False,
            target_min_recall=TARGET_MIN_RECALL,
            target_max_fpr=TARGET_MAX_FPR,
            calibrated_snr_threshold=None,
            operating_recall=None,
            operating_fpr=None,
            source_mode="measured",
            note="NO threshold satisfied >=90% recall AND <=5% FPR; inspect optical lighting/mount stability.",
        )

    return points, summary


def _synthesize_trial_trace(
    condition: str, lighting: str, duration_s: float, fps: float, seed: int
) -> List[float]:
    """Generate a realistic synthetic 20 s luminance trace per kill-test condition."""
    rng = random.Random(seed)
    n = int(round(duration_s * fps))
    # Spatially averaged Level-3 seat ROI (~3,000 pixels) read/shot noise;
    # night-IR NoIR grayscale carries higher sensor read noise than day RGB.
    noise_base = 0.48 if lighting == "day" else 0.62

    if condition == "empty_chair":
        return generate_synthetic_breathing_trace(
            duration_s=duration_s,
            fps=fps,
            breath_hz=0.30,
            signal_amp=0.0,
            noise_std=noise_base,
            drift_amp=2.0,
            mains_amp=0.4,
            seed=seed,
        )

    if condition == "backpack_on_chair":
        return generate_synthetic_breathing_trace(
            duration_s=duration_s,
            fps=fps,
            breath_hz=0.30,
            signal_amp=0.0,
            noise_std=noise_base * 1.1,
            drift_amp=2.5,
            mains_amp=0.6,
            seed=seed,
        )

    if condition == "door_slam_wind_perturbation":
        # Broadband transient impulse (door slam at t=4s, wind gust at t=12s) — non-periodic!
        base = generate_synthetic_breathing_trace(
            duration_s=duration_s,
            fps=fps,
            breath_hz=0.30,
            signal_amp=0.0,
            noise_std=noise_base * 1.3,
            drift_amp=3.5,
            mains_amp=1.5,
            seed=seed,
        )
        for i in range(n):
            t = i / fps
            if 3.8 <= t <= 4.3:
                base[i] += 18.0 * math.exp(-((t - 4.0) / 0.12) ** 2)
            if 11.5 <= t <= 13.5:
                base[i] += 2.2 * math.sin(2.0 * math.pi * 2.4 * t)
        return base

    if condition == "uncovered_stationary_adult":
        breath_hz = rng.uniform(0.24, 0.34)  # 14.4 - 20.4 BPM
        return generate_synthetic_breathing_trace(
            duration_s=duration_s,
            fps=fps,
            breath_hz=breath_hz,
            signal_amp=rng.uniform(0.55, 0.75),
            noise_std=noise_base,
            drift_amp=3.0,
            mains_amp=0.6,
            seed=seed,
        )

    if condition == "adult_under_thick_blanket":
        breath_hz = rng.uniform(0.23, 0.32)
        return generate_synthetic_breathing_trace(
            duration_s=duration_s,
            fps=fps,
            breath_hz=breath_hz,
            signal_amp=rng.uniform(0.32, 0.45),
            noise_std=noise_base,
            drift_amp=3.2,
            mains_amp=0.7,
            seed=seed,
        )

    if condition == "shallow_child_under_blanket":
        breath_hz = rng.uniform(0.38, 0.55)  # 22.8 - 33.0 BPM (faster, shallower)
        return generate_synthetic_breathing_trace(
            duration_s=duration_s,
            fps=fps,
            breath_hz=breath_hz,
            signal_amp=rng.uniform(0.26, 0.36),
            noise_std=noise_base,
            drift_amp=2.8,
            mains_amp=0.7,
            seed=seed,
        )

    raise ValueError(f"Unknown kill-test condition: {condition}")


def run_simulated_kill_test(
    output_dir: Path, seed_offset: int = 1000
) -> Tuple[List[TrialResult], List[ROCPoint], ROCSummary]:
    """Execute the full 24-trial protocol in offline simulation mode using real EVM + radar engines."""
    output_dir.mkdir(parents=True, exist_ok=True)
    evm_cfg = EVMConfig()
    radar = LD2410RadarDriver(simulate=True)
    radar.open_for_parked_scan()

    # Calibrate radar empty-cabin baseline from 30 simulated empty frames
    empty_frames = [radar.read_frame(simulated_occupied=False) for _ in range(30)]
    radar.calibrate_empty_cabin([f for f in empty_frames if f is not None])

    schedule = build_24_trial_schedule()
    raw_trials: List[TrialResult] = []

    for row in schedule:
        tid = int(row["trial_id"])
        cond = str(row["condition"])
        rep = int(row["repeat_idx"])
        lighting = str(row["lighting"])
        expected_occ = bool(row["expected_occupied"])

        trace = _synthesize_trial_trace(
            condition=cond,
            lighting=lighting,
            duration_s=evm_cfg.window_seconds,
            fps=evm_cfg.fps,
            seed=seed_offset + tid * 17,
        )
        evm_res = analyze_respiratory_trace(trace, seat_id="KillTest_Seat", config=evm_cfg)

        r_reading = radar.read_frame(simulated_occupied=expected_occ, simulated_gate=2)
        assert r_reading is not None
        r_eval = radar.evaluate_stationary_presence(r_reading)

        raw_trials.append(
            TrialResult(
                trial_id=tid,
                condition=cond,
                repeat_idx=rep,
                lighting=lighting,
                expected_occupied=expected_occ,
                evm_snr=evm_res.snr,
                evm_bpm=evm_res.bpm,
                peak_freq_hz=evm_res.peak_freq_hz,
                radar_stationary_energy=r_eval.max_stationary_energy,
                radar_excess_energy=r_eval.max_excess_energy,
                verdict="PENDING_CALIBRATION",
            )
        )

    radar.close_and_depower()

    roc_points, summary = compute_roc_curve(raw_trials)
    summary.source_mode = "simulation"
    summary.note = (
        "SIMULATION ONLY — verifies pipeline & ROC math. Re-run on real Raspberry Pi 5 + "
        "IMX219 NoIR + car before deploying threshold to config/calibration.json."
    )

    # Stamp per-trial verdict using the ROC-derived threshold
    thr = summary.calibrated_snr_threshold
    for tr in raw_trials:
        if thr is None:
            tr.verdict = "UNCALIBRATED"
        else:
            pred = tr.evm_snr >= thr
            if pred and tr.expected_occupied:
                tr.verdict = "TP"
            elif (not pred) and (not tr.expected_occupied):
                tr.verdict = "TN"
            elif pred and (not tr.expected_occupied):
                tr.verdict = "FP"
            else:
                tr.verdict = "FN"

    _write_kill_test_artifacts(output_dir, raw_trials, roc_points, summary)
    return raw_trials, roc_points, summary


def compare_6s_vs_20s_windows(
    trace_20s: Sequence[float],
    fps: float = 30.0,
    seat_id: str = "Offline_Video_ROI",
) -> Dict[str, object]:
    """Compare 6 s vs 20 s EVM window performance on the same luminance trace.

    Demonstrates why the locked Master Plan mandates a 20 s acquisition window
    (0.05 Hz frequency resolution = 3 BPM bins) rather than 6 s (0.167 Hz = 10 BPM bins).
    """
    cfg_20 = EVMConfig(fps=fps, window_seconds=20.0)
    cfg_6 = EVMConfig(fps=fps, window_seconds=6.0)

    n_20 = min(len(trace_20s), int(round(20.0 * fps)))
    n_6 = min(len(trace_20s), int(round(6.0 * fps)))

    res_20 = analyze_respiratory_trace(trace_20s[:n_20], seat_id=seat_id, config=cfg_20)

    # Evaluate three non-overlapping 6 s sub-windows across the 20 s recording
    sub_6_results = []
    for idx, start_s in enumerate((0.0, 7.0, 14.0)):
        s0 = int(round(start_s * fps))
        s1 = s0 + n_6
        if s1 <= len(trace_20s):
            r6 = analyze_respiratory_trace(
                trace_20s[s0:s1], seat_id=f"{seat_id}_6s_{idx+1}", config=cfg_6
            )
            sub_6_results.append(
                {
                    "sub_window": f"{start_s:.0f}-{start_s + 6.0:.0f}s",
                    "peak_freq_hz": r6.peak_freq_hz,
                    "bpm": r6.bpm,
                    "snr": r6.snr,
                }
            )

    mean_6s_snr = (
        round(sum(r["snr"] for r in sub_6_results) / len(sub_6_results), 3)
        if sub_6_results
        else 0.0
    )
    bpm_spread_6s = (
        round(
            max(r["bpm"] for r in sub_6_results) - min(r["bpm"] for r in sub_6_results),
            2,
        )
        if len(sub_6_results) >= 2
        else 0.0
    )

    return {
        "fps": fps,
        "window_6s": {
            "duration_s": 6.0,
            "freq_resolution_hz": round(1.0 / 6.0, 4),
            "bpm_resolution": round(60.0 / 6.0, 2),
            "mean_snr": mean_6s_snr,
            "bpm_spread_across_subwindows": bpm_spread_6s,
            "sub_windows": sub_6_results,
        },
        "window_20s": {
            "duration_s": round(n_20 / fps, 2),
            "freq_resolution_hz": round(fps / max(1, n_20), 4),
            "bpm_resolution": round(60.0 * fps / max(1, n_20), 2),
            "peak_freq_hz": res_20.peak_freq_hz,
            "bpm": res_20.bpm,
            "snr": res_20.snr,
        },
    }


def analyze_offline_video_file(video_path: Path) -> Dict[str, object]:
    """Run the EVM pipeline on a recorded phone video file with 6 s vs 20 s comparison."""
    if not HAS_CV2:
        raise RuntimeError(
            "OpenCV (cv2) is required to decode recorded video files. Install requirements.txt."
        )
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    max_frames = int(round(20.0 * fps))
    trace: List[float] = []

    while len(trace) < max_frames:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        w, h, flat = gaussian_pyramid_downsample_3(rgb)
        # Analyze central 50% chest ROI on Level-3 pyramid
        x0, x1 = w // 4, (3 * w) // 4
        y0, y1 = h // 4, (3 * h) // 4
        total = 0.0
        cnt = 0
        for yy in range(y0, y1):
            row_off = yy * w
            for xx in range(x0, x1):
                total += float(flat[row_off + xx])
                cnt += 1
        trace.append(total / max(1, cnt))

    cap.release()
    return compare_6s_vs_20s_windows(trace, fps=fps, seat_id=video_path.stem)


def _write_kill_test_artifacts(
    output_dir: Path,
    trials: Sequence[TrialResult],
    roc_points: Sequence[ROCPoint],
    summary: ROCSummary,
) -> None:
    trials_csv = output_dir / "kill_test_results.csv"
    with trials_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(trials[0]).keys()))
        writer.writeheader()
        for tr in trials:
            writer.writerow(asdict(tr))

    roc_csv = output_dir / "roc_curve.csv"
    with roc_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(roc_points[0]).keys()))
        writer.writeheader()
        for pt in roc_points:
            writer.writerow(asdict(pt))

    summary_json = output_dir / "roc_summary.json"
    summary_json.write_text(
        json.dumps(
            {
                "summary": asdict(summary),
                "roc_points": [asdict(p) for p in roc_points],
                "trials": [asdict(t) for t in trials],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def apply_threshold_to_calibration(
    calibration_path: Path, threshold: float, source_mode: str
) -> None:
    """Write a measured kill-test SNR threshold into config/calibration.json."""
    data = json.loads(calibration_path.read_text(encoding="utf-8"))
    data.setdefault("evm", {})["snr_threshold"] = round(float(threshold), 3)
    data["evm"]["snr_threshold_status"] = (
        "CALIBRATED_FROM_HARDWARE_KILL_TEST"
        if source_mode == "hardware"
        else "SIMULATION_ONLY_TODO_RUN_ON_REAL_PI"
    )
    calibration_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="ODC Phase 1 Week 1 Kill-Test Harness (24-trial protocol + ROC + offline video)"
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run the full 24-trial protocol in offline simulation mode (no Pi hardware needed)",
    )
    parser.add_argument(
        "--offline-video",
        type=Path,
        default=None,
        help="Run EVM analysis on a recorded phone video file with 6 s vs 20 s comparison",
    )
    parser.add_argument(
        "--offline-compare-sim",
        action="store_true",
        help="Run 6 s vs 20 s window comparison on a synthetic 0.30 Hz blanket-breathing trace",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/kill_test"),
        help="Directory for kill_test_results.csv, roc_curve.csv, and roc_summary.json",
    )
    parser.add_argument(
        "--write-calibration",
        action="store_true",
        help="Update config/calibration.json with the derived SNR threshold (use after real hardware runs)",
    )
    args = parser.parse_args()

    if args.offline_video is not None:
        comp = analyze_offline_video_file(args.offline_video)
        print(json.dumps(comp, indent=2))
        return 0

    if args.offline_compare_sim:
        trace = generate_synthetic_breathing_trace(
            duration_s=20.0, fps=30.0, breath_hz=0.30, signal_amp=0.34, noise_std=1.15, seed=77
        )
        comp = compare_6s_vs_20s_windows(trace, fps=30.0, seat_id="Synthetic_6s_vs_20s")
        print(json.dumps(comp, indent=2))
        return 0

    if args.simulate:
        trials, _pts, summary = run_simulated_kill_test(args.output_dir)
        print("=== ODC Phase 1 Week 1 Kill-Test Harness (Simulation Mode) ===")
        print(f"Trials completed      : {summary.total_trials} (12 positive / 12 negative, half day / half night-IR)")
        print(f"ROC AUC               : {summary.auc:.4f}")
        print(f"Meets >=90% / <=5% FP : {summary.meets_target_criteria}")
        print(f"Sim SNR threshold     : {summary.calibrated_snr_threshold} (Recall={summary.operating_recall}, FPR={summary.operating_fpr})")
        print(f"CSV & ROC artifacts   : {args.output_dir}/kill_test_results.csv, roc_curve.csv, roc_summary.json")
        if args.write_calibration and summary.calibrated_snr_threshold is not None:
            apply_threshold_to_calibration(
                Path("config/calibration.json"),
                summary.calibrated_snr_threshold,
                source_mode="simulation",
            )
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
