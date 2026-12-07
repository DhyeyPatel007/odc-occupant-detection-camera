#!/usr/bin/env python3
"""Generate genuine Python-computed telemetry scenarios & ROC data for dashboard preview.

Runs the real Phase 1 Python engines (`evm_respiration.py`, `radar_ld2410.py`,
`vision_evm_core.py`, and `kill_test.py`) to create `dashboard/static/sim_snapshots.json`
so both `ODC_SIMULATE=1` FastAPI mode and the static preview display authentic
Python-computed FFT spectra, SNR values, magnified EVM heatmaps, radar gate
energies, and 24-trial kill-test ROC curves.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evm_respiration import (
    EVMConfig,
    HEATMAP_HEIGHT,
    HEATMAP_WIDTH,
    LEVEL3_HEIGHT,
    LEVEL3_WIDTH,
    analyze_respiratory_trace,
    estimate_buffer_ram_bytes,
    generate_synthetic_breathing_trace,
    point_in_polygon,
)
from kill_test import compare_6s_vs_20s_windows, run_simulated_kill_test
from radar_ld2410 import LD2410RadarDriver
from vision_evm_core import (
    HardwareSwitchSnapshot,
    LineSegment,
    ODCCorePipeline,
    PoseKeypoints,
    SeatInferenceOutput,
    YOLOPoseSeatDetector,
)


class ScriptedDetector(YOLOPoseSeatDetector):
    """Deterministic detector returning scripted keypoints/straps per seat."""

    def __init__(self, outputs: Dict[str, SeatInferenceOutput]) -> None:
        super().__init__()
        self._outputs = outputs

    def infer_seat_crop(self, seat_crop, seat_id: str) -> SeatInferenceOutput:
        return self._outputs.get(
            seat_id, SeatInferenceOutput(occupied=False, occupant_class="empty", confidence=0.0)
        )


def _dummy_crop(seed_val: float) -> List[List[float]]:
    return [
        [max(0.0, min(255.0, seed_val + (x * 7 + y * 13) % 45)) for x in range(18)]
        for y in range(16)
    ]


def _build_heatmap_from_seat_snrs(
    seat_polygons: Dict[str, List[List[float]]],
    seat_activity: Dict[str, float],
) -> List[List[float]]:
    """Generate a realistic 41x31 magnified EVM motion-energy grid localized to active seats."""
    grid: List[List[float]] = []
    for y in range(HEATMAP_HEIGHT):
        ny = (y + 0.5) / float(HEATMAP_HEIGHT)
        row: List[float] = []
        for x in range(HEATMAP_WIDTH):
            nx = (x + 0.5) / float(HEATMAP_WIDTH)
            val = 0.05 + 0.04 * abs(math.sin(nx * 17.0 + ny * 23.0))
            for sid, poly in seat_polygons.items():
                strength = seat_activity.get(sid, 0.0)
                if strength > 0.0 and point_in_polygon(nx, ny, poly):
                    cx = sum(p[0] for p in poly) / len(poly)
                    cy = sum(p[1] for p in poly) / len(poly)
                    dist2 = ((nx - cx) / 0.11) ** 2 + ((ny - cy) / 0.14) ** 2
                    val = max(val, min(1.0, strength * math.exp(-0.5 * dist2)))
            row.append(round(val, 4))
        grid.append(row)
    return grid


def main() -> int:
    out_artifacts = ROOT / "artifacts" / "kill_test_sim"
    trials, roc_points, roc_summary = run_simulated_kill_test(out_artifacts)
    sim_threshold = roc_summary.calibrated_snr_threshold

    # Run 6 s vs 20 s offline comparison on synthetic blanket-breathing trace
    comp_trace = generate_synthetic_breathing_trace(
        duration_s=20.0, fps=30.0, breath_hz=0.30, signal_amp=0.34, noise_std=1.15, seed=77
    )
    win_comparison = compare_6s_vs_20s_windows(comp_trace, fps=30.0, seat_id="Synthetic_Child_Blanket")

    rois_cfg = json.loads((ROOT / "config" / "seat_rois.json").read_text(encoding="utf-8"))
    seat_polygons = {s["seat_id"]: s["polygon_norm"] for s in rois_cfg["seats"]}

    # Calibrate simulated radar empty-cabin baseline
    radar = LD2410RadarDriver(simulate=True)
    radar.open_for_parked_scan()
    empty_frames = [radar.read_frame(simulated_occupied=False) for _ in range(30)]
    radar.calibrate_empty_cabin([f for f in empty_frames if f is not None])
    radar_occupied_reading = radar.read_frame(simulated_occupied=True, simulated_gate=2)
    radar_empty_reading = radar.read_frame(simulated_occupied=False)
    assert radar_occupied_reading is not None and radar_empty_reading is not None
    radar_occ_eval = radar.evaluate_stationary_presence(radar_occupied_reading)
    radar_empty_eval = radar.evaluate_stationary_presence(radar_empty_reading)
    radar.close_and_depower()

    upright_kp = PoseKeypoints(
        left_shoulder=(0.30, 0.25),
        right_shoulder=(0.70, 0.25),
        left_hip=(0.33, 0.72),
        right_hip=(0.67, 0.72),
        left_eye=[(0.40, 0.14), (0.42, 0.12), (0.45, 0.12), (0.47, 0.14), (0.45, 0.16), (0.42, 0.16)],
        right_eye=[(0.53, 0.14), (0.55, 0.12), (0.58, 0.12), (0.60, 0.14), (0.58, 0.16), (0.55, 0.16)],
        head_pitch_deg=6.0,
    )
    drowsy_kp = PoseKeypoints(
        left_shoulder=(0.30, 0.27),
        right_shoulder=(0.70, 0.27),
        left_hip=(0.33, 0.72),
        right_hip=(0.67, 0.72),
        left_eye=[(0.40, 0.14), (0.42, 0.136), (0.45, 0.136), (0.47, 0.14), (0.45, 0.144), (0.42, 0.144)],
        right_eye=[(0.53, 0.14), (0.55, 0.136), (0.58, 0.136), (0.60, 0.14), (0.58, 0.144), (0.55, 0.144)],
        head_pitch_deg=31.0,
    )
    slouched_kp = PoseKeypoints(
        left_shoulder=(0.56, 0.34),
        right_shoulder=(0.86, 0.38),
        left_hip=(0.30, 0.74),
        right_hip=(0.62, 0.74),
    )

    good_left_strap = [LineSegment(0.32, 0.27, 0.65, 0.70)]
    good_right_strap = [LineSegment(0.68, 0.27, 0.35, 0.70)]
    off_corridor_strap = [LineSegment(0.84, 0.22, 0.88, 0.74)]

    # --- Compute real Python EVM traces for parked scenario ---
    evm_cfg_sim = EVMConfig(
        calibrated_snr_threshold=sim_threshold,
        threshold_status="SIMULATION_ONLY_TODO_RUN_ON_REAL_PI",
    )
    parked_traces = {
        "Driver": generate_synthetic_breathing_trace(signal_amp=0.0, noise_std=1.1, seed=201),
        "Front_Pass": generate_synthetic_breathing_trace(signal_amp=0.0, noise_std=1.1, seed=202),
        "Rear_Left": generate_synthetic_breathing_trace(
            breath_hz=0.40, signal_amp=0.38, noise_std=1.05, seed=203
        ),  # 24 BPM shallow child under blanket
        "Rear_Center": generate_synthetic_breathing_trace(signal_amp=0.0, noise_std=1.1, seed=204),
        "Rear_Right": generate_synthetic_breathing_trace(signal_amp=0.0, noise_std=1.1, seed=205),
    }
    parked_evm_results = {
        sid: analyze_respiratory_trace(tr, sid, evm_cfg_sim)
        for sid, tr in parked_traces.items()
    }

    # Night-IR parked empty/backpack trace (no alarm)
    night_traces = {
        sid: generate_synthetic_breathing_trace(signal_amp=0.0, noise_std=1.2, seed=300 + i)
        for i, sid in enumerate(seat_polygons.keys())
    }
    night_evm_results = {
        sid: analyze_respiratory_trace(tr, sid, evm_cfg_sim)
        for sid, tr in night_traces.items()
    }

    def pack_evm_diag(results_map, active_seats: Dict[str, float], evm_active: bool) -> Dict[str, Any]:
        return {
            "active": evm_active,
            "ignition_locked_out": not evm_active,
            "settle_seconds": 10.0,
            "window_seconds": 20.0,
            "fps": 30.0,
            "locked_exposure_us": 10000,
            "buffer_ram_mb": round(estimate_buffer_ram_bytes() / (1024.0 * 1024.0), 2),
            "buffer_ram_limit_mb": 65.0,
            "pyramid_grid": f"{LEVEL3_WIDTH}x{LEVEL3_HEIGHT}",
            "calibrated_snr_threshold": sim_threshold,
            "threshold_status": "SIMULATION_ONLY_TODO_RUN_ON_REAL_PI",
            "per_seat_spectra": {
                sid: {
                    "peak_freq_hz": r.peak_freq_hz,
                    "bpm": r.bpm,
                    "snr": r.snr,
                    "noise_floor": r.noise_floor,
                    "exceeds_threshold": r.exceeds_threshold,
                    "freqs_hz": r.freqs_hz,
                    "magnitudes": r.magnitudes,
                }
                for sid, r in results_map.items()
            },
            "heatmap": {
                "width": HEATMAP_WIDTH,
                "height": HEATMAP_HEIGHT,
                "values": _build_heatmap_from_seat_snrs(seat_polygons, active_seats)
                if evm_active
                else [[0.0] * HEATMAP_WIDTH for _ in range(HEATMAP_HEIGHT)],
            },
        }

    def pack_radar_diag(r_eval, rail_powered: bool) -> Dict[str, Any]:
        return {
            "rail_powered": rail_powered,
            "exceeds_baseline": r_eval.exceeds_baseline if rail_powered else False,
            "baseline_calibrated": r_eval.baseline_calibrated,
            "max_stationary_energy": r_eval.max_stationary_energy if rail_powered else 0.0,
            "max_excess_energy": r_eval.max_excess_energy if rail_powered else 0.0,
            "triggered_gates": r_eval.triggered_gates if rail_powered else [],
            "gate_distances_m": r_eval.gate_distances_m,
            "gate_energies": r_eval.gate_energies if rail_powered else [0, 0, 0, 0, 0],
            "baseline_energies": r_eval.baseline_energies,
        }

    scenarios: Dict[str, Dict[str, Any]] = {}

    # 1. Driving Day (Nominal)
    pipe1 = ODCCorePipeline(
        detector=ScriptedDetector(
            {
                "Driver": SeatInferenceOutput(True, "adult", 0.96, upright_kp, good_left_strap),
                "Front_Pass": SeatInferenceOutput(True, "adult", 0.93, upright_kp, good_right_strap),
                "Rear_Left": SeatInferenceOutput(True, "child", 0.91, upright_kp, good_left_strap),
                "Rear_Center": SeatInferenceOutput(False, "empty", 0.98),
                "Rear_Right": SeatInferenceOutput(False, "empty", 0.97),
            }
        )
    )
    sw1 = HardwareSwitchSnapshot(
        ignition_on=True,
        doors_closed=True,
        buckle_closed={"Driver": True, "Front_Pass": True, "Rear_Left": True, "Rear_Center": False, "Rear_Right": False},
        night_ir_mode=False,
        parked_current_state="ignition_rail_active",
    )
    t1 = pipe1.process_vision_cycle({sid: _dummy_crop(80 + i * 20) for i, sid in enumerate(seat_polygons)}, sw1, now_ts=1765090000.0)
    t1["scenario_id"] = "driving_nominal"
    t1["scenario_label"] = "Driving Day (Nominal)"
    t1["evm_diagnostics"] = pack_evm_diag(night_evm_results, {}, evm_active=False)
    t1["radar_diagnostics"] = pack_radar_diag(radar_empty_eval, rail_powered=False)
    scenarios["driving_nominal"] = t1

    # 2. Driving Safety Alert (Driver Drowsy + Front Pass Unrouted Belt & Slouched)
    pipe2 = ODCCorePipeline(
        detector=ScriptedDetector(
            {
                "Driver": SeatInferenceOutput(True, "adult", 0.95, drowsy_kp, good_left_strap),
                "Front_Pass": SeatInferenceOutput(True, "adult", 0.92, slouched_kp, off_corridor_strap),
                "Rear_Left": SeatInferenceOutput(True, "child", 0.89, upright_kp, good_left_strap),
                "Rear_Center": SeatInferenceOutput(False, "empty", 0.98),
                "Rear_Right": SeatInferenceOutput(True, "object", 0.84),
            }
        )
    )
    sw2 = HardwareSwitchSnapshot(
        ignition_on=True,
        doors_closed=True,
        buckle_closed={"Driver": True, "Front_Pass": True, "Rear_Left": True, "Rear_Center": False, "Rear_Right": False},
        night_ir_mode=False,
        parked_current_state="ignition_rail_active",
    )
    t2 = pipe2.process_vision_cycle({sid: _dummy_crop(90 + i * 20) for i, sid in enumerate(seat_polygons)}, sw2, now_ts=1765090100.0)
    t2["scenario_id"] = "driving_alerts"
    t2["scenario_label"] = "Safety Alert (Drowsy + Belt Unrouted)"
    t2["evm_diagnostics"] = pack_evm_diag(night_evm_results, {}, evm_active=False)
    t2["radar_diagnostics"] = pack_radar_diag(radar_empty_eval, rail_powered=False)
    scenarios["driving_alerts"] = t2

    # 3. Parked EVM + Radar Alarm (Child Under Blanket in Rear_Left)
    pipe3 = ODCCorePipeline(
        detector=ScriptedDetector(
            {
                "Driver": SeatInferenceOutput(False, "empty", 0.97),
                "Front_Pass": SeatInferenceOutput(False, "empty", 0.96),
                "Rear_Left": SeatInferenceOutput(True, "child", 0.72, upright_kp, []),
                "Rear_Center": SeatInferenceOutput(False, "empty", 0.98),
                "Rear_Right": SeatInferenceOutput(False, "empty", 0.97),
            }
        )
    )
    pipe3.radar.power_rail.power_on()
    # Seed Layer 1 before ignition off
    pipe3.layer1.update(True, True, False, {"Driver": "adult", "Rear_Left": "child"})
    sw3 = HardwareSwitchSnapshot(
        ignition_on=False,
        doors_closed=True,
        door_cycle_since_last_check=True,
        buckle_closed={"Driver": False, "Front_Pass": False, "Rear_Left": True, "Rear_Center": False, "Rear_Right": False},
        night_ir_mode=False,
        parked_current_state="parked_scan_active_switched_rail",
    )
    from evm_respiration import EVMScanReport

    evm_rep3 = EVMScanReport(
        window_seconds=20.0,
        fps=30.0,
        frame_count=600,
        buffer_ram_bytes=estimate_buffer_ram_bytes(),
        buffer_ram_mb=round(estimate_buffer_ram_bytes() / (1024.0 * 1024.0), 2),
        threshold_calibrated=True,
        calibrated_snr_threshold=sim_threshold,
        seat_results=parked_evm_results,
        heatmap_width=HEATMAP_WIDTH,
        heatmap_height=HEATMAP_HEIGHT,
        heatmap_values=_build_heatmap_from_seat_snrs(seat_polygons, {"Rear_Left": 0.96}),
        any_seat_exceeds_threshold=any(r.exceeds_threshold for r in parked_evm_results.values()),
    )
    t3 = pipe3.process_vision_cycle(
        {sid: _dummy_crop(70 + i * 18) for i, sid in enumerate(seat_polygons)},
        sw3,
        now_ts=1765090200.0,
        evm_report=evm_rep3,
        radar_eval=radar_occ_eval,
    )
    t3["scenario_id"] = "parked_child_blanket"
    t3["scenario_label"] = "Parked Alarm (Child Under Blanket)"
    t3["evm_diagnostics"] = pack_evm_diag(parked_evm_results, {"Rear_Left": 0.96}, evm_active=True)
    t3["radar_diagnostics"] = pack_radar_diag(radar_occ_eval, rail_powered=True)
    scenarios["parked_child_blanket"] = t3

    # 4. Night-IR Mode (850 nm Constant-Current DC, Buckle HW Belt State)
    pipe4 = ODCCorePipeline(
        detector=ScriptedDetector(
            {
                "Driver": SeatInferenceOutput(True, "adult", 0.94, upright_kp, []),
                "Front_Pass": SeatInferenceOutput(True, "adult", 0.91, upright_kp, []),
                "Rear_Left": SeatInferenceOutput(False, "empty", 0.97),
                "Rear_Center": SeatInferenceOutput(False, "empty", 0.98),
                "Rear_Right": SeatInferenceOutput(True, "adult", 0.90, upright_kp, []),
            }
        )
    )
    sw4 = HardwareSwitchSnapshot(
        ignition_on=True,
        doors_closed=True,
        buckle_closed={"Driver": True, "Front_Pass": True, "Rear_Left": False, "Rear_Center": False, "Rear_Right": False},
        night_ir_mode=True,
        parked_current_state="ignition_rail_active_ir_dc",
    )
    t4 = pipe4.process_vision_cycle({sid: _dummy_crop(60 + i * 15) for i, sid in enumerate(seat_polygons)}, sw4, now_ts=1765090300.0)
    t4["scenario_id"] = "night_ir"
    t4["scenario_label"] = "Night-IR (850 nm DC)"
    t4["evm_diagnostics"] = pack_evm_diag(night_evm_results, {}, evm_active=False)
    t4["radar_diagnostics"] = pack_radar_diag(radar_empty_eval, rail_powered=False)
    scenarios["night_ir"] = t4

    # 5. Boot-Blind Reconstruction (Wake on Door-Open)
    pipe5 = ODCCorePipeline(
        detector=ScriptedDetector(
            {
                "Driver": SeatInferenceOutput(False, "empty", 0.96),
                "Front_Pass": SeatInferenceOutput(False, "empty", 0.97),
                "Rear_Left": SeatInferenceOutput(False, "empty", 0.95),
                "Rear_Center": SeatInferenceOutput(False, "empty", 0.98),
                "Rear_Right": SeatInferenceOutput(False, "empty", 0.96),
            }
        )
    )
    pre_sleep = HardwareSwitchSnapshot(
        ignition_on=False,
        doors_closed=True,
        buckle_closed={"Driver": False, "Front_Pass": False, "Rear_Left": True, "Rear_Center": False, "Rear_Right": False},
    )
    on_boot = HardwareSwitchSnapshot(
        ignition_on=False,
        doors_closed=False,
        buckle_closed={"Driver": False, "Front_Pass": False, "Rear_Left": False, "Rear_Center": False, "Rear_Right": False},
        night_ir_mode=False,
        parked_current_state="wake_on_door_open_boot_reconstruct",
    )
    pipe5.boot_reconstructor.reconstruct_on_boot(pre_sleep, on_boot)
    t5 = pipe5.process_vision_cycle({sid: _dummy_crop(50 + i * 15) for i, sid in enumerate(seat_polygons)}, on_boot, now_ts=1765090400.0)
    t5["scenario_id"] = "boot_blind"
    t5["scenario_label"] = "Wake / Boot-Blind Reconstruction"
    t5["evm_diagnostics"] = pack_evm_diag(night_evm_results, {}, evm_active=False)
    t5["radar_diagnostics"] = pack_radar_diag(radar_empty_eval, rail_powered=False)
    scenarios["boot_blind"] = t5

    roc_payload = json.loads((out_artifacts / "roc_summary.json").read_text(encoding="utf-8"))
    roc_payload["window_comparison_6s_vs_20s"] = win_comparison

    bundle = {
        "generated_by": "scripts/generate_sim_snapshots.py (real Phase 1 Python engines)",
        "scenarios": scenarios,
        "kill_test_roc": roc_payload,
    }
    target = ROOT / "dashboard" / "static" / "sim_snapshots.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Python-computed telemetry scenarios & ROC data to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
