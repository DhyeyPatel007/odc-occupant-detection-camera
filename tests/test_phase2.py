#!/usr/bin/env python3
"""Unit tests for ODC Phase 2 modules (EVM 3-repo refinement, vidmag cross-check,
mount A/B with EVM SNR, labelled-frame collection, YOLO INT8 pipeline,
alarm escalation, Pi power-latch boot manager, and validation matrix).
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from alarm_escalation import AlarmEscalationController, AlarmStage, EscalationTimingConfig
from evm_respiration import (
    EVMConfig,
    MAX_BUFFER_RAM_BYTES,
    analyze_respiratory_trace,
    build_gaussian_pyramid,
    build_laplacian_pyramid,
    estimate_buffer_ram_bytes,
    extract_respiratory_rate_from_fft,
    generate_synthetic_breathing_trace,
    ideal_fft_bandpass_1d,
    iir_first_order_bandpass_1d,
)
from power_boot_manager import PowerBootManager, PowerState
from tools.collect_labelled_frames import (
    Phase2FrameCollectorHook,
    PrivacyConsentError,
    format_yolo_det_line,
    format_yolo_pose_line,
)
from tools.finetune_yolo import FineTuneConfig, build_training_and_export_plan, validate_yolo_dataset
from tools.mount_ab_test import SeatMountMetrics, compare_mounts, run_simulated_mount_ab
from tools.validation_matrix import run_validation_matrix
from tools.vidmag_crosscheck import run_vidmag_crosscheck
from vision_evm_core import (
    HardwareSwitchSnapshot,
    ODCCorePipeline,
    SeatInferenceOutput,
    YOLOPoseSeatDetector,
    evaluate_fusion_alarm,
)


class TestPhase2EVMThreeRepoRefinement(unittest.TestCase):
    """Verify PyEVM pyramids/filters, AlgorithmicPlanet FFT->BPM, and vidmag cross-check."""

    def test_pyevm_gaussian_and_laplacian_pyramid_shapes(self):
        frame = [[float((x + y) % 255) for x in range(64)] for y in range(48)]
        g_pyr = build_gaussian_pyramid(frame, levels=3)
        self.assertEqual(len(g_pyr), 4)
        self.assertEqual((len(g_pyr[0]), len(g_pyr[0][0])), (48, 64))
        self.assertEqual((len(g_pyr[3]), len(g_pyr[3][0])), (6, 8))

        l_pyr = build_laplacian_pyramid(frame, levels=3)
        self.assertEqual(len(l_pyr), 4)
        self.assertEqual((len(l_pyr[0]), len(l_pyr[0][0])), (48, 64))
        self.assertEqual((len(l_pyr[3]), len(l_pyr[3][0])), (6, 8))

    def test_pyevm_temporal_filter_modes_and_algorithmic_planet_bpm_extraction(self):
        trace = generate_synthetic_breathing_trace(
            duration_s=20.0, fps=30.0, breath_hz=0.35, signal_amp=0.50, noise_std=0.8, seed=11
        )
        for mode in ("butterworth_sos", "ideal_fft", "iir_first_order"):
            cfg = EVMConfig(temporal_filter=mode)
            self.assertIsNone(cfg.calibrated_snr_threshold)  # Never hardcode 4.5
            res = analyze_respiratory_trace(trace, seat_id="Rear_Left", config=cfg)
            self.assertEqual(res.temporal_filter_used, mode)
            self.assertAlmostEqual(res.peak_freq_hz, 0.35, delta=0.055)
            self.assertAlmostEqual(res.bpm, 21.0, delta=3.3)
            self.assertGreater(res.snr, 2.5)

        # Verify ideal_fft suppresses out-of-band DC & 2.0 Hz components
        n = 600
        fs = 30.0
        sig = [
            50.0 + math.sin(2.0 * math.pi * 0.40 * i / fs) + 3.0 * math.sin(2.0 * math.pi * 2.5 * i / fs)
            for i in range(n)
        ]
        bp = ideal_fft_bandpass_1d(sig, 0.2, 1.0, fs)
        rms_bp = math.sqrt(sum(v * v for v in bp) / n)
        # Pure unit-amplitude 0.40 Hz sine has RMS = 1/sqrt(2) ~= 0.7071
        self.assertAlmostEqual(rms_bp, 1.0 / math.sqrt(2.0), delta=0.05)

        # Verify iir_first_order length matches input
        self.assertEqual(len(iir_first_order_bandpass_1d(sig, 0.2, 1.0, fs)), n)

        # Direct AlgorithmicPlanet-style FFT-peak extraction check on 0.2-1.0 Hz band
        freqs = [k * 0.05 for k in range(41)]
        mags = [0.05 for _ in freqs]
        mags[8] = 0.90  # 0.40 Hz = 24.0 BPM
        pf, bpm, snr, _, _ = extract_respiratory_rate_from_fft(freqs, mags, 0.2, 1.0, 30.0, 600)
        self.assertAlmostEqual(pf, 0.40, places=3)
        self.assertAlmostEqual(bpm, 24.0, places=1)
        self.assertGreater(snr, 10.0)

    def test_vidmag_numpy_baseline_crosscheck_agrees_with_odc_evm(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "crosscheck.json"
            report = run_vidmag_crosscheck(output_path=out_path)
            self.assertTrue(out_path.exists())
            self.assertTrue(report["crosscheck_passed"])
            self.assertTrue(report["spatial_separation_ok"])
            self.assertLess(
                estimate_buffer_ram_bytes(), MAX_BUFFER_RAM_BYTES
            )
            self.assertIsNone(report["calibrated_snr_threshold"])

            rl = report["per_seat_comparison"]["Rear_Left"]  # type: ignore
            fp = report["per_seat_comparison"]["Front_Pass"]  # type: ignore
            self.assertTrue(rl["agrees_with_vidmag"])
            self.assertTrue(fp["agrees_with_vidmag"])
            self.assertGreaterEqual(rl["ideal_fft_pearson_r"], 0.999)
            self.assertGreaterEqual(fp["ideal_fft_pearson_r"], 0.999)
            self.assertGreaterEqual(rl["butterworth_gt_recovery_r"], 0.95)
            self.assertGreaterEqual(fp["butterworth_gt_recovery_r"], 0.95)
            self.assertGreaterEqual(rl["waveform_pearson_r"], 0.80)
            self.assertGreaterEqual(fp["waveform_pearson_r"], 0.80)
            self.assertLessEqual(rl["bpm_diff"], 1.2)
            self.assertLessEqual(fp["bpm_diff"], 1.2)


class TestPhase2MountABAndDatasetPipeline(unittest.TestCase):
    """Verify Mount A/B with EVM SNR, privacy-strict frame collector, and YOLO INT8 pipeline."""

    def test_mount_ab_includes_all_five_metrics_including_evm_snr(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows, summary = run_simulated_mount_ab(Path(tmp))
            self.assertEqual(len(rows), 5)
            self.assertTrue(summary["evm_included"])
            self.assertIn("evm_snr", summary["metrics_evaluated"])  # type: ignore
            self.assertTrue((Path(tmp) / "mount_ab_comparison.csv").exists())
            self.assertTrue((Path(tmp) / "mount_ab_summary.json").exists())
            for r in rows:
                self.assertGreater(r.evm_snr_a, 0.0)
                self.assertGreater(r.evm_snr_b, 0.0)

        # Deterministic synthetic comparison where Mount A dominates EVM SNR & coverage
        ma = {"Rear_Left": SeatMountMetrics("mount_a", "Rear_Left", 0.92, 15.0, 95.0, 88.0, 6.2, 18.0, 600)}
        mb = {"Rear_Left": SeatMountMetrics("mount_b", "Rear_Left", 0.80, 11.0, 72.0, 64.0, 2.1, 18.0, 600)}
        c_rows, c_sum = compare_mounts(ma, mb, source_mode="hardware")
        self.assertEqual(c_rows[0].seat_winner, "mount_a")
        self.assertEqual(c_sum["recommended_mount"], "mount_a")

    def test_phase2_hook_labelled_frame_collector_and_yolo_validator(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Must block image writing without signed consent
            with self.assertRaises(PrivacyConsentError):
                Phase2FrameCollectorHook(Path(tmp) / "blocked", privacy_strict=False, consent_signed=False)

            class DummyDet(YOLOPoseSeatDetector):
                def infer_seat_crop(self, seat_crop, seat_id: str) -> SeatInferenceOutput:
                    if seat_id == "Driver":
                        return SeatInferenceOutput(True, "adult", 0.95)
                    return SeatInferenceOutput(False, "empty", 0.99)

            hook = Phase2FrameCollectorHook(Path(tmp) / "ds", mount_id="central_roof_dome", privacy_strict=True)
            pipe = ODCCorePipeline(detector=DummyDet(), phase2_hooks=[hook])
            crop = [[100.0] * 16 for _ in range(16)]
            sw = HardwareSwitchSnapshot(ignition_on=True, doors_closed=True, buckle_closed={"Driver": True})
            pipe.process_vision_cycle({"Driver": crop}, sw, now_ts=200.0)

            manifest = hook.export_dataset()
            self.assertEqual(manifest["total_samples"], 1)
            self.assertTrue(manifest["privacy_strict_no_photos"])

            val = validate_yolo_dataset(Path(str(manifest["dataset_yaml"])))
            self.assertTrue(val["valid"])

            plan = build_training_and_export_plan(
                FineTuneConfig(dataset_yaml=str(manifest["dataset_yaml"]), task="pose", base_weights="yolov8n-pose.pt")
            )
            cmds = [s["cmd"] for s in plan["steps"]]  # type: ignore
            self.assertTrue(any("format=onnx" in c and "int8=True" in c for c in cmds))
            self.assertTrue(any("format=ncnn" in c and "int8=True" in c for c in cmds))

        det_line = format_yolo_det_line("child", (0.5, 0.5, 0.6, 0.7))
        self.assertTrue(det_line.startswith("1 0.500000"))
        pose_line = format_yolo_pose_line("adult", (0.5, 0.5, 0.6, 0.7), [(0.3, 0.2, 2)])
        self.assertEqual(len(pose_line.split()), 5 + 17 * 3)


class TestPhase2AlarmEscalationPowerAndValidation(unittest.TestCase):
    """Verify alarm escalation stages, Pi power-latch lifecycle, and validation matrix."""

    def test_alarm_escalation_progression_and_disarms(self):
        ctrl = AlarmEscalationController(
            EscalationTimingConfig(verify_dwell_s=5.0, local_warn_dwell_s=10.0, horn_hazard_dwell_s=20.0)
        )
        fus = evaluate_fusion_alarm(False, True, True)

        s0 = ctrl.snapshot(100.0)
        self.assertEqual(s0.stage, AlarmStage.STAGE_0_IDLE)
        self.assertFalse(s0.outputs.cabin_buzzer_on)

        s1 = ctrl.update(fus, ignition_on=False, doors_closed=True, now_ts=100.0)
        self.assertEqual(s1.stage, AlarmStage.STAGE_1_VERIFY)
        self.assertTrue(s1.outputs.dashboard_critical)
        self.assertFalse(s1.outputs.cabin_buzzer_on)

        s2 = ctrl.update(fus, ignition_on=False, doors_closed=True, now_ts=105.5)
        self.assertEqual(s2.stage, AlarmStage.STAGE_2_LOCAL_WARN)
        self.assertTrue(s2.outputs.cabin_buzzer_on)
        self.assertFalse(s2.outputs.horn_relay_pulse)

        s3 = ctrl.update(fus, ignition_on=False, doors_closed=True, now_ts=116.0)
        self.assertEqual(s3.stage, AlarmStage.STAGE_3_HORN_HAZARD)
        self.assertTrue(s3.outputs.horn_relay_pulse)
        self.assertTrue(s3.outputs.hazard_relay_on)

        s4 = ctrl.update(fus, ignition_on=False, doors_closed=True, now_ts=137.0)
        self.assertEqual(s4.stage, AlarmStage.STAGE_4_EMERGENCY_PERSIST)

        # Manual acknowledge disarms to IDLE
        s_ack = ctrl.acknowledge(now_ts=140.0)
        self.assertEqual(s_ack.stage, AlarmStage.STAGE_0_IDLE)
        self.assertFalse(s_ack.outputs.horn_relay_pulse)

        # Re-trigger and verify ignition-ON auto-disarms
        ctrl.update(fus, ignition_on=False, doors_closed=True, now_ts=200.0)
        s_ig = ctrl.update(fus, ignition_on=True, doors_closed=True, now_ts=201.0)
        self.assertEqual(s_ig.stage, AlarmStage.STAGE_0_IDLE)

    def test_power_boot_manager_latch_switched_radar_and_no_pwm_ir(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "last_switches.json"
            pm = PowerBootManager(state_file=state_path, simulate=True)
            pm.save_switch_snapshot(
                HardwareSwitchSnapshot(False, True, buckle_closed={"Rear_Left": True}),
                now_ts=500.0,
            )
            bb, events = pm.on_boot(
                HardwareSwitchSnapshot(False, False, buckle_closed={"Rear_Left": False}),
                boot_ts=503.2,
            )
            self.assertTrue(bb)
            self.assertAlmostEqual(pm.boot_blind_duration_s or 0.0, 3.2, places=1)
            self.assertEqual(len(events), 2)

            # PWM dimming on 850 nm IR MUST raise ValueError
            with self.assertRaises(ValueError):
                pm.set_ir_illuminator(True, pwm_duty_cycle=0.6)

            # Radar rail OFF during settle, ON during parked scan, OFF on latch release
            sw_parked = HardwareSwitchSnapshot(False, True, night_ir_mode=True)
            self.assertEqual(
                pm.update_lifecycle(sw_parked, evm_settle_complete=False, parked_scan_complete=False, alarm_active=False),
                PowerState.PARKED_SETTLE_10S,
            )
            self.assertFalse(pm.radar_rail_powered)
            self.assertTrue(pm.ir_dc_enabled)

            self.assertEqual(
                pm.update_lifecycle(sw_parked, evm_settle_complete=True, parked_scan_complete=False, alarm_active=False),
                PowerState.PARKED_SCAN_ACTIVE_SWITCHED_RAIL,
            )
            self.assertTrue(pm.radar_rail_powered)
            self.assertTrue(pm.latch_held)

            self.assertEqual(
                pm.update_lifecycle(sw_parked, evm_settle_complete=True, parked_scan_complete=True, alarm_active=False, now_ts=535.0),
                PowerState.SHUTDOWN_LATCH_RELEASED,
            )
            self.assertFalse(pm.latch_held)
            self.assertFalse(pm.radar_rail_powered)
            self.assertFalse(pm.boot_blind)

    def test_validation_matrix_executes_all_software_cells_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_validation_matrix(Path(tmp))
            self.assertTrue(summary["all_software_passed"])
            self.assertEqual(summary["software_failed"], 0)
            self.assertGreaterEqual(summary["hardware_pending"], 5)
            self.assertTrue((Path(tmp) / "validation_matrix.csv").exists())
            self.assertTrue((Path(tmp) / "validation_matrix.json").exists())


if __name__ == "__main__":
    unittest.main()
