#!/usr/bin/env python3
"""Unit tests for ODC Phase 1 core modules.

Covers all required Phase 1 verification gates:
  1. dHash + frame-difference Gate 2 (identical vs changed ROI).
  2. Empty-template Gate 1 (empty seat vs occupied seat).
  3. EVM bandpass + Hann FFT on a synthetic 0.30 Hz (18 BPM) breathing signal
     buried in noise + drift + out-of-band vibration, plus < 65 MB RAM budget
     and Ignition-ON lockout.
  4. Fusion alarm truth table (all 8 combinations of Layer 1 / EVM / Radar).
  5. Belt-routing check on synthetic keypoints (valid strap, buckle open,
     off-corridor/behind-back strap, and night-IR buckle-only rule).
  6. Supporting safety & hardware contracts: 1640x1232 camera validation,
     1-second safety heartbeat never caching safety, posture classifier,
     driver drowsiness (EAR < 0.22 & pitch > 25 deg, Driver ROI only),
     LD2410C binary UART parser & baseline comparator, boot-blind switch
     reconstruction, and 24-trial kill-test ROC threshold calibration.
"""

from __future__ import annotations

import itertools
import tempfile
import unittest
from pathlib import Path

from evm_respiration import (
    EVMConfig,
    EVMFrameRingBuffer,
    EVMRespirationEngine,
    IgnitionActiveError,
    MAX_BUFFER_RAM_BYTES,
    MemoryBudgetExceededError,
    analyze_respiratory_trace,
    estimate_buffer_ram_bytes,
    generate_synthetic_breathing_trace,
)
from kill_test import (
    TrialResult,
    build_24_trial_schedule,
    compare_6s_vs_20s_windows,
    compute_roc_curve,
    run_simulated_kill_test,
)
from radar_ld2410 import (
    LD2410RadarDriver,
    build_sample_engineering_frame,
    parse_ld2410_frame,
)
from vision_evm_core import (
    BootStateReconstructor,
    HardwareSwitchSnapshot,
    Layer1OccupancyTracker,
    LineSegment,
    ODCCorePipeline,
    PoseKeypoints,
    SeatInferenceOutput,
    YOLOPoseSeatDetector,
    check_belt_routing,
    check_driver_drowsiness,
    classify_posture,
    compute_dhash64,
    extract_luma_vector,
    evaluate_fusion_alarm,
    gate1_matches_empty_template,
    gate2_roi_changed,
    hamming_distance64,
    validate_camera_mode,
)


def _make_pattern_roi(base: float = 80.0, slope_x: float = 2.0, slope_y: float = 1.5, block: bool = False):
    """Create a deterministic 32x32 grayscale ROI matrix."""
    roi = []
    for y in range(32):
        row = []
        for x in range(32):
            v = base + slope_x * x + slope_y * y
            if block and 8 <= x <= 24 and 6 <= y <= 26:
                v = 235.0 - 3.0 * abs(x - 16)
            row.append(max(0.0, min(255.0, v)))
        roi.append(row)
    return roi


class TestHashCascadeGates(unittest.TestCase):
    """Tests 1 & 2: Gate 1 empty-template match and Gate 2 64-bit dHash + diff."""

    def test_gate2_dhash_identical_vs_changed_roi(self):
        roi_a = _make_pattern_roi(base=70.0, slope_x=2.0, slope_y=1.0, block=False)
        h_a = compute_dhash64(roi_a)
        v_a = extract_luma_vector(roi_a)

        # Identical ROI -> must NOT trigger YOLO
        changed_same, h_same, _v_same, hd_same, fd_same = gate2_roi_changed(
            roi_a, prev_dhash=h_a, prev_luma_vec=v_a
        )
        self.assertFalse(changed_same)
        self.assertEqual(hd_same, 0)
        self.assertAlmostEqual(fd_same, 0.0, places=5)
        self.assertEqual(h_a, h_same)

        # Substantially changed ROI (occupant enters seat) -> MUST trigger YOLO
        roi_b = _make_pattern_roi(base=70.0, slope_x=-2.5, slope_y=1.0, block=True)
        changed_diff, h_diff, _v_diff, hd_diff, fd_diff = gate2_roi_changed(
            roi_b, prev_dhash=h_a, prev_luma_vec=v_a
        )
        self.assertTrue(changed_diff)
        self.assertGreater(hamming_distance64(h_a, h_diff), 6)
        self.assertGreater(fd_diff, 0.05)

    def test_gate1_empty_template_match_and_divergence(self):
        empty_roi = _make_pattern_roi(base=75.0, slope_x=1.8, slope_y=1.2, block=False)
        empty_vec = extract_luma_vector(empty_roi)

        # Slight lighting jitter on empty seat still matches Gate 1 empty template
        empty_jitter = _make_pattern_roi(base=78.0, slope_x=1.8, slope_y=1.2, block=False)
        is_empty, sim_empty = gate1_matches_empty_template(empty_jitter, empty_vec)
        self.assertTrue(is_empty)
        self.assertGreater(sim_empty, 0.92)

        # Occupant/object present diverges sharply from empty template
        occupied_roi = _make_pattern_roi(base=60.0, slope_x=-2.2, slope_y=1.0, block=True)
        is_empty_occ, sim_occ = gate1_matches_empty_template(occupied_roi, empty_vec)
        self.assertFalse(is_empty_occ)
        self.assertLess(sim_occ, 0.85)

    def test_safety_heartbeat_never_caches_safety_past_1s(self):
        """Identity may be cached when ROI is unchanged, but safety re-verifies every 1.0 s."""

        class CountingDetector(YOLOPoseSeatDetector):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def infer_seat_crop(self, seat_crop, seat_id: str) -> SeatInferenceOutput:
                self.calls += 1
                return SeatInferenceOutput(
                    occupied=(seat_id == "Driver"),
                    occupant_class="adult" if seat_id == "Driver" else "empty",
                    confidence=0.95 if seat_id == "Driver" else 0.99,
                    keypoints=PoseKeypoints(
                        left_shoulder=(0.3, 0.25),
                        right_shoulder=(0.7, 0.25),
                        left_hip=(0.33, 0.72),
                        right_hip=(0.67, 0.72),
                    ),
                    strap_segments=[LineSegment(0.32, 0.27, 0.65, 0.70)],
                )

        det = CountingDetector()
        pipe = ODCCorePipeline(detector=det)
        roi = _make_pattern_roi(block=True)
        sw = HardwareSwitchSnapshot(
            ignition_on=True, doors_closed=True, buckle_closed={"Driver": True}
        )

        # First cycle at t=100.0 -> cold cache, runs YOLO on Driver
        pipe.process_vision_cycle({"Driver": roi}, sw, now_ts=100.0)
        self.assertEqual(pipe.seat_states["Driver"].yolo_ran_count, 1)

        # Identical ROI at t=100.2 (0.2 s later) -> Gate 2 skips YOLO
        pipe.process_vision_cycle({"Driver": roi}, sw, now_ts=100.2)
        self.assertEqual(pipe.seat_states["Driver"].yolo_ran_count, 1)
        self.assertEqual(pipe.seat_states["Driver"].yolo_skipped_count, 1)

        # Identical ROI at t=101.05 (>= 1.0 s heartbeat) -> MUST re-verify safety!
        pipe.process_vision_cycle({"Driver": roi}, sw, now_ts=101.05)
        self.assertEqual(pipe.seat_states["Driver"].yolo_ran_count, 2)


class TestEVMRespirationEngine(unittest.TestCase):
    """Test 3: EVM bandpass + Hann FFT synthetic 0.30 Hz recovery, <65 MB RAM, Ignition-OFF lock."""

    def test_recover_synthetic_0p3hz_breathing_buried_in_noise(self):
        cfg = EVMConfig(fps=30.0, window_seconds=20.0)
        # Uncalibrated by default — must NOT hardcode 4.5!
        self.assertIsNone(cfg.calibrated_snr_threshold)

        trace = generate_synthetic_breathing_trace(
            duration_s=20.0,
            fps=30.0,
            breath_hz=0.30,  # 18.0 BPM
            signal_amp=0.45,
            noise_std=1.2,
            drift_amp=4.0,
            mains_amp=0.8,
            seed=42,
        )
        res = analyze_respiratory_trace(trace, seat_id="Rear_Left", config=cfg)

        # Must recover 0.30 Hz (18.0 BPM) within one FFT bin (0.05 Hz)
        self.assertAlmostEqual(res.peak_freq_hz, 0.30, delta=0.055)
        self.assertAlmostEqual(res.bpm, 18.0, delta=3.2)
        # Signal clearly rises above passband median noise floor
        self.assertGreater(res.snr, 3.0)
        self.assertFalse(res.threshold_calibrated)

        # Pure noise trace must yield much lower SNR than the 0.30 Hz breathing trace
        noise_only = generate_synthetic_breathing_trace(
            duration_s=20.0, fps=30.0, breath_hz=0.30, signal_amp=0.0, noise_std=1.2, seed=99
        )
        res_noise = analyze_respiratory_trace(noise_only, seat_id="Rear_Right", config=cfg)
        self.assertGreater(res.snr, res_noise.snr * 1.6)

    def test_evm_ram_budget_strictly_under_65mb(self):
        ram_bytes = estimate_buffer_ram_bytes(frame_count=600, level3_width=205, level3_height=154)
        self.assertLess(ram_bytes, MAX_BUFFER_RAM_BYTES)
        buf = EVMFrameRingBuffer(capacity=600, width=205, height=154)
        self.assertLess(buf.ram_bytes, MAX_BUFFER_RAM_BYTES)
        self.assertAlmostEqual(buf.ram_mb, 36.13, delta=0.1)

        # Oversized allocation must raise MemoryBudgetExceededError
        with self.assertRaises(MemoryBudgetExceededError):
            EVMFrameRingBuffer(capacity=1200, width=205, height=154)

    def test_evm_strictly_blocked_when_ignition_on_and_requires_10s_settle(self):
        polys = {"Rear_Left": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}
        engine = EVMRespirationEngine(polys, grid_width=20, grid_height=15)

        # Hard ignition-ON lockout
        with self.assertRaises(IgnitionActiveError):
            engine.ingest_level3_frame([100.0] * 300, ignition_on=True)
        with self.assertRaises(IgnitionActiveError):
            engine.analyze_buffer(ignition_on=True)

        # 10 s settle timer enforcement
        rem = engine.update_settle_timer(5.0, ignition_on=False, doors_closed=True)
        self.assertAlmostEqual(rem, 5.0)
        self.assertFalse(engine.can_run_evm(ignition_on=False, doors_closed=True))

        # Opening a door resets settle timer to 10 s
        rem_reset = engine.update_settle_timer(1.0, ignition_on=False, doors_closed=False)
        self.assertAlmostEqual(rem_reset, 10.0)

        # Full 10 s settle with doors closed enables EVM
        rem_done = engine.update_settle_timer(10.0, ignition_on=False, doors_closed=True)
        self.assertAlmostEqual(rem_done, 0.0)
        self.assertTrue(engine.can_run_evm(ignition_on=False, doors_closed=True))


class TestFusionAlarmTruthTable(unittest.TestCase):
    """Test 4: Exhaustive 8-row truth table for Layer 1 / EVM / Radar fusion alarm."""

    def test_all_eight_fusion_alarm_combinations(self):
        for layer1, evm, radar in itertools.product((False, True), repeat=3):
            expected_alarm = layer1 or evm or radar
            decision = evaluate_fusion_alarm(layer1, evm, radar)
            self.assertEqual(
                decision.alarm_active,
                expected_alarm,
                f"Failed for (layer1={layer1}, evm={evm}, radar={radar})",
            )
            self.assertEqual(decision.layer1_triggered, layer1)
            self.assertEqual(decision.evm_triggered, evm)
            self.assertEqual(decision.radar_triggered, radar)
            self.assertEqual(len(decision.sources), int(layer1) + int(evm) + int(radar))

    def test_layer1_tracker_persists_without_door_cycle(self):
        tracker = Layer1OccupancyTracker()
        # Driving with Driver + Rear_Left child
        self.assertFalse(tracker.update(True, True, False, {"Driver": "adult", "Rear_Left": "child"}))
        # Ignition turns OFF, no door opened yet -> still occupied (Layer 1 active)
        self.assertTrue(tracker.update(False, True, False, {}))
        # Driver opens door and exits, Rear_Left still present -> still occupied
        self.assertTrue(tracker.update(False, False, True, {"Rear_Left": "child"}))
        # Rear_Left exits after door cycle -> cabin clear
        self.assertFalse(tracker.update(False, True, False, {}))


class TestBeltRoutingPostureAndDrowsiness(unittest.TestCase):
    """Test 5: Synthetic keypoint belt routing, posture angle, and driver drowsiness."""

    def setUp(self):
        self.kp = PoseKeypoints(
            left_shoulder=(0.30, 0.25),
            right_shoulder=(0.70, 0.25),
            left_hip=(0.35, 0.75),
            right_hip=(0.65, 0.75),
        )

    def test_belt_routed_when_buckle_closed_and_strap_in_corridor(self):
        # Diagonal strap from left_shoulder (0.30, 0.25) to right_hip (0.65, 0.75)
        strap = [LineSegment(0.34, 0.31, 0.61, 0.69)]
        label, safe = check_belt_routing(
            buckle_closed=True, keypoints=self.kp, strap_segments=strap, belt_side="left"
        )
        self.assertEqual(label, "routed")
        self.assertTrue(safe)

    def test_belt_unrouted_when_buckle_open_even_with_strap(self):
        strap = [LineSegment(0.34, 0.31, 0.61, 0.69)]
        label, safe = check_belt_routing(
            buckle_closed=False, keypoints=self.kp, strap_segments=strap, belt_side="left"
        )
        self.assertEqual(label, "unrouted")
        self.assertFalse(safe)

    def test_belt_unrouted_when_strap_behind_back_or_wrong_angle(self):
        # Vertical edge far outside diagonal corridor
        off_strap = [LineSegment(0.85, 0.20, 0.85, 0.78)]
        label, safe = check_belt_routing(
            buckle_closed=True, keypoints=self.kp, strap_segments=off_strap, belt_side="left"
        )
        self.assertEqual(label, "unrouted")
        self.assertFalse(safe)

    def test_night_ir_mode_buckle_switch_carries_belt_state(self):
        # In night-IR mode, colour histogram is off and buckle switch carries belt state
        label_closed, safe_closed = check_belt_routing(
            buckle_closed=True, keypoints=self.kp, strap_segments=[], night_ir_mode=True
        )
        self.assertEqual(label_closed, "night_hw_only")
        self.assertTrue(safe_closed)

        label_open, safe_open = check_belt_routing(
            buckle_closed=False, keypoints=self.kp, strap_segments=[], night_ir_mode=True
        )
        self.assertEqual(label_open, "unrouted")
        self.assertFalse(safe_open)

    def test_posture_and_driver_drowsiness(self):
        posture_up, angle_up = classify_posture(self.kp)
        self.assertEqual(posture_up, "upright")
        self.assertLess(angle_up, 5.0)

        slouched = PoseKeypoints(
            left_shoulder=(0.56, 0.34),
            right_shoulder=(0.86, 0.36),
            left_hip=(0.30, 0.75),
            right_hip=(0.62, 0.75),
        )
        posture_sl, angle_sl = classify_posture(slouched)
        self.assertIn(posture_sl, ("slouched", "out_of_position"))
        self.assertGreater(angle_sl, 18.0)

        # Driver drowsiness: EAR < 0.22 AND head pitch > 25 deg (Driver ROI only)
        closed_eye = [
            (0.0, 0.5),
            (0.3, 0.48),
            (0.7, 0.48),
            (1.0, 0.5),
            (0.7, 0.52),
            (0.3, 0.52),
        ]
        drowsy_kp = PoseKeypoints(left_eye=closed_eye, right_eye=closed_eye, head_pitch_deg=30.0)
        is_drowsy_driver, ear, pitch = check_driver_drowsiness(drowsy_kp, is_driver=True)
        self.assertTrue(is_drowsy_driver)
        self.assertLess(ear, 0.22)
        self.assertGreater(pitch, 25.0)

        # Passenger ROI must NEVER trigger driver drowsiness
        is_drowsy_pass, _, _ = check_driver_drowsiness(drowsy_kp, is_driver=False)
        self.assertFalse(is_drowsy_pass)


class TestCameraRadarBootAndKillTest(unittest.TestCase):
    """Tests camera rules, LD2410C UART parsing, boot-blind reconstruction, and ROC."""

    def test_camera_mode_forbids_1080p_and_480p(self):
        validate_camera_mode(1640, 1232, "RGB888")
        with self.assertRaises(ValueError):
            validate_camera_mode(1920, 1080, "RGB888")
        with self.assertRaises(ValueError):
            validate_camera_mode(640, 480, "RGB888")

    def test_ld2410c_binary_engineering_frame_and_baseline(self):
        frame = build_sample_engineering_frame(
            target_state=0x02,
            moving_dist_cm=0,
            moving_energy=4,
            stationary_dist_cm=185,
            stationary_energy=68,
            detect_dist_cm=185,
            moving_gates=[3, 4, 2, 1, 0, 0, 0, 0, 0],
            stationary_gates=[12, 18, 68, 34, 15, 5, 2, 1, 0],
        )
        reading = parse_ld2410_frame(frame)
        self.assertIsNotNone(reading)
        assert reading is not None
        self.assertTrue(reading.presence)
        self.assertTrue(reading.engineering_mode)
        self.assertEqual(reading.stationary_energy, 68)
        self.assertEqual(reading.cabin_stationary_energies(), [12, 18, 68, 34, 15])

        drv = LD2410RadarDriver(simulate=True)
        drv.open_for_parked_scan()
        self.assertTrue(drv.power_rail.is_powered)
        empties = [drv.read_frame(simulated_occupied=False) for _ in range(25)]
        drv.calibrate_empty_cabin([e for e in empties if e is not None])
        ev = drv.evaluate_stationary_presence(reading)
        self.assertTrue(ev.exceeds_baseline)
        self.assertIn(2, ev.triggered_gates)
        drv.close_and_depower()
        self.assertFalse(drv.power_rail.is_powered)

    def test_boot_blind_reconstructs_switch_changes(self):
        recon = BootStateReconstructor()
        pre = HardwareSwitchSnapshot(False, True, buckle_closed={"Rear_Left": True})
        post = HardwareSwitchSnapshot(False, False, buckle_closed={"Rear_Left": False})
        boot_blind, events = recon.reconstruct_on_boot(pre, post)
        self.assertTrue(boot_blind)
        self.assertEqual(len(events), 2)
        recon.clear_boot_blind_after_full_scan()
        self.assertFalse(recon.boot_blind)

    def test_kill_test_24_trial_schedule_and_roc_calibration(self):
        sched = build_24_trial_schedule()
        self.assertEqual(len(sched), 24)
        self.assertEqual(sum(1 for r in sched if r["lighting"] == "day"), 12)
        self.assertEqual(sum(1 for r in sched if r["lighting"] == "night_ir"), 12)

        with tempfile.TemporaryDirectory() as tmp:
            trials, roc_pts, summary = run_simulated_kill_test(Path(tmp))
            self.assertEqual(len(trials), 24)
            self.assertGreater(len(roc_pts), 5)
            self.assertTrue((Path(tmp) / "kill_test_results.csv").exists())
            self.assertTrue((Path(tmp) / "roc_curve.csv").exists())
            self.assertTrue((Path(tmp) / "roc_summary.json").exists())
            self.assertTrue(summary.meets_target_criteria)
            self.assertIsNotNone(summary.calibrated_snr_threshold)
            self.assertIsNotNone(summary.operating_recall)
            self.assertIsNotNone(summary.operating_fpr)
            self.assertGreaterEqual(summary.operating_recall, 0.90)  # type: ignore
            self.assertLessEqual(summary.operating_fpr, 0.05)  # type: ignore

        # 6 s vs 20 s offline comparison sanity check
        tr = generate_synthetic_breathing_trace(duration_s=20.0, fps=30.0, breath_hz=0.30, signal_amp=0.36, seed=12)
        comp = compare_6s_vs_20s_windows(tr, fps=30.0)
        self.assertLess(
            comp["window_20s"]["freq_resolution_hz"],  # type: ignore
            comp["window_6s"]["freq_resolution_hz"],  # type: ignore
        )


if __name__ == "__main__":
    unittest.main()
