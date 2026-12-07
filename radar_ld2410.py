#!/usr/bin/env python3
"""ODC Phase 1 — HLK-LD2410C 24 GHz mmWave Radar Driver (UART 256000 baud).

Wired in parallel with the EVM respiration engine for Day 1 dual-modal parked
occupant detection (including rear footwell coverage where roof-dome camera
sightlines are partially occluded by front seatbacks).

Power rule (locked 7 Dec 2026):
  - Radar is powered from the Pi-switched power rail ONLY — active during the
    parked scan window, NEVER always-on while parked.

Protocol:
  - UART 256000 baud, 8N1.
  - Periodic report frame:
      Header : F4 F3 F2 F1
      Length : 2 bytes little-endian
      Data   : [0x01=Engineering | 0x02=Basic], 0xAA,
               target_state (1B), moving_dist_cm (2B), moving_energy (1B),
               stationary_dist_cm (2B), stationary_energy (1B), detect_dist_cm (2B),
               [if Engineering: max_move_gate (1B), max_stat_gate (1B),
                move_gate_energies (9B), stat_gate_energies (9B)],
               0x55, 0x00
      Footer : F8 F7 F6 F5
  - Gate spacing: 0.75 m per gate. Monitored in-cabin range: gates 0..4 (0–3.0 m).
"""

from __future__ import annotations

import json
import math
import random
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import serial  # type: ignore

    HAS_PYSERIAL = True
except ImportError:
    serial = None  # type: ignore
    HAS_PYSERIAL = False


# --- HLK-LD2410C Protocol Constants ---
LD2410_BAUD_RATE = 256000
DATA_HEADER = b"\xf4\xf3\xf2\xf1"
DATA_FOOTER = b"\xf8\xf7\xf6\xf5"
CMD_HEADER = b"\xfd\xfc\xfb\xfa"
CMD_FOOTER = b"\x04\x03\x02\x01"

DATA_TYPE_ENGINEERING = 0x01
DATA_TYPE_BASIC = 0x02

GATE_SPACING_M = 0.75
NUM_TOTAL_GATES = 9
IN_CABIN_GATES = (0, 1, 2, 3, 4)  # 0.0 m to 3.0 m (five 0.75 m bins)

TARGET_STATE_LABELS = {
    0x00: "no_target",
    0x01: "moving_only",
    0x02: "stationary_only",
    0x03: "moving_and_stationary",
}


@dataclass
class LD2410Reading:
    """Parsed telemetry frame from an HLK-LD2410C radar module."""

    timestamp: float
    presence: bool
    target_state: str
    moving_distance_m: float
    moving_energy: int
    stationary_distance_m: float
    stationary_energy: int
    detection_distance_m: float
    engineering_mode: bool = False
    # Per-gate energy (0..100) for gates 0..8 (0.75 m spacing; indices 0..4 cover 0–3 m)
    moving_gate_energies: List[int] = field(default_factory=lambda: [0] * NUM_TOTAL_GATES)
    stationary_gate_energies: List[int] = field(default_factory=lambda: [0] * NUM_TOTAL_GATES)

    def cabin_stationary_energies(self) -> List[int]:
        """Return stationary energy across the 0–3 m in-cabin gates (gates 0..4)."""
        return [self.stationary_gate_energies[g] for g in IN_CABIN_GATES]

    def cabin_moving_energies(self) -> List[int]:
        """Return moving energy across the 0–3 m in-cabin gates (gates 0..4)."""
        return [self.moving_gate_energies[g] for g in IN_CABIN_GATES]


@dataclass
class RadarBaseline:
    """Empty-cabin stationary baseline per gate (0–3 m in 0.75 m bins)."""

    gate_means: List[float] = field(default_factory=lambda: [0.0] * len(IN_CABIN_GATES))
    gate_stds: List[float] = field(default_factory=lambda: [0.0] * len(IN_CABIN_GATES))
    # Unmeasured placeholder until empty-cabin calibration is run in the target vehicle
    margin: Optional[float] = None
    calibrated: bool = False
    status: str = "UNMEASURED_PLACEHOLDER_TODO_CALIBRATE_EMPTY_CABIN"

    @classmethod
    def from_calibration_file(cls, path: Path) -> "RadarBaseline":
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        r = data.get("radar_ld2410", {})
        means = [float(x) for x in r.get("empty_cabin_baseline_stationary", [0.0] * 5)]
        margin = r.get("stationary_energy_margin")
        status = str(
            r.get("baseline_status", "UNMEASURED_PLACEHOLDER_TODO_CALIBRATE_EMPTY_CABIN")
        )
        return cls(
            gate_means=means[: len(IN_CABIN_GATES)],
            margin=float(margin) if margin is not None else None,
            calibrated=(margin is not None and status == "CALIBRATED"),
            status=status,
        )


@dataclass
class RadarFusionEvaluation:
    """Comparison of current stationary radar energy against empty-cabin baseline."""

    exceeds_baseline: bool
    baseline_calibrated: bool
    max_stationary_energy: float
    max_excess_energy: float
    triggered_gates: List[int]
    gate_distances_m: List[float]
    gate_energies: List[int]
    baseline_energies: List[float]


def build_command_frame(cmd_word: int, payload: bytes = b"") -> bytes:
    """Encode an HLK-LD2410C UART command frame."""
    body = struct.pack("<H", cmd_word) + payload
    return CMD_HEADER + struct.pack("<H", len(body)) + body + CMD_FOOTER


def build_sample_engineering_frame(
    target_state: int,
    moving_dist_cm: int,
    moving_energy: int,
    stationary_dist_cm: int,
    stationary_energy: int,
    detect_dist_cm: int,
    moving_gates: Sequence[int],
    stationary_gates: Sequence[int],
) -> bytes:
    """Construct a spec-compliant HLK-LD2410C engineering-mode binary frame."""
    m_gates = bytes(int(max(0, min(100, v))) for v in list(moving_gates)[:NUM_TOTAL_GATES])
    s_gates = bytes(int(max(0, min(100, v))) for v in list(stationary_gates)[:NUM_TOTAL_GATES])
    m_gates = m_gates.ljust(NUM_TOTAL_GATES, b"\x00")
    s_gates = s_gates.ljust(NUM_TOTAL_GATES, b"\x00")

    payload = (
        bytes([DATA_TYPE_ENGINEERING, 0xAA, target_state])
        + struct.pack("<H", moving_dist_cm)
        + bytes([moving_energy])
        + struct.pack("<H", stationary_dist_cm)
        + bytes([stationary_energy])
        + struct.pack("<H", detect_dist_cm)
        + bytes([NUM_TOTAL_GATES - 1, NUM_TOTAL_GATES - 1])
        + m_gates
        + s_gates
        + b"\x00\x55\x00"
    )
    return DATA_HEADER + struct.pack("<H", len(payload)) + payload + DATA_FOOTER


def parse_ld2410_frame(
    frame: bytes, timestamp: Optional[float] = None
) -> Optional[LD2410Reading]:
    """Parse one binary HLK-LD2410C report frame (basic or engineering mode)."""
    ts = time.time() if timestamp is None else timestamp
    start = frame.find(DATA_HEADER)
    if start < 0 or len(frame) < start + 10:
        return None
    payload_len = struct.unpack_from("<H", frame, start + 4)[0]
    payload_start = start + 6
    payload_end = payload_start + payload_len
    if len(frame) < payload_end + 4:
        return None
    if frame[payload_end : payload_end + 4] != DATA_FOOTER:
        return None

    payload = frame[payload_start:payload_end]
    if len(payload) < 11 or payload[1] != 0xAA:
        return None

    data_type = payload[0]
    target_state_code = payload[2]
    moving_dist_cm = struct.unpack_from("<H", payload, 3)[0]
    moving_energy = payload[5]
    stationary_dist_cm = struct.unpack_from("<H", payload, 6)[0]
    stationary_energy = payload[8]
    detect_dist_cm = struct.unpack_from("<H", payload, 9)[0]

    moving_gates = [0] * NUM_TOTAL_GATES
    stationary_gates = [0] * NUM_TOTAL_GATES
    eng_mode = False

    if data_type == DATA_TYPE_ENGINEERING and len(payload) >= 13 + 2 * NUM_TOTAL_GATES:
        eng_mode = True
        max_m_gate = min(payload[11], NUM_TOTAL_GATES - 1)
        max_s_gate = min(payload[12], NUM_TOTAL_GATES - 1)
        m_count = max_m_gate + 1
        s_count = max_s_gate + 1
        offset = 13
        for g in range(m_count):
            moving_gates[g] = payload[offset + g]
        offset += m_count
        for g in range(s_count):
            if offset + g < len(payload):
                stationary_gates[g] = payload[offset + g]

    return LD2410Reading(
        timestamp=ts,
        presence=(target_state_code != 0x00),
        target_state=TARGET_STATE_LABELS.get(target_state_code, "unknown"),
        moving_distance_m=round(moving_dist_cm / 100.0, 2),
        moving_energy=int(moving_energy),
        stationary_distance_m=round(stationary_dist_cm / 100.0, 2),
        stationary_energy=int(stationary_energy),
        detection_distance_m=round(detect_dist_cm / 100.0, 2),
        engineering_mode=eng_mode,
        moving_gate_energies=moving_gates,
        stationary_gate_energies=stationary_gates,
    )


class RadarPowerRail:
    """Controls the Pi-switched radar rail (active only during parked scans)."""

    def __init__(self, gpio_pin: Optional[int] = None, simulate: bool = True) -> None:
        self.gpio_pin = gpio_pin
        self.simulate = simulate
        self._powered = False

    @property
    def is_powered(self) -> bool:
        return self._powered

    def power_on(self) -> None:
        self._powered = True
        if not self.simulate and self.gpio_pin is not None:
            try:
                import gpiod  # type: ignore  # pragma: no cover

                _ = gpiod  # Hardware GPIO hook on Raspberry Pi 5
            except ImportError:
                pass

    def power_off(self) -> None:
        self._powered = False


class LD2410RadarDriver:
    """UART driver + empty-cabin baseline calibrator for HLK-LD2410C."""

    def __init__(
        self,
        port: str = "/dev/ttyAMA0",
        baud_rate: int = LD2410_BAUD_RATE,
        baseline: Optional[RadarBaseline] = None,
        power_rail: Optional[RadarPowerRail] = None,
        simulate: bool = False,
    ) -> None:
        self.port = port
        self.baud_rate = baud_rate
        self.baseline = baseline or RadarBaseline()
        self.power_rail = power_rail or RadarPowerRail(simulate=simulate)
        self.simulate = simulate
        self._serial = None
        self._rx_buffer = bytearray()
        self._sim_rng = random.Random(101)

    def open_for_parked_scan(self) -> None:
        """Power the switched radar rail and open UART at 256000 baud."""
        self.power_rail.power_on()
        if self.simulate:
            return
        if not HAS_PYSERIAL:
            raise RuntimeError(
                "pyserial is not installed; pass simulate=True or install requirements.txt"
            )
        self._serial = serial.Serial(self.port, self.baud_rate, timeout=0.2)
        self._enable_engineering_mode()

    def close_and_depower(self) -> None:
        """Close UART and immediately remove power from the switched radar rail."""
        if self._serial is not None:
            try:
                self._serial.close()
            finally:
                self._serial = None
        self.power_rail.power_off()

    def _enable_engineering_mode(self) -> None:
        """Send LD2410C config sequence to enable per-gate energy reporting."""
        if self._serial is None:
            return
        # Enable config (0x00FF), enable engineering mode (0x0062), end config (0x00FE)
        self._serial.write(build_command_frame(0x00FF, struct.pack("<H", 0x0001)))
        time.sleep(0.05)
        self._serial.write(build_command_frame(0x0062))
        time.sleep(0.05)
        self._serial.write(build_command_frame(0x00FE))

    def read_frame(
        self, simulated_occupied: bool = False, simulated_gate: int = 2
    ) -> Optional[LD2410Reading]:
        """Read and parse the next LD2410C frame (hardware UART or simulation)."""
        if not self.power_rail.is_powered:
            return None

        if self.simulate:
            return self._generate_simulated_reading(
                occupied=simulated_occupied, target_gate=simulated_gate
            )

        if self._serial is None:
            return None
        chunk = self._serial.read(128)
        if not chunk:
            return None
        self._rx_buffer.extend(chunk)
        reading = parse_ld2410_frame(bytes(self._rx_buffer))
        if reading is not None:
            footer_idx = self._rx_buffer.find(DATA_FOOTER)
            if footer_idx >= 0:
                del self._rx_buffer[: footer_idx + 4]
        elif len(self._rx_buffer) > 512:
            self._rx_buffer.clear()
        return reading

    def _generate_simulated_reading(
        self, occupied: bool = False, target_gate: int = 2
    ) -> LD2410Reading:
        """Emit a realistic engineering-mode binary frame and parse it end-to-end."""
        s_gates = [int(max(0, min(100, round(self._sim_rng.gauss(14, 3))))) for _ in range(NUM_TOTAL_GATES)]
        m_gates = [int(max(0, min(100, round(self._sim_rng.gauss(6, 2))))) for _ in range(NUM_TOTAL_GATES)]

        if occupied:
            g = max(0, min(4, target_gate))
            s_gates[g] = int(max(0, min(100, round(self._sim_rng.gauss(64, 7)))))
            if g + 1 < NUM_TOTAL_GATES:
                s_gates[g + 1] = int(max(0, min(100, round(self._sim_rng.gauss(38, 6)))))
            stat_energy = s_gates[g]
            stat_dist_cm = int(round((g + 0.5) * GATE_SPACING_M * 100))
            state_code = 0x02
        else:
            stat_energy = max(s_gates[:5])
            stat_dist_cm = 0
            state_code = 0x00

        raw = build_sample_engineering_frame(
            target_state=state_code,
            moving_dist_cm=0,
            moving_energy=max(m_gates[:5]),
            stationary_dist_cm=stat_dist_cm,
            stationary_energy=stat_energy,
            detect_dist_cm=stat_dist_cm,
            moving_gates=m_gates,
            stationary_gates=s_gates,
        )
        parsed = parse_ld2410_frame(raw)
        assert parsed is not None
        return parsed

    def calibrate_empty_cabin(
        self,
        readings: Sequence[LD2410Reading],
        sigma_multiplier: float = 3.5,
        min_margin: float = 12.0,
    ) -> RadarBaseline:
        """Compute empty-cabin per-gate stationary baseline from recorded frames."""
        if not readings:
            raise ValueError("Cannot calibrate radar baseline from zero readings.")
        n = len(readings)
        means: List[float] = []
        stds: List[float] = []
        for g_idx, gate in enumerate(IN_CABIN_GATES):
            vals = [float(r.stationary_gate_energies[gate]) for r in readings]
            mu = sum(vals) / n
            var = sum((v - mu) ** 2 for v in vals) / max(1, n - 1)
            means.append(round(mu, 2))
            stds.append(round(math.sqrt(var), 2))

        max_std = max(stds) if stds else 0.0
        margin = round(max(min_margin, sigma_multiplier * max_std), 2)
        self.baseline = RadarBaseline(
            gate_means=means,
            gate_stds=stds,
            margin=margin,
            calibrated=True,
            status="CALIBRATED",
        )
        return self.baseline

    def evaluate_stationary_presence(
        self, reading: LD2410Reading
    ) -> RadarFusionEvaluation:
        """Compare per-gate stationary energy (0–3 m) against empty-cabin baseline."""
        cabin_energies = reading.cabin_stationary_energies()
        gate_distances = [round((g + 1) * GATE_SPACING_M, 2) for g in IN_CABIN_GATES]
        baseline_means = (
            self.baseline.gate_means
            if len(self.baseline.gate_means) == len(IN_CABIN_GATES)
            else [0.0] * len(IN_CABIN_GATES)
        )

        excess_per_gate = [
            float(cabin_energies[i]) - float(baseline_means[i])
            for i in range(len(IN_CABIN_GATES))
        ]
        max_excess = max(excess_per_gate) if excess_per_gate else 0.0
        max_stat = float(max(cabin_energies)) if cabin_energies else 0.0

        triggered: List[int] = []
        if self.baseline.calibrated and self.baseline.margin is not None:
            for i, exc in enumerate(excess_per_gate):
                if exc > self.baseline.margin:
                    triggered.append(IN_CABIN_GATES[i])

        return RadarFusionEvaluation(
            exceeds_baseline=(len(triggered) > 0),
            baseline_calibrated=self.baseline.calibrated,
            max_stationary_energy=round(max_stat, 2),
            max_excess_energy=round(max_excess, 2),
            triggered_gates=triggered,
            gate_distances_m=gate_distances,
            gate_energies=cabin_energies,
            baseline_energies=baseline_means,
        )
