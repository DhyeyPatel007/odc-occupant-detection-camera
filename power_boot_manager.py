#!/usr/bin/env python3
"""ODC Phase 2 — Pi-Only Hardware Power Latch & Fast-Boot Manager.

Software companion to the locked Pi-only hardware latch (P-MOSFET high-side
switch + diode-OR wake from ignition 12V & door-ajar switch). Zero ESP32,
zero Arduino, zero always-on microcontroller.

Responsibilities:
  1. Latch Hold Control (`latch_hold_gpio`): asserted HIGH immediately on boot
     so the Pi stays powered after a brief door-open pulse; released LOW ONLY
     when ignition is OFF, parked EVM+Radar scan confirms cabin clear, and the
     boolean switch snapshot is persisted to disk.
  2. Radar Switched Rail (`radar_rail_gpio`): enabled ONLY during the parked
     scan window, NEVER always-on parked.
  3. 850 nm IR Illuminator (`ir_enable_gpio`): digital constant-current DC
     ON/OFF only — strictly forbids PWM dimming (PWM flicker corrupts EVM).
  4. Fast-Boot Switch Reconstruction: compares current hardware door & 5 seat
     buckle states against `state/last_switches.json` (strictly booleans, zero
     photos/biometrics) and exposes `boot_blind` flag + `boot_blind_duration_s`
     + `parked_current_state` for the dashboard.
"""

from __future__ import annotations

import enum
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from vision_evm_core import BootStateReconstructor, HardwareSwitchSnapshot


class PowerState(enum.Enum):
    BOOT_RECONSTRUCTING = "boot_reconstructing"
    DRIVING_RAIL_ACTIVE = "driving_rail_active"
    PARKED_SETTLE_10S = "parked_settle_10s"
    PARKED_SCAN_ACTIVE_SWITCHED_RAIL = "parked_scan_active_switched_rail"
    PARKED_ALARM_HOLD = "parked_alarm_hold"
    SHUTDOWN_LATCH_RELEASED = "shutdown_latch_released"


@dataclass(frozen=True)
class Pi5GPIOPinMap:
    """Canonical Raspberry Pi 5 BCM GPIO assignments (matches docs/WIRING.md)."""

    ignition_sense_bcm: int = 17
    door_ajar_sense_bcm: int = 27
    buckle_driver_bcm: int = 5
    buckle_front_pass_bcm: int = 6
    buckle_rear_left_bcm: int = 13
    buckle_rear_center_bcm: int = 19
    buckle_rear_right_bcm: int = 26

    # Outputs (Pi-only control; no ESP32/Arduino)
    pmosfet_latch_hold_bcm: int = 22
    radar_switched_rail_bcm: int = 23
    ir_850nm_dc_enable_bcm: int = 24  # Digital ON/OFF constant-current DC ONLY (NO PWM)
    cabin_buzzer_bcm: int = 25
    horn_hazard_relay_bcm: int = 12


class PowerBootManager:
    """Manages Pi-only P-MOSFET latch lifecycle, switched radar rail, and boot reconstruction."""

    def __init__(
        self,
        state_file: Path = Path("state/last_switches.json"),
        pin_map: Optional[Pi5GPIOPinMap] = None,
        simulate: bool = True,
    ) -> None:
        self.state_file = state_file
        self.pin_map = pin_map or Pi5GPIOPinMap()
        self.simulate = simulate
        self.reconstructor = BootStateReconstructor(state_file=state_file)

        self.power_state: PowerState = PowerState.BOOT_RECONSTRUCTING
        self.latch_held: bool = True
        self.radar_rail_powered: bool = False
        self.ir_dc_enabled: bool = False
        self.boot_blind: bool = True
        self.boot_blind_duration_s: Optional[float] = None
        self.reconstructed_events: List[str] = []
        self._last_saved_ts: Optional[float] = None

    def load_pre_sleep_switches(self) -> Optional[HardwareSwitchSnapshot]:
        """Read last persisted boolean switch snapshot (no photos/biometrics)."""
        if not self.state_file.exists():
            return None
        data = json.loads(self.state_file.read_text(encoding="utf-8"))
        self._last_saved_ts = data.get("saved_ts")
        return HardwareSwitchSnapshot(
            ignition_on=bool(data.get("ignition_on", False)),
            doors_closed=bool(data.get("doors_closed", True)),
            buckle_closed={
                str(k): bool(v) for k, v in data.get("buckle_closed", {}).items()
            },
            night_ir_mode=bool(data.get("night_ir_mode", False)),
        )

    def save_switch_snapshot(
        self, switches: HardwareSwitchSnapshot, now_ts: Optional[float] = None
    ) -> None:
        """Persist strictly boolean door/buckle/ignition switch states before sleep."""
        ts = time.time() if now_ts is None else now_ts
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "saved_ts": round(ts, 3),
            "ignition_on": bool(switches.ignition_on),
            "doors_closed": bool(switches.doors_closed),
            "buckle_closed": {str(k): bool(v) for k, v in switches.buckle_closed.items()},
            "night_ir_mode": bool(switches.night_ir_mode),
        }
        self.state_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        self._last_saved_ts = ts

    def on_boot(
        self,
        boot_switches: HardwareSwitchSnapshot,
        boot_ts: Optional[float] = None,
    ) -> Tuple[bool, List[str]]:
        """Assert P-MOSFET latch hold HIGH and reconstruct switch changes missed during boot."""
        ts = time.time() if boot_ts is None else boot_ts
        self.latch_held = True
        self.radar_rail_powered = False

        pre_sleep = self.load_pre_sleep_switches()
        if self._last_saved_ts is not None:
            self.boot_blind_duration_s = round(max(0.0, ts - float(self._last_saved_ts)), 2)
        else:
            self.boot_blind_duration_s = None

        self.boot_blind, self.reconstructed_events = self.reconstructor.reconstruct_on_boot(
            pre_sleep, boot_switches
        )
        self.power_state = (
            PowerState.DRIVING_RAIL_ACTIVE
            if boot_switches.ignition_on
            else PowerState.BOOT_RECONSTRUCTING
        )
        return self.boot_blind, list(self.reconstructed_events)

    def set_ir_illuminator(self, enabled: bool, pwm_duty_cycle: Optional[float] = None) -> None:
        """Control 850 nm IR constant-current DC enable pin. Explicitly rejects PWM."""
        if pwm_duty_cycle is not None:
            raise ValueError(
                "PWM dimming is strictly forbidden for the 850 nm IR illuminator: "
                "PWM flicker aliases into the 0.2–1.0 Hz EVM breathing band. "
                "Use constant-current DC ON/OFF only."
            )
        self.ir_dc_enabled = bool(enabled)

    def update_lifecycle(
        self,
        switches: HardwareSwitchSnapshot,
        evm_settle_complete: bool,
        parked_scan_complete: bool,
        alarm_active: bool,
        now_ts: Optional[float] = None,
    ) -> PowerState:
        """Update Pi power-latch, radar switched rail, and boot-blind clearance."""
        self.set_ir_illuminator(enabled=switches.night_ir_mode)

        if switches.ignition_on:
            self.latch_held = True
            self.radar_rail_powered = False  # Radar active during parked scan only
            self.power_state = PowerState.DRIVING_RAIL_ACTIVE
            return self.power_state

        # Ignition OFF
        if alarm_active:
            self.latch_held = True
            self.radar_rail_powered = True
            self.power_state = PowerState.PARKED_ALARM_HOLD
            return self.power_state

        if not switches.doors_closed:
            self.latch_held = True
            self.radar_rail_powered = False
            self.power_state = PowerState.BOOT_RECONSTRUCTING
            return self.power_state

        if not evm_settle_complete:
            self.latch_held = True
            self.radar_rail_powered = False
            self.power_state = PowerState.PARKED_SETTLE_10S
            return self.power_state

        if not parked_scan_complete:
            self.latch_held = True
            self.radar_rail_powered = True  # Switched rail powered ONLY during parked scan
            self.power_state = PowerState.PARKED_SCAN_ACTIVE_SWITCHED_RAIL
            return self.power_state

        # Parked scan completed with cabin confirmed clear -> clear boot-blind,
        # depower radar rail, persist switch snapshot, and release P-MOSFET latch hold!
        self.reconstructor.clear_boot_blind_after_full_scan()
        self.boot_blind = False
        self.radar_rail_powered = False
        self.ir_dc_enabled = False
        self.save_switch_snapshot(switches, now_ts=now_ts)
        self.latch_held = False
        self.power_state = PowerState.SHUTDOWN_LATCH_RELEASED
        return self.power_state

    def to_dict(self) -> Dict[str, object]:
        return {
            "power_state": self.power_state.value,
            "latch_held": self.latch_held,
            "radar_rail_powered": self.radar_rail_powered,
            "ir_dc_enabled": self.ir_dc_enabled,
            "boot_blind": self.boot_blind,
            "boot_blind_duration_s": self.boot_blind_duration_s,
            "reconstructed_events": list(self.reconstructed_events),
        }
