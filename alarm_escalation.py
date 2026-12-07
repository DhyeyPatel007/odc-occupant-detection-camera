#!/usr/bin/env python3
"""ODC Phase 2 — Parked-Occupant Alarm Escalation State Machine.

Driven strictly by Phase 1's `FusionAlarmDecision` (Layer 1 state tracker OR
EVM respiration SNR > calibrated threshold OR LD2410C radar stationary energy >
empty-cabin baseline).

Escalation Stages (Ignition OFF only):
  - STAGE_0_IDLE              : No parked-occupant alarm active.
  - STAGE_1_VERIFY            : Initial trigger confirmation dwell (default 5 s)
                                to reject transient glitches while keeping
                                cabin buzzer & horn off.
  - STAGE_2_LOCAL_WARN        : Local cabin piezo buzzer + dashboard critical
                                alert (dwell default 15 s before exterior alert).
  - STAGE_3_HORN_HAZARD       : Vehicle horn + hazard relay pulse on Pi GPIO
                                (dwell default 30 s).
  - STAGE_4_EMERGENCY_PERSIST : Sustained high-visibility emergency pulse until
                                disarmed by door-open, ignition-on, or manual
                                operator acknowledgement.

Hardware rule:
  - Pi-only GPIO outputs (cabin buzzer + opto-isolated horn/hazard relay).
    Zero ESP32, zero Arduino, zero cloud notification dependency.
  - Privacy: audit log stores timestamps, stage names, and fusion source names
    only — zero occupant photos or biometric data.
"""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from vision_evm_core import FusionAlarmDecision


class AlarmStage(enum.IntEnum):
    STAGE_0_IDLE = 0
    STAGE_1_VERIFY = 1
    STAGE_2_LOCAL_WARN = 2
    STAGE_3_HORN_HAZARD = 3
    STAGE_4_EMERGENCY_PERSIST = 4


@dataclass
class EscalationTimingConfig:
    """Configurable stage dwell timings (seconds).

    TODO: Verify final escalation timings against local vehicle safety
    expectations during Phase 2 in-car trials.
    """

    verify_dwell_s: float = 5.0
    local_warn_dwell_s: float = 15.0
    horn_hazard_dwell_s: float = 30.0


@dataclass
class AlarmOutputs:
    """Hardware output flags driven by the Pi 5 GPIO relay/buzzer interface."""

    dashboard_critical: bool = False
    cabin_buzzer_on: bool = False
    horn_relay_pulse: bool = False
    hazard_relay_on: bool = False


@dataclass
class EscalationEvent:
    timestamp: float
    from_stage: str
    to_stage: str
    reason: str
    sources: List[str] = field(default_factory=list)


@dataclass
class EscalationSnapshot:
    stage: AlarmStage
    stage_name: str
    elapsed_in_stage_s: float
    total_alarm_elapsed_s: float
    active_sources: List[str]
    acknowledged: bool
    outputs: AlarmOutputs


class AlarmEscalationController:
    """Deterministic multi-stage parked-occupant alarm escalation state machine."""

    def __init__(self, config: Optional[EscalationTimingConfig] = None) -> None:
        self.config = config or EscalationTimingConfig()
        self.stage: AlarmStage = AlarmStage.STAGE_0_IDLE
        self._stage_entered_ts: Optional[float] = None
        self._alarm_started_ts: Optional[float] = None
        self._acknowledged: bool = False
        self._active_sources: List[str] = []
        self.audit_log: List[EscalationEvent] = []

    def _transition(self, new_stage: AlarmStage, ts: float, reason: str, sources: List[str]) -> None:
        if new_stage == self.stage:
            return
        self.audit_log.append(
            EscalationEvent(
                timestamp=round(ts, 3),
                from_stage=self.stage.name,
                to_stage=new_stage.name,
                reason=reason,
                sources=list(sources),
            )
        )
        self.stage = new_stage
        self._stage_entered_ts = ts
        if new_stage == AlarmStage.STAGE_0_IDLE:
            self._alarm_started_ts = None
            self._acknowledged = False
            self._active_sources = []
        elif self._alarm_started_ts is None:
            self._alarm_started_ts = ts

    def acknowledge(self, now_ts: Optional[float] = None, reason: str = "operator_ack") -> EscalationSnapshot:
        """Manually disarm active alarm (e.g., from dashboard or cabin button)."""
        ts = time.time() if now_ts is None else now_ts
        self._acknowledged = True
        self._transition(AlarmStage.STAGE_0_IDLE, ts, reason=reason, sources=[])
        return self.snapshot(ts)

    def update(
        self,
        fusion: FusionAlarmDecision,
        ignition_on: bool,
        doors_closed: bool,
        now_ts: Optional[float] = None,
    ) -> EscalationSnapshot:
        """Advance escalation state machine given latest fusion decision and vehicle state."""
        ts = time.time() if now_ts is None else now_ts

        # Automatic disarm rules: driving resumed OR door opened to retrieve occupant
        if ignition_on:
            if self.stage != AlarmStage.STAGE_0_IDLE:
                self._transition(AlarmStage.STAGE_0_IDLE, ts, "disarm_ignition_on", [])
            return self.snapshot(ts)

        if not doors_closed:
            if self.stage != AlarmStage.STAGE_0_IDLE:
                self._transition(AlarmStage.STAGE_0_IDLE, ts, "disarm_door_opened", [])
            return self.snapshot(ts)

        # If fusion clears before exterior horn stage, return cleanly to IDLE
        if not fusion.alarm_active:
            if self.stage in (AlarmStage.STAGE_1_VERIFY, AlarmStage.STAGE_2_LOCAL_WARN):
                self._transition(AlarmStage.STAGE_0_IDLE, ts, "fusion_cleared", [])
            return self.snapshot(ts)

        self._active_sources = list(fusion.sources)

        if self.stage == AlarmStage.STAGE_0_IDLE:
            self._transition(AlarmStage.STAGE_1_VERIFY, ts, "fusion_triggered", fusion.sources)
            return self.snapshot(ts)

        elapsed_stage = ts - (self._stage_entered_ts or ts)

        if self.stage == AlarmStage.STAGE_1_VERIFY:
            if elapsed_stage >= self.config.verify_dwell_s:
                self._transition(
                    AlarmStage.STAGE_2_LOCAL_WARN, ts, "verify_dwell_elapsed", fusion.sources
                )
        elif self.stage == AlarmStage.STAGE_2_LOCAL_WARN:
            if elapsed_stage >= self.config.local_warn_dwell_s:
                self._transition(
                    AlarmStage.STAGE_3_HORN_HAZARD, ts, "local_warn_dwell_elapsed", fusion.sources
                )
        elif self.stage == AlarmStage.STAGE_3_HORN_HAZARD:
            if elapsed_stage >= self.config.horn_hazard_dwell_s:
                self._transition(
                    AlarmStage.STAGE_4_EMERGENCY_PERSIST,
                    ts,
                    "horn_hazard_dwell_elapsed",
                    fusion.sources,
                )

        return self.snapshot(ts)

    def outputs_for_stage(self) -> AlarmOutputs:
        if self.stage == AlarmStage.STAGE_0_IDLE:
            return AlarmOutputs()
        if self.stage == AlarmStage.STAGE_1_VERIFY:
            return AlarmOutputs(dashboard_critical=True)
        if self.stage == AlarmStage.STAGE_2_LOCAL_WARN:
            return AlarmOutputs(dashboard_critical=True, cabin_buzzer_on=True)
        if self.stage == AlarmStage.STAGE_3_HORN_HAZARD:
            return AlarmOutputs(
                dashboard_critical=True,
                cabin_buzzer_on=True,
                horn_relay_pulse=True,
                hazard_relay_on=True,
            )
        return AlarmOutputs(
            dashboard_critical=True,
            cabin_buzzer_on=True,
            horn_relay_pulse=True,
            hazard_relay_on=True,
        )

    def snapshot(self, now_ts: Optional[float] = None) -> EscalationSnapshot:
        ts = time.time() if now_ts is None else now_ts
        elapsed_stage = (
            round(max(0.0, ts - self._stage_entered_ts), 2)
            if self._stage_entered_ts is not None and self.stage != AlarmStage.STAGE_0_IDLE
            else 0.0
        )
        total_elapsed = (
            round(max(0.0, ts - self._alarm_started_ts), 2)
            if self._alarm_started_ts is not None and self.stage != AlarmStage.STAGE_0_IDLE
            else 0.0
        )
        return EscalationSnapshot(
            stage=self.stage,
            stage_name=self.stage.name,
            elapsed_in_stage_s=elapsed_stage,
            total_alarm_elapsed_s=total_elapsed,
            active_sources=list(self._active_sources),
            acknowledged=self._acknowledged,
            outputs=self.outputs_for_stage(),
        )

    def to_dict(self, now_ts: Optional[float] = None) -> Dict[str, object]:
        snap = self.snapshot(now_ts)
        return {
            "stage_id": int(snap.stage),
            "stage_name": snap.stage_name,
            "elapsed_in_stage_s": snap.elapsed_in_stage_s,
            "total_alarm_elapsed_s": snap.total_alarm_elapsed_s,
            "active_sources": snap.active_sources,
            "acknowledged": snap.acknowledged,
            "outputs": {
                "dashboard_critical": snap.outputs.dashboard_critical,
                "cabin_buzzer_on": snap.outputs.cabin_buzzer_on,
                "horn_relay_pulse": snap.outputs.horn_relay_pulse,
                "hazard_relay_on": snap.outputs.hazard_relay_on,
            },
            "audit_event_count": len(self.audit_log),
        }
