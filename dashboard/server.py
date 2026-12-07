#!/usr/bin/env python3
"""ODC Phase 1 — FastAPI + WebSocket Seat-Map Dashboard Server (5 Hz).

Serves the plain HTML + vanilla JS dashboard from `dashboard/static/` and
streams the locked JSON seat-map contract at 5 Hz over `/ws/telemetry`.

Usage on Raspberry Pi 5:
    uvicorn dashboard.server:app --host 0.0.0.0 --port 8000

Simulation mode (no Pi hardware required):
    ODC_SIMULATE=1 uvicorn dashboard.server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
CONFIG_DIR = ROOT_DIR / "config"
ARTIFACTS_ROC_PATH = ROOT_DIR / "artifacts" / "kill_test_sim" / "roc_summary.json"
SIM_SNAPSHOTS_PATH = STATIC_DIR / "sim_snapshots.json"

TELEMETRY_HZ = 5.0
TELEMETRY_PERIOD_S = 1.0 / TELEMETRY_HZ

app = FastAPI(
    title="ODC Phase 1 Dashboard",
    description="Raspberry Pi 5 Occupant Detection Camera — 5 Hz seat-map, EVM spectrum/heatmap, and LD2410C radar server.",
    version="1.0.0",
)


class TelemetryStateStore:
    """Thread-safe container holding the latest ODC telemetry payload."""

    def __init__(self) -> None:
        self.simulate: bool = os.environ.get("ODC_SIMULATE", "1") == "1"
        self.active_scenario: str = "parked_child_blanket"
        self._scenarios: Dict[str, Dict[str, Any]] = {}
        self._live_payload: Optional[Dict[str, Any]] = None
        self._load_sim_snapshots()

    def _load_sim_snapshots(self) -> None:
        if SIM_SNAPSHOTS_PATH.exists():
            data = json.loads(SIM_SNAPSHOTS_PATH.read_text(encoding="utf-8"))
            self._scenarios = data.get("scenarios", {})

    def set_live_payload(self, payload: Dict[str, Any]) -> None:
        """Called by vision_evm_core.ODCCorePipeline on Raspberry Pi 5."""
        self.simulate = False
        self._live_payload = payload

    def set_scenario(self, scenario_key: str) -> Dict[str, Any]:
        if scenario_key not in self._scenarios:
            raise KeyError(f"Unknown scenario: {scenario_key}")
        self.active_scenario = scenario_key
        return self.get_current_payload()

    def get_current_payload(self) -> Dict[str, Any]:
        if (not self.simulate) and self._live_payload is not None:
            return self._live_payload

        if not self._scenarios:
            self._load_sim_snapshots()
        snap = self._scenarios.get(self.active_scenario)
        if snap is None and self._scenarios:
            snap = next(iter(self._scenarios.values()))
        if snap is None:
            return {
                "timestamp": datetime.now(tz=timezone.utc).isoformat(),
                "vehicle_state": {
                    "ignition": "OFF",
                    "doors_closed": True,
                    "active_mode": "awaiting_pipeline",
                    "vision_health": "initializing",
                    "night_ir_mode": False,
                    "boot_blind": True,
                    "parked_current_state": "boot_initializing",
                    "radar_rail_powered": False,
                    "boot_reconstructed_events": [],
                },
                "summary": {
                    "total_living_occupants": 0,
                    "rated_capacity": 5,
                    "overload_alert": False,
                    "critical_alarm": False,
                    "alarm_sources": [],
                },
                "seats": [],
            }

        # Stamp fresh UTC timestamp for 5 Hz stream
        payload = json.loads(json.dumps(snap))
        payload["timestamp"] = datetime.now(tz=timezone.utc).isoformat()
        payload["stream_source"] = "python_fastapi_sim"
        return payload


store = TelemetryStateStore()


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/state")
async def get_state() -> JSONResponse:
    return JSONResponse(store.get_current_payload())


@app.post("/api/scenario/{scenario_key}")
async def switch_scenario(scenario_key: str) -> JSONResponse:
    try:
        payload = store.set_scenario(scenario_key)
        return JSONResponse(payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/config/rois")
async def get_rois_config() -> JSONResponse:
    rois_path = CONFIG_DIR / "seat_rois.json"
    if not rois_path.exists():
        raise HTTPException(status_code=404, detail="config/seat_rois.json not found")
    return JSONResponse(json.loads(rois_path.read_text(encoding="utf-8")))


@app.get("/api/config/calibration")
async def get_calibration_config() -> JSONResponse:
    cal_path = CONFIG_DIR / "calibration.json"
    if not cal_path.exists():
        raise HTTPException(status_code=404, detail="config/calibration.json not found")
    return JSONResponse(json.loads(cal_path.read_text(encoding="utf-8")))


@app.get("/api/kill-test/roc")
async def get_kill_test_roc() -> JSONResponse:
    if ARTIFACTS_ROC_PATH.exists():
        return JSONResponse(json.loads(ARTIFACTS_ROC_PATH.read_text(encoding="utf-8")))
    if SIM_SNAPSHOTS_PATH.exists():
        data = json.loads(SIM_SNAPSHOTS_PATH.read_text(encoding="utf-8"))
        if "kill_test_roc" in data:
            return JSONResponse(data["kill_test_roc"])
    raise HTTPException(status_code=404, detail="No kill-test ROC summary generated yet.")


@app.get("/api/phase2/vidmag")
async def get_phase2_vidmag_crosscheck() -> JSONResponse:
    path = ROOT_DIR / "artifacts" / "vidmag_crosscheck" / "crosscheck_report.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Run tools/vidmag_crosscheck.py first.")
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@app.get("/api/phase2/mount-ab")
async def get_phase2_mount_ab() -> JSONResponse:
    path = ROOT_DIR / "artifacts" / "mount_ab" / "mount_ab_summary.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Run tools/mount_ab_test.py first.")
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@app.get("/api/phase2/validation-matrix")
async def get_phase2_validation_matrix() -> JSONResponse:
    path = ROOT_DIR / "artifacts" / "validation_matrix" / "validation_matrix.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Run tools/validation_matrix.py first.")
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket) -> None:
    """Stream JSON seat-map contract at 5 Hz to connected phone/laptop browsers."""
    await websocket.accept()
    try:
        while True:
            payload = store.get_current_payload()
            await websocket.send_json(payload)
            await asyncio.sleep(TELEMETRY_PERIOD_S)
    except WebSocketDisconnect:
        return


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
