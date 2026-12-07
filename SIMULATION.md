# ODC Phase 1 — Laptop Simulation Mode

You can test the hash cascade, EVM bandpass + Hann FFT engine, LD2410C frame parser, 24-trial kill-test ROC harness, and FastAPI dashboard on any laptop without Raspberry Pi 5 hardware.

## 1. Synthetic EVM Self-Test (0.30 Hz / 18 BPM Buried in Noise)

Verifies 3-level Gaussian pyramid buffer budgeting (`36.13 MB < 65 MB` hard limit), zero-phase 4th-order Butterworth bandpass (`0.2–1.0 Hz`), Hann window FFT peak recovery, and SNR calculation:

```bash
python3 evm_respiration.py --self-test --breath-hz 0.30
```

## 2. Full 24-Trial Kill-Test Simulation & ROC Curve

Runs all 24 trials (6 conditions × 4 repeats, half day / half night-IR) through the real `evm_respiration.py` and `radar_ld2410.py` modules, outputting CSV logs and ROC curves:

```bash
python3 kill_test.py --simulate --output-dir artifacts/kill_test_sim
```

> **Important**: Thresholds produced in `--simulate` mode verify code and ROC mathematics only. Never treat simulated numbers as measured hardware accuracy or deploy simulated thresholds to a real car.

## 3. Offline Phone Video (6 s vs 20 s Window Comparison)

Record a 20+ second stationary video of a person breathing (e.g., under a blanket) on a tripod-mounted phone with exposure locked, then run:

```bash
python3 kill_test.py --offline-video /path/to/recorded_20s.mp4
```

Without a video file, run the synthetic 6 s vs 20 s window comparison:

```bash
python3 kill_test.py --offline-compare-sim
```

## 4. Webcam or Video File as Camera Source

`vision_evm_core.CameraSource` accepts `source_type="webcam"` (default index `0`) or `source_type="video"` (`video_path="clip.mp4"`), resizing incoming frames to `1640x1232 RGB888` so the exact same Gate 1 empty-template, Gate 2 64-bit dHash + frame-diff cascade, and 1-second safety heartbeat run unchanged on a laptop:

```python
from vision_evm_core import CameraSource

cam = CameraSource(source_type="webcam", webcam_index=0)
cam.start(night_ir_mode=False)
frame = cam.read_frame()
cam.stop()
```

## 5. FastAPI Dashboard in Simulation Mode

Regenerate Python-computed scenario snapshots and start the 5 Hz WebSocket dashboard:

```bash
python3 scripts/generate_sim_snapshots.py
ODC_SIMULATE=1 uvicorn dashboard.server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in a browser to inspect all 5 scenarios (`Driving Nominal`, `Drowsy / Belt Alert`, `Parked EVM Alarm`, `Night-IR 850 nm`, and `Boot-Blind Wake`), toggle between **FFT Spectrum** and **Magnified Heatmap**, and review the **Kill-Test ROC** view.
