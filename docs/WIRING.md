# ODC Phase 2 — Hardware Wiring & Power Latch Specification (Raspberry Pi 5)

> **Architecture Rule (Locked 7 Dec 2026)**: **Raspberry Pi 5 ONLY.** There is **NO ESP32**, **NO Arduino**, **NO Jetson**, and **NO always-on microcontroller**. All wake, power-latch, radar switching, IR illumination, switch sensing, and alarm outputs are wired directly to the Pi 5 and passive/discrete power electronics.

---

## 1. Raspberry Pi 5 40-Pin BCM GPIO Pinout

Matches `power_boot_manager.Pi5GPIOPinMap`:

| Function | Direction | Pi 5 Physical Pin | BCM GPIO | Signal Conditioning / Notes |
| --- | --- | --- | --- | --- |
| **HLK-LD2410C UART TXD** | Output | Pin 8 | GPIO 14 | 3.3V TTL -> LD2410C RX (`256000` baud, 8N1) |
| **HLK-LD2410C UART RXD** | Input | Pin 10 | GPIO 15 | LD2410C TX (3.3V TTL) -> Pi RX (`/dev/ttyAMA0`) |
| **Ignition 12V Sense** | Input | Pin 11 | GPIO 17 | Automotive 12V via optocoupler (PC817) + 10k pull-up to 3.3V |
| **Door-Ajar Sense** | Input | Pin 13 | GPIO 27 | Vehicle dome/door switch via optocoupler + 100 nF RC debounce |
| **P-MOSFET Latch Hold** | Output | Pin 15 | GPIO 22 | Drives NPN gate pull-down transistor to hold high-side P-MOSFET ON; drop LOW after clean shutdown |
| **Radar Switched Rail** | Output | Pin 16 | GPIO 23 | Drives high-side P-MOSFET feeding 5V to LD2410C **only during parked scan** |
| **850 nm IR Enable (DC)** | Output | Pin 18 | GPIO 24 | Digital ON/OFF enable to **constant-current DC** LED driver (**STRICTLY NO PWM**) |
| **Cabin Piezo Buzzer** | Output | Pin 22 | GPIO 25 | Low-side N-MOSFET (2N7002/BS170) driving 5V active buzzer (Stage 2 local warn) |
| **Horn / Hazard Relay** | Output | Pin 32 | GPIO 12 | Opto-isolated automotive 12V relay module (Stage 3/4 exterior alert) |
| **Buckle SW: Driver** | Input | Pin 29 | GPIO 5 | Internal pull-up; buckle microswitch shorts to GND when CLOSED |
| **Buckle SW: Front_Pass** | Input | Pin 31 | GPIO 6 | Internal pull-up; buckle microswitch shorts to GND when CLOSED |
| **Buckle SW: Rear_Left** | Input | Pin 33 | GPIO 13 | Internal pull-up; buckle microswitch shorts to GND when CLOSED |
| **Buckle SW: Rear_Center** | Input | Pin 35 | GPIO 19 | Internal pull-up; buckle microswitch shorts to GND when CLOSED |
| **Buckle SW: Rear_Right** | Input | Pin 37 | GPIO 26 | Internal pull-up; buckle microswitch shorts to GND when CLOSED |
| **Ground Reference** | Power | Pins 6, 9, 14, 20, 30, 34, 39 | GND | Star-grounded to automotive chassis / 5V buck GND |

---

## 2. Arducam IMX219 8MP NoIR Camera (CSI-2)

- Connect via **Raspberry Pi 5 22-pin (0.5 mm pitch) to 15-pin (1.0 mm pitch) FPC camera ribbon** into **CAM/DISP 0** (contacts facing the Ethernet/USB side of the Pi 5 PCB).
- Lens: wide-angle **≥120°** M12 lens, manually focused at ~1.4 m cabin distance (central roof dome mount).
- Software enforces full-sensor 2×2 binned mode **`1640×1232 RGB888`** (`1920×1080` and `640×480` crop the sensor and are rejected in code).
- `/boot/firmware/config.txt`:
  ```ini
  camera_auto_detect=0
  dtoverlay=imx219
  ```

---

## 3. Pi-Only Hardware Power Latch (P-MOSFET + Diode-OR)

```text
  Automotive 12V Battery (Fused 5A + SMBJ18A TVS + Reverse Schottky)
        │
        ├──[ High-Side P-MOSFET (e.g. IRF4905 / Si2301-grade 5A+ P-FET) ]──► 12V-to-5V/5A Buck ──► Pi 5 USB-C / 5V Rail
        │             ▲ Gate pulled UP to 12V via 100kΩ (OFF by default)
        │             │
        │        Gate pulled LOW (ON) by Diode-OR of 3 independent triggers:
        │          1) Ignition 12V (via 1N4148 diode + NPN inverter)
        │          2) Door-Open Wake Pulse (via 1N4148 diode + RC one-shot ~15 s to cover Pi 5 boot)
        │          3) Pi 5 GPIO 22 `pmosfet_latch_hold` (via NPN 2N2222 + 10kΩ base resistor)
```

**Operating sequence:**
1. Vehicle parked & empty: P-MOSFET gate is pulled to 12V → **Pi 5 and LD2410C are fully unpowered** (quiescent draw is only the P-MOSFET leakage + TVS/pull-up microamps).
2. Driver opens door or turns ignition ON: Diode-OR pulls P-MOSFET gate LOW → 5V buck powers Pi 5 → Pi boots fast and asserts **GPIO 22 HIGH** to latch itself ON.
3. On boot, `power_boot_manager.py` reads GPIO 17 (ignition), GPIO 27 (door), and GPIOs 5/6/13/19/26 (5 buckles), compares against `state/last_switches.json`, and raises the `boot_blind` flag if switches changed during boot.
4. When ignition turns OFF and doors close: after the **10 s settle**, Pi asserts **GPIO 23 HIGH** to power the HLK-LD2410C switched rail and runs the **20 s EVM + Radar scan**.
5. If cabin is confirmed clear: Pi drops **GPIO 23 LOW** (radar OFF), saves `state/last_switches.json`, executes `shutdown -h now`, and releases **GPIO 22 LOW** (via `dtoverlay=gpio-poweroff,gpiopin=22,active_low=1`) to cut power cleanly.
6. If any fusion source triggers (Layer 1 OR EVM OR Radar): Pi holds **GPIO 22 HIGH** and advances `alarm_escalation.py` (Stage 1 verify → Stage 2 GPIO 25 buzzer → Stage 3/4 GPIO 12 horn/hazard relay).

---

## 4. HLK-LD2410C 24 GHz Radar Wiring (Switched Rail Only)

- **VCC (5V)**: Fed exclusively from the **GPIO 23 high-side P-MOSFET switched 5V rail** (NEVER wired directly to always-on 5V).
- **GND**: Common Pi 5 GND.
- **TX (3.3V logic)**: Direct to Pi 5 **GPIO 15 (Pin 10, RXD)**.
- **RX (3.3V logic)**: Direct to Pi 5 **GPIO 14 (Pin 8, TXD)**.
- `/boot/firmware/config.txt`:
  ```ini
  enable_uart=1
  dtparam=uart0=on
  ```
- Mount orientation: angled slightly downward from central roof dome toward rear seats and rear footwell so gates `0–4` (`0.0–3.0 m` in `0.75 m` bins) span the entire cabin including front-seatback occluded footwells.

---

## 5. 850 nm IR Illuminator (Constant-Current DC — NO PWM)

- Use an **850 nm IR LED array** driven by a **linear or switching constant-current DC regulator** (e.g., PT4115 / AL8860 in DC-analog mode with its DIM pin held steady HIGH via **GPIO 24** — **NEVER connect a PWM signal**).
- **Why NO PWM**: Even high-frequency PWM aliases with the IMX219 rolling shutter and `30 fps` / `10000 us` exposure lock, injecting periodic luminance ripples into the `0.2–1.0 Hz` respiratory FFT band and degrading EVM SNR.
- Verify on hardware with `kill_test.py` night-IR trials (`empty_chair`, `night_ir`) that the spectral floor in `0.2–1.0 Hz` remains flat with zero narrowband flicker spikes.
