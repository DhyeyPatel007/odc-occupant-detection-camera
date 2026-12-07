/**
 * ODC Phase 1 — Plain Vanilla JS Dashboard Client (Zero Frameworks).
 *
 * Connects to FastAPI WebSocket `/ws/telemetry` at 5 Hz on Raspberry Pi 5.
 * When opened in static browser preview (no live Pi WebSocket running), loads
 * the genuine Python-computed snapshots from `/static/sim_snapshots.json` and
 * ticks the dashboard at 5 Hz while supporting full interactive scenario switching,
 * seat selection, EVM FFT spectrum / heatmap toggle, and Kill-Test ROC inspection.
 */

(function () {
  "use strict";

  const STATE = {
    view: "seat-map",
    evmMode: "spectrum", // "spectrum" | "heatmap"
    selectedSeatId: "Rear_Left",
    scenarioKey: "parked_child_blanket",
    connectedWs: false,
    simBundle: null,
    latestPayload: null,
    rocData: null,
    simTimer: null,
    ws: null,
  };

  const SEAT_POLYGONS_NORM = {
    Driver: [
      [0.08, 0.08],
      [0.46, 0.08],
      [0.48, 0.48],
      [0.06, 0.48],
    ],
    Front_Pass: [
      [0.54, 0.08],
      [0.92, 0.08],
      [0.94, 0.48],
      [0.52, 0.48],
    ],
    Rear_Left: [
      [0.05, 0.56],
      [0.34, 0.56],
      [0.35, 0.94],
      [0.04, 0.94],
    ],
    Rear_Center: [
      [0.35, 0.56],
      [0.65, 0.56],
      [0.65, 0.94],
      [0.35, 0.94],
    ],
    Rear_Right: [
      [0.66, 0.56],
      [0.95, 0.56],
      [0.96, 0.94],
      [0.65, 0.94],
    ],
  };

  function $(id) {
    return document.getElementById(id);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function statusLabelForColor(color, alertState) {
    if (color === "red" || alertState === "critical") return "✖ Critical";
    if (color === "amber" || alertState === "warning") return "▲ Warning";
    return "● Nominal";
  }

  function formatUtcTime(isoStr) {
    if (!isoStr) return "--:--:-- UTC";
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return isoStr;
    return d.toISOString().slice(11, 19) + " UTC";
  }

  // ---------------------------------------------------------------------------
  // Rendering: Telemetry Strip, Alarm Banner, Power Panel, 5-Seat Cabin Map
  // ---------------------------------------------------------------------------
  function renderTelemetry(payload) {
    if (!payload) return;
    STATE.latestPayload = payload;

    const vs = payload.vehicle_state || {};
    const sum = payload.summary || {};
    const seats = payload.seats || [];
    const evm = payload.evm_diagnostics || {};
    const radar = payload.radar_diagnostics || {};

    $("telemetry-timestamp").textContent = formatUtcTime(payload.timestamp);

    // Critical alarm banner
    const banner = $("critical-alarm-banner");
    if (sum.critical_alarm) {
      banner.classList.add("visible");
      const srcList =
        sum.alarm_sources && sum.alarm_sources.length
          ? sum.alarm_sources.join(" · ")
          : "Fusion Alarm Triggered";
      $("alarm-sources-text").textContent = "Fusion sources: " + srcList;
    } else {
      banner.classList.remove("visible");
    }

    // 6-cell telemetry summary strip
    const occCount = sum.total_living_occupants ?? 0;
    const cap = sum.rated_capacity ?? 5;
    $("metric-occupants").textContent = occCount + " / " + cap;
    $("metric-overload").textContent = sum.overload_alert
      ? "▲ Overload alert (> rated capacity)"
      : "Rated capacity nominal";

    $("metric-ignition").textContent = vs.ignition || "OFF";
    $("metric-doors").textContent = vs.doors_closed ? "Doors closed" : "▲ Door open";
    $("metric-mode").textContent = vs.active_mode || "--";
    $("metric-vision-health").textContent = "Vision health: " + (vs.vision_health || "nominal");

    const bootBlindEl = $("metric-boot-blind");
    bootBlindEl.textContent = vs.boot_blind ? "▲ BOOT-BLIND" : "● CLEAR";
    bootBlindEl.style.color = vs.boot_blind ? "var(--status-amber)" : "var(--status-green)";
    $("metric-parked-current").textContent = vs.parked_current_state || "--";

    const ramMb = evm.buffer_ram_mb != null ? evm.buffer_ram_mb.toFixed(2) : "36.13";
    $("metric-evm-ram").textContent = ramMb + " MB";
    if ($("evm-diag-ram-badge")) {
      $("evm-diag-ram-badge").textContent = ramMb + " MB / 65.00 MB RAM";
    }

    const railEl = $("metric-radar-rail");
    railEl.textContent = radar.rail_powered ? "POWERED" : "DEPOWERED";
    railEl.style.color = radar.rail_powered ? "var(--accent-cyan)" : "var(--text-muted)";
    $("metric-radar-excess").textContent = radar.rail_powered
      ? "Max excess: +" + Number(radar.max_excess_energy || 0).toFixed(1)
      : "Rail off (parked scan only)";

    // Power & Boot Reconstruction panel
    $("power-current-state").textContent = vs.parked_current_state || "--";
    $("power-ir-state").textContent = vs.night_ir_mode
      ? "850 nm Constant-Current DC (No PWM) · Buckle HW Only"
      : "Day RGB · Colour Histogram Off at Night";

    const events = vs.boot_reconstructed_events || [];
    const bootUl = $("boot-events-list");
    bootUl.innerHTML = "";
    if (events.length === 0) {
      const li = document.createElement("li");
      li.textContent = "No door or buckle switch transitions missed during Pi boot.";
      bootUl.appendChild(li);
    } else {
      events.forEach(function (ev) {
        const li = document.createElement("li");
        li.textContent = ev;
        bootUl.appendChild(li);
      });
    }

    if (payload.footwell_note) {
      $("footwell-note-text").textContent = payload.footwell_note;
    }

    renderSeatCards(seats, vs.ignition === "ON");
    renderEvmStage(evm, vs.ignition === "ON");
    renderEvmTable(evm);
    renderRadarGates(radar);
  }

  function renderSeatCards(seats, ignitionOn) {
    const frontRow = $("seat-row-front");
    const rearRow = $("seat-row-rear");
    frontRow.innerHTML = "";
    rearRow.innerHTML = "";

    seats.forEach(function (seat) {
      const isFront = seat.seat_id === "Driver" || seat.seat_id === "Front_Pass";
      const btn = document.createElement("button");
      btn.type = "button";
      const color = seat.status_color || "green";
      btn.className =
        "seat-card status-" +
        color +
        (STATE.selectedSeatId === seat.seat_id ? " selected" : "");
      btn.setAttribute(
        "aria-label",
        "Inspect " + seat.seat_id + " seat (" + seat.occupant_class + ", " + seat.alert_state + ")"
      );

      const beltWarn =
        seat.occupied &&
        seat.occupant_class !== "object" &&
        (seat.belt_buckle_hw === "open" || seat.belt_routing_vision === "unrouted");
      const postureWarn =
        seat.posture === "drowsy" ||
        seat.posture === "slouched" ||
        seat.posture === "out_of_position";

      const evmText = ignitionOn
        ? "Locked out (Ign ON)"
        : seat.evm_snr != null
        ? Number(seat.evm_respiration_bpm || 0).toFixed(1) +
          " BPM · SNR " +
          Number(seat.evm_snr).toFixed(2)
        : "Pending";

      const occText = seat.occupied
        ? seat.occupant_class.replace("_", " ") +
          " · " +
          Math.round((seat.confidence || 0) * 100) +
          "%"
        : "Empty";

      btn.innerHTML =
        '<div class="seat-top">' +
        '<span class="seat-name">' +
        escapeHtml(seat.seat_id.replace("_", " ")) +
        "</span>" +
        '<span class="status-text ' +
        color +
        ' mono">' +
        statusLabelForColor(color, seat.alert_state) +
        "</span>" +
        "</div>" +
        '<div class="seat-occupant mono">' +
        escapeHtml(occText) +
        "</div>" +
        '<div class="seat-kv-grid mono">' +
        '<div><span class="kv-label">Buckle HW</span><span class="kv-val ' +
        (beltWarn ? "warn" : "") +
        '">' +
        escapeHtml(seat.belt_buckle_hw) +
        "</span></div>" +
        '<div><span class="kv-label">Belt Vision</span><span class="kv-val ' +
        (beltWarn ? "warn" : "") +
        '">' +
        escapeHtml(seat.belt_routing_vision) +
        "</span></div>" +
        '<div><span class="kv-label">Posture</span><span class="kv-val ' +
        (postureWarn ? "warn" : "") +
        '">' +
        escapeHtml(seat.posture) +
        "</span></div>" +
        '<div><span class="kv-label">EVM Resp</span><span class="kv-val ' +
        (color === "red" ? "crit" : "") +
        '">' +
        escapeHtml(evmText) +
        "</span></div>" +
        "</div>";

      btn.addEventListener("click", function () {
        STATE.selectedSeatId = seat.seat_id;
        if (STATE.latestPayload) {
          renderTelemetry(STATE.latestPayload);
        }
      });

      if (isFront) {
        frontRow.appendChild(btn);
      } else {
        rearRow.appendChild(btn);
      }
    });
  }

  // ---------------------------------------------------------------------------
  // Canvas Drawing: EVM FFT Spectrum & Magnified Motion Heatmap
  // ---------------------------------------------------------------------------
  function renderEvmStage(evm, ignitionOn) {
    const canvas = $("evm-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const legendEl = $("heatmap-legend");
    if (STATE.evmMode === "heatmap") {
      $("evm-panel-title").textContent = "EVM Magnified Motion Heatmap";
      $("evm-panel-subtitle").textContent =
        "3-level Gaussian pyramid (205×154 → 41×31) · 0.2–1.0 Hz bandpass RMS × 20";
      legendEl.style.display = "flex";
      drawHeatmap(ctx, w, h, evm, ignitionOn);
    } else {
      $("evm-panel-title").textContent = "EVM Respiration FFT Spectrum";
      $("evm-panel-subtitle").textContent =
        "Seat: " +
        STATE.selectedSeatId +
        " · 0.2–1.0 Hz Butterworth · Hann window · 20 s (600 frames)";
      legendEl.style.display = "none";
      drawSpectrum(ctx, w, h, evm, ignitionOn);
    }
  }

  function drawSpectrum(ctx, w, h, evm, ignitionOn) {
    const padL = 52;
    const padR = 20;
    const padT = 20;
    const padB = 36;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    ctx.fillStyle = "#080b12";
    ctx.fillRect(0, 0, w, h);

    const spectra = evm.per_seat_spectra || {};
    const seatSpec = spectra[STATE.selectedSeatId];
    const thr = evm.calibrated_snr_threshold;

    $("evm-threshold-label").textContent =
      thr != null
        ? "Sim SNR Thr: " + Number(thr).toFixed(2) + " (TODO: calibrate on Pi)"
        : "Threshold: uncalibrated placeholder";

    if (ignitionOn || !evm.active || !seatSpec || !seatSpec.freqs_hz || !seatSpec.freqs_hz.length) {
      ctx.strokeStyle = "#1e2a3f";
      ctx.strokeRect(padL, padT, plotW, plotH);
      ctx.fillStyle = "#94a3b8";
      ctx.font = '500 13px "IBM Plex Mono", monospace';
      ctx.textAlign = "center";
      ctx.fillText(
        ignitionOn
          ? "EVM DISABLED — IGNITION ON (ENGINE VIBRATION LOCKOUT)"
          : "AWAITING 10 s SETTLE + 20 s PARKED ACQUISITION WINDOW",
        padL + plotW / 2,
        padT + plotH / 2
      );
      $("evm-readout-primary").textContent = ignitionOn
        ? "EVM locked out while driving"
        : "EVM idle";
      return;
    }

    const freqs = seatSpec.freqs_hz;
    const mags = seatSpec.magnitudes;
    const maxF = 2.0;
    const maxM = Math.max(0.05, ...mags) * 1.18;

    // Respiratory passband [0.2, 1.0] Hz shaded zone
    const xLow = padL + (0.2 / maxF) * plotW;
    const xHigh = padL + (1.0 / maxF) * plotW;
    ctx.fillStyle = "rgba(6, 182, 212, 0.08)";
    ctx.fillRect(xLow, padT, xHigh - xLow, plotH);

    // Gridlines
    ctx.strokeStyle = "#1e2a3f";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = padT + (i / 4) * plotH;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
    }
    [0.0, 0.2, 0.5, 1.0, 1.5, 2.0].forEach(function (f) {
      const x = padL + (f / maxF) * plotW;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();
      ctx.fillStyle = "#64748b";
      ctx.font = '400 11px "IBM Plex Mono", monospace';
      ctx.textAlign = "center";
      ctx.fillText(f.toFixed(1) + " Hz", x, h - 14);
    });

    // Noise floor horizontal dashed line
    const nfY = padT + plotH - (seatSpec.noise_floor / maxM) * plotH;
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#f59e0b";
    ctx.beginPath();
    ctx.moveTo(padL, nfY);
    ctx.lineTo(padL + plotW, nfY);
    ctx.stroke();
    ctx.restore();

    // Magnitude curve
    ctx.strokeStyle = seatSpec.exceeds_threshold ? "#ef4444" : "#06b6d4";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < freqs.length; i++) {
      const x = padL + (freqs[i] / maxF) * plotW;
      const y = padT + plotH - (mags[i] / maxM) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Peak marker
    const px = padL + (seatSpec.peak_freq_hz / maxF) * plotW;
    const peakMag = mags.reduce(function (best, val, idx) {
      return freqs[idx] >= 0.2 && freqs[idx] <= 1.0 && val > best ? val : best;
    }, 0);
    const py = padT + plotH - (peakMag / maxM) * plotH;
    ctx.fillStyle = seatSpec.exceeds_threshold ? "#ef4444" : "#06b6d4";
    ctx.beginPath();
    ctx.arc(px, py, 4.5, 0, Math.PI * 2);
    ctx.fill();

    // Label band (top-right inside passband) & peak cleanly without overlap
    ctx.fillStyle = "#94a3b8";
    ctx.font = '500 10.5px "IBM Plex Mono", monospace';
    ctx.textAlign = "right";
    ctx.fillText("0.2–1.0 Hz Resp Band", xHigh - 6, padT + 14);

    ctx.fillStyle = "#f1f5f9";
    ctx.textAlign = "left";
    ctx.fillText(
      seatSpec.peak_freq_hz.toFixed(2) + " Hz (" + seatSpec.bpm.toFixed(1) + " BPM)",
      Math.min(px + 8, padL + plotW - 140),
      Math.max(py - 6, padT + 30)
    );

    // Subtle Y-axis label
    ctx.save();
    ctx.translate(14, padT + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = "#64748b";
    ctx.font = '400 10.5px "IBM Plex Mono", monospace';
    ctx.textAlign = "center";
    ctx.fillText("FFT Magnitude", 0, 0);
    ctx.restore();

    $("evm-readout-primary").textContent =
      "Peak: " +
      seatSpec.peak_freq_hz.toFixed(2) +
      " Hz (" +
      seatSpec.bpm.toFixed(1) +
      " BPM) · SNR: " +
      seatSpec.snr.toFixed(2);
  }

  function heatColor(v) {
    const t = Math.max(0, Math.min(1, v));
    if (t < 0.25) {
      const k = t / 0.25;
      return "rgb(" + Math.round(11 + 3 * k) + "," + Math.round(19 + 97 * k) + "," + Math.round(43 + 101 * k) + ")";
    }
    if (t < 0.55) {
      const k = (t - 0.25) / 0.3;
      return "rgb(" + Math.round(14 - 8 * k) + "," + Math.round(116 + 66 * k) + "," + Math.round(144 + 68 * k) + ")";
    }
    if (t < 0.8) {
      const k = (t - 0.55) / 0.25;
      return "rgb(" + Math.round(6 + 239 * k) + "," + Math.round(182 - 24 * k) + "," + Math.round(212 - 201 * k) + ")";
    }
    const k = (t - 0.8) / 0.2;
    return "rgb(" + Math.round(245 - 6 * k) + "," + Math.round(158 - 90 * k) + "," + Math.round(11 + 57 * k) + ")";
  }

  function drawHeatmap(ctx, w, h, evm, ignitionOn) {
    ctx.fillStyle = "#080b12";
    ctx.fillRect(0, 0, w, h);

    const hm = evm.heatmap || {};
    const values = hm.values || [];
    if (ignitionOn || !evm.active || !values.length) {
      ctx.strokeStyle = "#1e2a3f";
      ctx.strokeRect(16, 16, w - 32, h - 32);
      ctx.fillStyle = "#94a3b8";
      ctx.font = '500 13px "IBM Plex Mono", monospace';
      ctx.textAlign = "center";
      ctx.fillText(
        "HEATMAP AVAILABLE ONLY DURING PARKED IGNITION-OFF EVM SCAN",
        w / 2,
        h / 2
      );
      $("evm-readout-primary").textContent = "Magnified heatmap inactive";
      return;
    }

    const rows = values.length;
    const cols = values[0].length;
    const cellW = w / cols;
    const cellH = h / rows;

    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        ctx.fillStyle = heatColor(values[y][x]);
        ctx.fillRect(x * cellW, y * cellH, Math.ceil(cellW) - 0.5, Math.ceil(cellH) - 0.5);
      }
    }

    // Overlay normalized seat polygons
    Object.keys(SEAT_POLYGONS_NORM).forEach(function (sid) {
      const poly = SEAT_POLYGONS_NORM[sid];
      ctx.strokeStyle = sid === STATE.selectedSeatId ? "#ffffff" : "rgba(241, 245, 249, 0.45)";
      ctx.lineWidth = sid === STATE.selectedSeatId ? 2 : 1;
      ctx.beginPath();
      poly.forEach(function (pt, idx) {
        const px = pt[0] * w;
        const py = pt[1] * h;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.stroke();

      ctx.fillStyle = "rgba(241, 245, 249, 0.9)";
      ctx.font = '600 11px "IBM Plex Mono", monospace';
      ctx.textAlign = "left";
      ctx.fillText(sid, poly[0][0] * w + 6, poly[0][1] * h + 16);
    });

    $("evm-readout-primary").textContent =
      "Spatial Grid: " + cols + "×" + rows + " · Bandpass RMS × 20";
  }

  function renderEvmTable(evm) {
    const tbody = $("evm-seat-table-body");
    if (!tbody) return;
    const spectra = evm.per_seat_spectra || {};
    tbody.innerHTML = "";
    Object.keys(spectra).forEach(function (sid) {
      const s = spectra[sid];
      const tr = document.createElement("tr");
      const statusText = !evm.active
        ? "Locked out (Ign ON)"
        : s.exceeds_threshold
        ? "✖ Exceeds Threshold"
        : "● Below Threshold";
      tr.innerHTML =
        "<td>" +
        escapeHtml(sid) +
        "</td>" +
        "<td>" +
        (evm.active ? Number(s.peak_freq_hz).toFixed(3) : "--") +
        "</td>" +
        "<td>" +
        (evm.active ? Number(s.bpm).toFixed(1) : "--") +
        "</td>" +
        "<td>" +
        (evm.active ? Number(s.snr).toFixed(3) : "--") +
        "</td>" +
        "<td>" +
        (evm.active ? Number(s.noise_floor).toFixed(5) : "--") +
        "</td>" +
        '<td class="' +
        (evm.active && s.exceeds_threshold ? "verdict-fp" : "verdict-tp") +
        '">' +
        statusText +
        "</td>";
      tbody.appendChild(tr);
    });
  }

  // ---------------------------------------------------------------------------
  // Radar Gate Energy Bars (0-3 m in 0.75 m bins)
  // ---------------------------------------------------------------------------
  function renderRadarGates(radar) {
    const grid = $("radar-gates-grid");
    if (!grid) return;
    const dists = radar.gate_distances_m || [0.75, 1.5, 2.25, 3.0, 3.75];
    const energies = radar.gate_energies || [0, 0, 0, 0, 0];
    const baselines = radar.baseline_energies || [0, 0, 0, 0, 0];
    const triggered = radar.triggered_gates || [];

    const statusEl = $("radar-status-text");
    if (!radar.rail_powered) {
      statusEl.textContent = "● Rail Off";
      statusEl.className = "status-text mono";
      statusEl.style.color = "var(--text-muted)";
    } else if (radar.exceeds_baseline) {
      statusEl.textContent = "✖ Stationary Energy Alert";
      statusEl.className = "status-text red mono";
      statusEl.style.color = "";
    } else {
      statusEl.textContent = "● Clear";
      statusEl.className = "status-text green mono";
      statusEl.style.color = "";
    }

    grid.innerHTML = "";
    dists.forEach(function (d, idx) {
      const e = Number(energies[idx] || 0);
      const b = Number(baselines[idx] || 0);
      const isTrig = triggered.indexOf(idx) >= 0;

      const col = document.createElement("div");
      col.className = "gate-col mono";
      col.innerHTML =
        '<div class="gate-bar-track">' +
        '<div class="gate-bar-fill ' +
        (isTrig ? "triggered" : "") +
        '" style="height:' +
        Math.min(100, Math.max(0, e)) +
        '%"></div>' +
        '<div class="gate-baseline-line" style="bottom:' +
        Math.min(100, Math.max(0, b)) +
        '%" title="Empty baseline: ' +
        b.toFixed(1) +
        '"></div>' +
        "</div>" +
        '<div class="gate-energy">' +
        Math.round(e) +
        "</div>" +
        '<div class="gate-dist">G' +
        idx +
        " · " +
        d.toFixed(2) +
        "m</div>";
      grid.appendChild(col);
    });
  }

  // ---------------------------------------------------------------------------
  // Kill-Test ROC Curve & 6 s vs 20 s Comparison Rendering
  // ---------------------------------------------------------------------------
  function renderKillTestRoc(rocData) {
    if (!rocData) return;
    STATE.rocData = rocData;
    const sum = rocData.summary || {};
    const pts = rocData.roc_points || [];
    const trials = rocData.trials || [];
    const comp = rocData.window_comparison_6s_vs_20s;

    $("roc-auc-label").textContent = "AUC " + Number(sum.auc || 0).toFixed(4);
    $("roc-subtitle").textContent =
      "Target: Recall ≥ 90% and FPR ≤ 5% · Source: " + (sum.source_mode || "simulation");
    $("roc-threshold-readout").textContent =
      "Derived SNR Threshold: " +
      (sum.calibrated_snr_threshold != null ? sum.calibrated_snr_threshold : "NONE");
    $("roc-op-point").textContent =
      "Recall: " +
      (sum.operating_recall != null ? (sum.operating_recall * 100).toFixed(1) + "%" : "--") +
      " · FPR: " +
      (sum.operating_fpr != null ? (sum.operating_fpr * 100).toFixed(1) + "%" : "--");

    drawRocCanvas(pts, sum);

    // 6 s vs 20 s table
    const winBody = $("win-compare-tbody");
    winBody.innerHTML = "";
    if (comp) {
      const w6 = comp.window_6s;
      const w20 = comp.window_20s;
      winBody.innerHTML =
        "<tr><td>6.0 s (3 sub-windows)</td><td>" +
        w6.freq_resolution_hz.toFixed(4) +
        " Hz</td><td>" +
        w6.bpm_resolution.toFixed(1) +
        " BPM</td><td>Spread ±" +
        w6.bpm_spread_across_subwindows.toFixed(1) +
        " BPM</td><td>" +
        w6.mean_snr.toFixed(2) +
        "</td></tr>" +
        "<tr><td><strong>20.0 s (Locked Phase 1)</strong></td><td><strong>" +
        w20.freq_resolution_hz.toFixed(4) +
        " Hz</strong></td><td><strong>" +
        w20.bpm_resolution.toFixed(1) +
        " BPM</strong></td><td><strong>" +
        w20.bpm.toFixed(1) +
        " BPM</strong></td><td><strong>" +
        w20.snr.toFixed(2) +
        "</strong></td></tr>";
    }

    // 24-trial log table
    const trBody = $("kill-test-trials-tbody");
    trBody.innerHTML = "";
    trials.forEach(function (t) {
      const tr = document.createElement("tr");
      const vClass = "verdict-" + String(t.verdict || "").toLowerCase();
      tr.innerHTML =
        "<td>" +
        t.trial_id +
        "</td>" +
        "<td>" +
        escapeHtml(t.condition) +
        "</td>" +
        "<td>" +
        escapeHtml(t.lighting) +
        "</td>" +
        "<td>" +
        Number(t.evm_snr).toFixed(2) +
        "</td>" +
        "<td>" +
        Number(t.evm_bpm).toFixed(1) +
        "</td>" +
        "<td>" +
        Number(t.radar_stationary_energy).toFixed(0) +
        "</td>" +
        '<td class="' +
        vClass +
        '">' +
        escapeHtml(t.verdict) +
        "</td>";
      trBody.appendChild(tr);
    });
  }

  function drawRocCanvas(pts, sum) {
    const canvas = $("roc-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const padL = 54;
    const padR = 24;
    const padT = 20;
    const padB = 42;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    ctx.fillStyle = "#080b12";
    ctx.fillRect(0, 0, w, h);

    // Feasible target box (FPR <= 0.05, Recall >= 0.90)
    ctx.fillStyle = "rgba(16, 185, 129, 0.16)";
    ctx.fillRect(padL, padT, 0.05 * plotW, 0.1 * plotH);
    ctx.strokeStyle = "rgba(16, 185, 129, 0.7)";
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, 0.05 * plotW, 0.1 * plotH);

    // Axes grid
    ctx.strokeStyle = "#1e2a3f";
    for (let i = 0; i <= 5; i++) {
      const f = i * 0.2;
      const x = padL + f * plotW;
      const y = padT + (1 - f) * plotH;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();

      ctx.fillStyle = "#64748b";
      ctx.font = '400 11px "IBM Plex Mono", monospace';
      ctx.textAlign = "center";
      ctx.fillText((f * 100).toFixed(0) + "%", x, h - 18);
      ctx.textAlign = "right";
      ctx.fillText((f * 100).toFixed(0) + "%", padL - 8, y + 4);
    }

    // Diagonal random reference line
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#334155";
    ctx.beginPath();
    ctx.moveTo(padL, padT + plotH);
    ctx.lineTo(padL + plotW, padT);
    ctx.stroke();
    ctx.restore();

    // ROC step/polyline sorted by FPR ascending
    const sorted = pts.slice().sort(function (a, b) {
      return a.fpr - b.fpr || a.tpr_recall - b.tpr_recall;
    });
    ctx.strokeStyle = "#06b6d4";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    sorted.forEach(function (p, i) {
      const x = padL + p.fpr * plotW;
      const y = padT + (1 - p.tpr_recall) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Operating point marker
    if (sum.operating_fpr != null && sum.operating_recall != null) {
      const ox = padL + sum.operating_fpr * plotW;
      const oy = padT + (1 - sum.operating_recall) * plotH;
      ctx.fillStyle = "#10b981";
      ctx.beginPath();
      ctx.arc(ox, oy, 5.5, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.fillStyle = "#94a3b8";
    ctx.font = '500 11px "IBM Plex Mono", monospace';
    ctx.textAlign = "center";
    ctx.fillText("False Positive Rate (FPR)", padL + plotW / 2, h - 4);

    ctx.save();
    ctx.translate(14, padT + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = "#94a3b8";
    ctx.font = '500 11px "IBM Plex Mono", monospace';
    ctx.textAlign = "center";
    ctx.fillText("True Positive Rate (Recall)", 0, 0);
    ctx.restore();
  }

  // ---------------------------------------------------------------------------
  // Navigation, Controls & Transport (FastAPI WebSocket + Static Sim Fallback)
  // ---------------------------------------------------------------------------
  function setActiveView(viewId) {
    STATE.view = viewId;
    document.querySelectorAll(".view-section").forEach(function (sec) {
      sec.classList.toggle("active", sec.id === "view-" + viewId);
    });
    document.querySelectorAll(".nav-link").forEach(function (btn) {
      const isAct = btn.getAttribute("data-view") === viewId;
      btn.classList.toggle("active", isAct);
      btn.setAttribute("aria-pressed", isAct ? "true" : "false");
    });
    if (viewId === "kill-test" && STATE.rocData) {
      renderKillTestRoc(STATE.rocData);
    }
  }

  function setScenario(key) {
    STATE.scenarioKey = key;
    document.querySelectorAll(".scenario-btn").forEach(function (btn) {
      btn.classList.toggle("active", btn.getAttribute("data-scenario") === key);
    });

    if (STATE.connectedWs) {
      fetch("/api/scenario/" + encodeURIComponent(key), { method: "POST" }).catch(function () {});
    } else if (STATE.simBundle && STATE.simBundle.scenarios && STATE.simBundle.scenarios[key]) {
      const snap = JSON.parse(JSON.stringify(STATE.simBundle.scenarios[key]));
      snap.timestamp = new Date().toISOString();
      renderTelemetry(snap);
    }
  }

  function startStaticSimulationLoop() {
    if (STATE.simTimer) clearInterval(STATE.simTimer);
    $("stream-mode-label").textContent = "Python Sim Preview (No Pi Hardware)";

    fetch("/static/sim_snapshots.json")
      .then(function (r) {
        return r.json();
      })
      .then(function (bundle) {
        STATE.simBundle = bundle;
        if (bundle.kill_test_roc) {
          renderKillTestRoc(bundle.kill_test_roc);
        }
        setScenario(STATE.scenarioKey);
        STATE.simTimer = setInterval(function () {
          if (STATE.connectedWs || !STATE.simBundle) return;
          const base = STATE.simBundle.scenarios[STATE.scenarioKey];
          if (!base) return;
          const tick = JSON.parse(JSON.stringify(base));
          tick.timestamp = new Date().toISOString();
          renderTelemetry(tick);
        }, 200); // 5 Hz update cadence
      })
      .catch(function (err) {
        $("stream-mode-label").textContent = "Preview data error: " + err.message;
      });
  }

  function connectWebSocketOrFallback() {
    // Only attempt FastAPI WebSocket if backend endpoint responds; otherwise use static preview cleanly
    fetch("/api/state")
      .then(function (res) {
        if (!res.ok) throw new Error("No FastAPI backend");
        return res.json();
      })
      .then(function (initialPayload) {
        renderTelemetry(initialPayload);
        const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
        const ws = new WebSocket(proto + "//" + window.location.host + "/ws/telemetry");
        STATE.ws = ws;
        ws.onopen = function () {
          STATE.connectedWs = true;
          $("stream-mode-label").textContent = "Live Pi FastAPI WebSocket";
        };
        ws.onmessage = function (ev) {
          try {
            renderTelemetry(JSON.parse(ev.data));
          } catch (_e) {}
        };
        ws.onerror = function () {
          STATE.connectedWs = false;
          startStaticSimulationLoop();
        };
        ws.onclose = function () {
          STATE.connectedWs = false;
        };

        fetch("/api/kill-test/roc")
          .then(function (r) {
            return r.ok ? r.json() : null;
          })
          .then(function (roc) {
            if (roc) renderKillTestRoc(roc);
          })
          .catch(function () {});
      })
      .catch(function () {
        startStaticSimulationLoop();
      });
  }

  function bindEvents() {
    document.querySelectorAll(".nav-link").forEach(function (btn) {
      btn.addEventListener("click", function () {
        setActiveView(btn.getAttribute("data-view"));
      });
    });

    document.querySelectorAll(".scenario-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        setScenario(btn.getAttribute("data-scenario"));
      });
    });

    $("btn-parked-scan").addEventListener("click", function () {
      setActiveView("seat-map");
      STATE.selectedSeatId = "Rear_Left";
      setScenario("parked_child_blanket");
    });

    $("btn-mode-spectrum").addEventListener("click", function () {
      STATE.evmMode = "spectrum";
      $("btn-mode-spectrum").classList.add("active");
      $("btn-mode-spectrum").setAttribute("aria-pressed", "true");
      $("btn-mode-heatmap").classList.remove("active");
      $("btn-mode-heatmap").setAttribute("aria-pressed", "false");
      if (STATE.latestPayload) renderTelemetry(STATE.latestPayload);
    });

    $("btn-mode-heatmap").addEventListener("click", function () {
      STATE.evmMode = "heatmap";
      $("btn-mode-heatmap").classList.add("active");
      $("btn-mode-heatmap").setAttribute("aria-pressed", "true");
      $("btn-mode-spectrum").classList.remove("active");
      $("btn-mode-spectrum").setAttribute("aria-pressed", "false");
      if (STATE.latestPayload) renderTelemetry(STATE.latestPayload);
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    bindEvents();
    connectWebSocketOrFallback();
  });
})();
