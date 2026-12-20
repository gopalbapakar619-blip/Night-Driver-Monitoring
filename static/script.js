/* ==========================================================================
   static/script.js — Live Dashboard Controller, Web Audio API Alarm System,
   Voice Warning, Virtual Red LED, Calibration & Settings Controller
   ========================================================================== */

(function () {
  'use strict';

  const GAUGE_CIRCUMFERENCE = 2 * Math.PI * 68; // ~427.26
  const POLL_MS = 220;

  let chartsManager = null;
  let pollTimer = null;
  let currentMeshEnabled = true;
  let lastConfig = null;
  let settingsSyncedOnce = false;

  // ------------------------------------------------------------------------
  // Web Audio API Warning Beep Engine + Optional SpeechSynthesis Voice Alert
  // ------------------------------------------------------------------------
  class AlarmAudioEngine {
    constructor() {
      this.ctx = null;
      this.volume = 0.75;
      this.voiceEnabled = true;
      this.intervalId = null;
      this.activeLevel = 0;
      this.isTesting = false;
      this.lastVoiceAt = 0;
    }

    ensureContext() {
      if (!this.ctx) {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (AudioCtx) {
          this.ctx = new AudioCtx();
        }
      }
      if (this.ctx && this.ctx.state === 'suspended') {
        this.ctx.resume().catch(() => {});
      }
    }

    setVolume(pct) {
      this.volume = Math.max(0, Math.min(1, Number(pct) / 100));
    }

    setVoiceEnabled(enabled) {
      this.voiceEnabled = Boolean(enabled);
    }

    _beep(freq, durationMs, type = 'square') {
      this.ensureContext();
      if (!this.ctx || this.volume <= 0.001) return;
      const now = this.ctx.currentTime;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();

      osc.type = type;
      osc.frequency.setValueAtTime(freq, now);

      const peak = Math.min(0.45, this.volume * 0.42);
      gain.gain.setValueAtTime(0.001, now);
      gain.gain.exponentialRampToValueAtTime(peak, now + 0.015);
      gain.gain.setValueAtTime(peak, now + durationMs / 1000 - 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, now + durationMs / 1000);

      osc.connect(gain);
      gain.connect(this.ctx.destination);
      osc.start(now);
      osc.stop(now + durationMs / 1000 + 0.02);
    }

    _speak(text, minIntervalMs = 7000) {
      if (!this.voiceEnabled || !('speechSynthesis' in window)) return;
      const now = Date.now();
      if (now - this.lastVoiceAt < minIntervalMs) return;
      this.lastVoiceAt = now;
      try {
        window.speechSynthesis.cancel();
        const utter = new SpeechSynthesisUtterance(text);
        utter.rate = 1.02;
        utter.pitch = 1.0;
        utter.volume = Math.max(0.2, this.volume);
        window.speechSynthesis.speak(utter);
      } catch (_) {}
    }

    syncAlarmLevel(level, yawnFatigueAlert) {
      if (this.isTesting) return;

      // Yawn fatigue reminder (voice only, non-continuous)
      if (level < 2 && yawnFatigueAlert) {
        this._speak('Please take a break. Repeated yawning detected.', 15000);
      }

      if (level === this.activeLevel) return;
      this.stopLoop();
      this.activeLevel = level;

      if (level === 2) {
        // Red Warning (2s): continuous pulsing beep
        const pulse = () => this._beep(1180, 180, 'sawtooth');
        pulse();
        this.intervalId = setInterval(pulse, 340);
        this._speak('Please wake up and take a break.', 6500);
      } else if (level >= 3) {
        // Emergency Warning (3s): rapid higher-urgency dual-tone alarm
        let flip = false;
        const pulse = () => {
          flip = !flip;
          this._beep(flip ? 1760 : 1320, 130, 'sawtooth');
        };
        pulse();
        this.intervalId = setInterval(pulse, 175);
        this._speak('Emergency! Please wake up and take a break immediately.', 5000);
      } else {
        // Immediately stop voice/audio when eyes reopen
        if ('speechSynthesis' in window) {
          try { window.speechSynthesis.cancel(); } catch (_) {}
        }
      }
    }

    stopLoop() {
      if (this.intervalId !== null) {
        clearInterval(this.intervalId);
        this.intervalId = null;
      }
    }

    testAlarm(onDone) {
      this.ensureContext();
      this.stopLoop();
      this.isTesting = true;
      const led = document.getElementById('virtualLed');
      const ledLabel = document.getElementById('ledLabel');
      if (led) led.className = 'led-dome on-danger';
      if (ledLabel) ledLabel.textContent = 'Warning LED: TEST ACTIVE';
      document.body.classList.add('alarm-flash');

      this._beep(1250, 180, 'sawtooth');
      setTimeout(() => this._beep(1650, 180, 'sawtooth'), 260);
      setTimeout(() => this._beep(1250, 220, 'sawtooth'), 520);
      this._speak('Please wake up and take a break.', 0);

      setTimeout(() => {
        this.isTesting = false;
        this.activeLevel = 0;
        document.body.classList.remove('alarm-flash');
        if (led) led.className = 'led-dome';
        if (ledLabel) ledLabel.textContent = 'Warning LED: OFF';
        if (onDone) onDone();
      }, 1500);
    }
  }

  const audioEngine = new AlarmAudioEngine();

  // ------------------------------------------------------------------------
  // Utilities
  // ------------------------------------------------------------------------
  function toast(message, kind = 'ok') {
    const stack = document.getElementById('toastStack');
    if (!stack) return;
    const el = document.createElement('div');
    el.className = `toast ${kind}`;
    el.textContent = message;
    stack.appendChild(el);
    setTimeout(() => {
      el.style.opacity = '0';
      el.style.transition = 'opacity 250ms ease';
      setTimeout(() => el.remove(), 260);
    }, 3400);
  }

  function formatDuration(sec) {
    const total = Math.max(0, Math.floor(sec || 0));
    const hrs = Math.floor(total / 3600);
    const mins = Math.floor((total % 3600) / 60);
    const secs = total % 60;
    const pad = (n) => String(n).padStart(2, '0');
    return hrs > 0 ? `${pad(hrs)}:${pad(mins)}:${pad(secs)}` : `${pad(mins)}:${pad(secs)}`;
  }

  function updateClock() {
    const el = document.getElementById('liveClock');
    if (!el) return;
    const now = new Date();
    el.textContent = now.toLocaleString(undefined, {
      weekday: 'short',
      month: 'short',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
  }

  async function postJson(url, payload = {}) {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({}));
    return { ok: res.ok, status: res.status, data };
  }

  // ------------------------------------------------------------------------
  // UI Rendering
  // ------------------------------------------------------------------------
  function renderStatus(d) {
    if (!d) return;
    lastConfig = d.config || lastConfig;

    // Top-bar buttons & running state
    const btnStart = document.getElementById('btnStart');
    const btnStop = document.getElementById('btnStop');
    if (btnStart) btnStart.disabled = Boolean(d.is_running);
    if (btnStop) btnStop.disabled = !d.is_running;

    // Mesh toggle state
    currentMeshEnabled = Boolean(d.show_mesh);
    const btnMesh = document.getElementById('btnToggleMesh');
    const meshLabel = document.getElementById('meshStatusLabel');
    if (btnMesh) {
      btnMesh.textContent = `Face Mesh: ${currentMeshEnabled ? 'ON' : 'OFF'}`;
      btnMesh.classList.toggle('btn-active', currentMeshEnabled);
    }
    if (meshLabel) meshLabel.textContent = `Mesh: ${currentMeshEnabled ? 'Enabled' : 'Disabled'}`;

    // Night mode segmented buttons
    const nmSetting = d.night_mode_setting || 'auto';
    document.querySelectorAll('[data-night-mode]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.nightMode === nmSetting);
    });
    const nightChip = document.getElementById('nightChip');
    if (nightChip) {
      nightChip.style.display = d.night_mode_active ? 'inline-flex' : 'none';
    }
    const nightStatusText = document.getElementById('nightStatusText');
    if (nightStatusText) {
      nightStatusText.textContent = `Night: ${nmSetting.toUpperCase()} (${d.night_mode_active ? 'ON' : 'OFF'})`;
    }

    // System status chip
    const chip = document.getElementById('systemStatusChip');
    const chipText = document.getElementById('systemStatusText');
    if (chip && chipText) {
      if (!d.is_running) {
        chip.className = 'status-chip';
        chipText.textContent = d.camera_error ? 'CAMERA ERROR' : 'STANDBY';
      } else if (d.alert_level >= 2) {
        chip.className = 'status-chip danger';
        chipText.textContent = d.status_label;
      } else if (d.alert_level === 1 || !d.face_detected || d.looking_away) {
        chip.className = 'status-chip caution';
        chipText.textContent = d.status_label;
      } else {
        chip.className = 'status-chip safe';
        chipText.textContent = `LIVE • ${d.status_label}`;
      }
    }

    // Alert Banner
    const banner = document.getElementById('alertBanner');
    const bannerTitle = document.getElementById('alertBannerTitle');
    const bannerSub = document.getElementById('alertBannerSub');
    const bannerDur = document.getElementById('alertBannerDuration');
    const showBanner = Boolean(d.is_running && d.primary_message);
    if (banner) {
      banner.classList.toggle('visible', showBanner);
      banner.classList.toggle('level-danger', showBanner && d.alert_level >= 2);
      banner.classList.toggle('level-caution', showBanner && d.alert_level < 2);
      if (bannerTitle) bannerTitle.textContent = d.primary_message || '';
      if (bannerSub) bannerSub.textContent = d.secondary_message || '';
      if (bannerDur) {
        bannerDur.textContent = d.current_closure_ms > 0
          ? `${(d.current_closure_ms / 1000).toFixed(1)}s`
          : (d.is_yawning ? 'YAWN' : (d.looking_away ? 'AWAY' : 'NO FACE'));
      }
    }

    // Audio & Virtual Red LED
    if (!audioEngine.isTesting) {
      const effectiveLevel = d.is_running ? (d.alert_level || 0) : 0;
      audioEngine.syncAlarmLevel(effectiveLevel, d.is_running && d.yawn_fatigue_alert);

      const led = document.getElementById('virtualLed');
      const ledLabel = document.getElementById('ledLabel');
      if (led && ledLabel) {
        if (effectiveLevel >= 2) {
          led.className = 'led-dome on-danger';
          ledLabel.textContent = effectiveLevel >= 3 ? 'Warning LED: EMERGENCY' : 'Warning LED: ALARM ON';
        } else if (effectiveLevel === 1) {
          led.className = 'led-dome on-caution';
          ledLabel.textContent = 'Warning LED: CAUTION';
        } else {
          led.className = 'led-dome';
          ledLabel.textContent = 'Warning LED: OFF';
        }
      }
      document.body.classList.toggle('alarm-flash', effectiveLevel >= 2);
    }

    // Arduino status
    if (d.arduino) {
      const ardEl = document.getElementById('arduinoLabel');
      if (ardEl) ardEl.textContent = `Arduino: ${d.arduino.status}`;
    }

    // Left panel video metadata strip
    document.getElementById('valFps').textContent = (d.fps ?? 0).toFixed(1);
    const valFace = document.getElementById('valFace');
    if (!d.is_running) {
      valFace.textContent = 'Standby';
      valFace.className = 'meta-value';
    } else if (!d.face_detected) {
      valFace.textContent = 'Tracking Lost';
      valFace.className = 'meta-value caution';
    } else if (d.looking_away) {
      valFace.textContent = 'Looking Away';
      valFace.className = 'meta-value caution';
    } else {
      valFace.textContent = 'Detected';
      valFace.className = 'meta-value safe';
    }

    const hp = d.head_pose || { yaw: 0, pitch: 0 };
    document.getElementById('valPose').textContent = `${Math.round(hp.yaw)}° / ${Math.round(hp.pitch)}°`;

    const earStr = d.ear !== null && d.ear !== undefined ? d.ear.toFixed(3) : '--';
    const marStr = d.mar !== null && d.mar !== undefined ? d.mar.toFixed(2) : '--';
    document.getElementById('valEarMar').textContent = `${earStr} / ${marStr}`;

    const brightVal = Math.round(d.brightness ?? 0);
    document.getElementById('valBrightness').textContent = d.is_running ? `${brightVal} / 255` : '-- / 255';
    document.getElementById('brightnessFill').style.width = d.is_running ? `${Math.min(100, (brightVal / 255) * 100)}%` : '0%';
    document.getElementById('lowLightNotice').classList.toggle('visible', Boolean(d.is_running && d.insufficient_light));

    // Fatigue Circular Meter
    const score = Math.max(0, Math.min(100, Number(d.fatigue_score || 0)));
    const arc = document.getElementById('fatigueArc');
    const scoreEl = document.getElementById('fatigueValue');
    const zoneEl = document.getElementById('fatigueZone');
    const strokeColor = score > 80 ? '#dc2626' : score > 60 ? '#ea580c' : score > 30 ? '#d97706' : '#059669';
    if (arc) {
      arc.style.strokeDashoffset = String(GAUGE_CIRCUMFERENCE * (1 - score / 100));
      arc.style.stroke = strokeColor;
    }
    if (scoreEl) scoreEl.textContent = Math.round(score);
    if (zoneEl) {
      zoneEl.textContent = d.fatigue_zone || 'Alert';
      zoneEl.style.color = strokeColor;
    }

    const bd = d.fatigue_breakdown || {};
    const setBd = (txtId, barId, val, max) => {
      const t = document.getElementById(txtId);
      const b = document.getElementById(barId);
      if (t) t.textContent = Number(val || 0).toFixed(1);
      if (b) b.style.width = `${Math.min(100, (Number(val || 0) / max) * 100)}%`;
    };
    setBd('bdPerclos', 'barPerclos', bd.perclos, 30);
    setBd('bdClosure', 'barClosure', bd.closure_duration, 30);
    setBd('bdYawns', 'barYawns', bd.yawns, 15);
    setBd('bdLong', 'barLong', bd.long_closures, 15);
    setBd('bdBlink', 'barBlink', bd.blink_anomaly, 10);

    // Telemetry Counter Tiles
    const tileEye = document.getElementById('tileEyeState');
    const eyeStateEl = document.getElementById('valEyeState');
    eyeStateEl.textContent = d.eye_state || 'NO FACE';
    tileEye.className = 'stat-tile ' + (
      d.eye_state === 'CLOSED'
        ? (d.alert_level >= 2 ? 'tone-danger' : 'tone-caution')
        : d.eye_state === 'OPEN'
          ? 'tone-safe'
          : 'tone-caution'
    );
    document.getElementById('valClosureMs').textContent = `Closure: ${Math.round(d.current_closure_ms || 0)} ms`;

    document.getElementById('valBlinks').textContent = d.total_blinks ?? 0;
    document.getElementById('valBpm').textContent = `${(d.blinks_per_min ?? 0).toFixed(1)} / min`;
    document.getElementById('valCycles').textContent = d.total_closure_cycles ?? 0;

    document.getElementById('valYawns').textContent = d.total_yawns ?? 0;
    document.getElementById('valYpm').textContent = `${(d.yawns_per_min ?? 0).toFixed(1)} / min`;
    document.getElementById('tileYawns').className = 'stat-tile ' + (d.yawn_fatigue_alert ? 'tone-danger' : (d.is_yawning ? 'tone-caution' : ''));

    document.getElementById('valLongClosures').textContent = d.long_closure_count ?? 0;
    document.getElementById('tileLongClosures').className = 'stat-tile ' + ((d.long_closure_count || 0) > 0 ? 'tone-caution' : '');

    document.getElementById('valPerclos').textContent = `${(d.perclos_pct ?? 0).toFixed(1)}%`;
    document.getElementById('tilePerclos').className = 'stat-tile ' + ((d.perclos_pct || 0) >= 25 ? 'tone-danger' : (d.perclos_pct || 0) >= 12 ? 'tone-caution' : 'tone-safe');

    document.getElementById('valAvgBlink').textContent = `${Math.round(d.avg_blink_duration_ms || 0)} ms`;
    document.getElementById('valLongest').textContent = `${Math.round(d.longest_closure_ms || 0)} ms`;
    document.getElementById('valDuration').textContent = formatDuration(d.session_duration_s);
    document.getElementById('valSampleCount').textContent = `${d.sample_count ?? 0} samples`;

    // Graph Header Readouts
    document.getElementById('readoutEar').textContent = earStr;
    document.getElementById('readoutMar').textContent = marStr;
    document.getElementById('readoutBpm').textContent = `${(d.blinks_per_min ?? 0).toFixed(1)}/m`;
    document.getElementById('readoutYawns').textContent = `${d.total_yawns ?? 0}`;
    document.getElementById('readoutClosure').textContent = `${Math.round(d.current_closure_ms || 0)} ms`;
    document.getElementById('readoutFatigue').textContent = `${Math.round(score)}`;

    // Calibration badge
    const cal = d.calibration || {};
    const calBadge = document.getElementById('calBadge');
    if (calBadge) {
      calBadge.textContent = cal.active
        ? `Calibrating ${Math.round(cal.progress || 0)}%`
        : (cal.calibrated ? 'Calibrated' : 'Default Thresholds');
    }

    // Diagnostics table
    if (d.config) {
      document.getElementById('diagEarThresh').textContent = Number(d.config.ear_threshold).toFixed(3);
      document.getElementById('diagMarThresh').textContent = Number(d.config.mar_threshold).toFixed(2);
      document.getElementById('diagTimings').textContent =
        `${(d.config.yellow_warning_ms / 1000).toFixed(1)}s / ${(d.config.red_warning_ms / 1000).toFixed(1)}s / ${(d.config.emergency_ms / 1000).toFixed(1)}s`;
      if (!settingsSyncedOnce) {
        populateSettingsForm(d.config);
        settingsSyncedOnce = true;
      }
    }
    document.getElementById('diagValidTime').textContent = `${(d.valid_face_seconds ?? 0).toFixed(1)} s`;
    document.getElementById('diagCalStatus').textContent = cal.calibrated ? 'Calibrated' : (cal.active ? 'In progress...' : 'Default');
    document.getElementById('diagBackend').textContent = d.backend_mode || 'uninitialized';

    // Alert History
    const alerts = d.alerts || [];
    document.getElementById('alertCountBadge').textContent = `${alerts.length} event${alerts.length === 1 ? '' : 's'}`;
    const listEl = document.getElementById('alertList');
    if (listEl) {
      if (alerts.length === 0) {
        listEl.innerHTML = '<div style="color: var(--text-muted); font-size: 12.5px; padding: 12px 4px;">No events logged yet. Start webcam monitoring to begin recording real-time alerts.</div>';
      } else {
        listEl.innerHTML = alerts.slice(0, 25).map((a) => `
          <div class="alert-item">
            <span class="alert-time">${a.timestamp}</span>
            <span class="alert-badge ${a.level}">${a.level}</span>
            <span style="color: var(--text-primary);">${escapeHtml(a.message)}</span>
          </div>
        `).join('');
      }
    }

    // Real-time Chart.js graphs
    if (chartsManager && d.history && d.config) {
      chartsManager.update(d.history, d.config);
    }
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function populateSettingsForm(cfg) {
    if (!cfg) return;
    document.getElementById('setEar').value = cfg.ear_threshold;
    document.getElementById('setMar').value = cfg.mar_threshold;
    document.getElementById('setYellow').value = cfg.yellow_warning_ms;
    document.getElementById('setRed').value = cfg.red_warning_ms;
    document.getElementById('setEmergency').value = cfg.emergency_ms;
    document.getElementById('setYawnMin').value = cfg.yawn_min_ms;
    document.getElementById('setYawnCount').value = cfg.yawn_alert_count;
    document.getElementById('setNightBright').value = cfg.night_brightness_threshold;
    document.getElementById('setYaw').value = cfg.yaw_threshold;
    document.getElementById('setPitch').value = cfg.pitch_threshold;
  }

  async function pollStatus() {
    try {
      const res = await fetch('/api/status', { cache: 'no-store' });
      if (!res.ok) return;
      const data = await res.json();
      renderStatus(data);
    } catch (_) {
      // Transient polling blip ignored
    }
  }

  // ------------------------------------------------------------------------
  // Bind Events
  // ------------------------------------------------------------------------
  function bindEvents() {
    document.getElementById('btnStart').addEventListener('click', async () => {
      // Unlock Web Audio on explicit user gesture so alarms always work on macOS Safari/Chrome
      audioEngine.ensureContext();
      const { ok, data } = await postJson('/api/start');
      toast(data.message || (ok ? 'Monitoring started.' : 'Unable to start webcam.'), ok ? 'ok' : 'err');
      pollStatus();
    });

    document.getElementById('btnStop').addEventListener('click', async () => {
      audioEngine.syncAlarmLevel(0, false);
      const { ok, data } = await postJson('/api/stop');
      toast(data.message || 'Monitoring stopped.', ok ? 'ok' : 'err');
      pollStatus();
    });

    document.getElementById('btnReset').addEventListener('click', async () => {
      audioEngine.syncAlarmLevel(0, false);
      const { ok, data } = await postJson('/api/reset');
      toast(data.message || 'Counters reset.', ok ? 'ok' : 'err');
      pollStatus();
    });

    document.getElementById('btnCalibrate').addEventListener('click', async () => {
      const { ok, data } = await postJson('/api/calibrate');
      toast(data.message || (ok ? 'Calibration started.' : 'Calibration failed.'), ok ? 'ok' : 'err');
    });

    document.getElementById('btnTestAlarm').addEventListener('click', () => {
      audioEngine.testAlarm(() => pollStatus());
      toast('Testing audio beep, red LED, and voice alert.');
    });

    document.getElementById('btnToggleMesh').addEventListener('click', async () => {
      const { ok, data } = await postJson('/api/mesh', { enabled: !currentMeshEnabled });
      if (ok) {
        currentMeshEnabled = data.show_mesh;
        toast(`Facial mesh ${currentMeshEnabled ? 'enabled' : 'disabled'}.`);
        pollStatus();
      }
    });

    document.querySelectorAll('[data-night-mode]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const mode = btn.dataset.nightMode;
        const { ok } = await postJson('/api/night_mode', { mode });
        if (ok) {
          toast(`Night Mode set to ${mode.toUpperCase()}.`);
          pollStatus();
        }
      });
    });

    document.getElementById('btnExportCsv').addEventListener('click', () => {
      window.location.href = '/api/export/csv';
      toast('Downloading session CSV report.');
    });

    document.getElementById('btnExportReport').addEventListener('click', () => {
      window.location.href = '/api/export/report';
      toast('Downloading session JSON report.');
    });

    document.getElementById('btnFullscreen').addEventListener('click', () => {
      if (!document.fullscreenElement) {
        document.documentElement.requestFullscreen?.().catch(() => {});
      } else {
        document.exitFullscreen?.().catch(() => {});
      }
    });

    // Audio controls
    const volSlider = document.getElementById('volumeSlider');
    const volText = document.getElementById('volumeText');
    volSlider.addEventListener('input', () => {
      audioEngine.setVolume(volSlider.value);
      volText.textContent = `${volSlider.value}%`;
    });

    const voiceToggle = document.getElementById('voiceToggle');
    voiceToggle.addEventListener('change', () => {
      audioEngine.setVoiceEnabled(voiceToggle.checked);
    });

    // Settings Modal
    const settingsModal = document.getElementById('settingsModal');
    document.getElementById('btnSettings').addEventListener('click', () => {
      if (lastConfig) populateSettingsForm(lastConfig);
      settingsModal.classList.add('open');
    });
    document.getElementById('btnCloseSettings').addEventListener('click', () => {
      settingsModal.classList.remove('open');
    });
    settingsModal.addEventListener('click', (e) => {
      if (e.target === settingsModal) settingsModal.classList.remove('open');
    });

    document.getElementById('btnSaveSettings').addEventListener('click', async () => {
      const payload = {
        ear_threshold: Number(document.getElementById('setEar').value),
        mar_threshold: Number(document.getElementById('setMar').value),
        yellow_warning_ms: Number(document.getElementById('setYellow').value),
        red_warning_ms: Number(document.getElementById('setRed').value),
        emergency_ms: Number(document.getElementById('setEmergency').value),
        yawn_min_ms: Number(document.getElementById('setYawnMin').value),
        yawn_alert_count: Number(document.getElementById('setYawnCount').value),
        night_brightness_threshold: Number(document.getElementById('setNightBright').value),
        yaw_threshold: Number(document.getElementById('setYaw').value),
        pitch_threshold: Number(document.getElementById('setPitch').value),
      };
      const { ok, data } = await postJson('/api/settings', payload);
      if (ok) {
        populateSettingsForm(data.config);
        settingsModal.classList.remove('open');
        toast('Thresholds updated.');
        pollStatus();
      } else {
        toast('Failed to save settings.', 'err');
      }
    });

    // Optional Arduino connect/disconnect
    document.getElementById('btnArduinoConnect').addEventListener('click', async () => {
      const port = document.getElementById('arduinoPortInput').value.trim();
      const { ok, data } = await postJson('/api/arduino', { action: 'connect', port });
      toast(data.message || (ok ? 'Arduino connected.' : 'Arduino connection failed.'), ok ? 'ok' : 'err');
      pollStatus();
    });
    document.getElementById('btnArduinoDisconnect').addEventListener('click', async () => {
      await postJson('/api/arduino', { action: 'disconnect' });
      toast('Arduino disconnected.');
      pollStatus();
    });

    // Expanded full-screen graph modal
    document.querySelectorAll('[data-expand-chart]').forEach((btn) => {
      btn.addEventListener('click', () => {
        if (chartsManager) chartsManager.openExpanded(btn.dataset.expandChart);
      });
    });
    document.getElementById('btnCloseChartModal').addEventListener('click', () => {
      if (chartsManager) chartsManager.closeExpanded();
    });
    document.getElementById('chartModal').addEventListener('click', (e) => {
      if (e.target.id === 'chartModal' && chartsManager) chartsManager.closeExpanded();
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        settingsModal.classList.remove('open');
        if (chartsManager) chartsManager.closeExpanded();
      }
    });
  }

  // ------------------------------------------------------------------------
  // Init
  // ------------------------------------------------------------------------
  function init() {
    updateClock();
    setInterval(updateClock, 1000);
    if (typeof window.LiveChartsManager === 'function') {
      chartsManager = new window.LiveChartsManager();
    }
    bindEvents();
    pollStatus();
    pollTimer = setInterval(pollStatus, POLL_MS);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
