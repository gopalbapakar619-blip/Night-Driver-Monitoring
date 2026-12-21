/* ==========================================================================
   static/browser-engine.js — Pure Client-Side Elapsed-Time Fatigue Engine
   Direct JavaScript port of fatigue.py:
     - Eye closure state machine (Open -> Closed -> Open) with hysteresis
     - Elapsed-time alerts: 1s Yellow, 2s Red + Beep, 3s Emergency
     - Blink / Closure cycle counter (counted once per completed cycle)
     - Sustained MAR yawn detector (anti-talking filter, 3 in 60s alert)
     - Rolling 60s PERCLOS (excludes missing-face & looking-away frames)
     - Personal 3s median calibration
     - Explainable heuristic fatigue score (0–100)
     - Rolling 60s telemetry history + full-session CSV & JSON export
   Runs 100% in the browser — zero Python, zero server, zero fake data.
   ========================================================================== */

(function (global) {
  'use strict';

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  function median(arr) {
    if (!arr.length) return 0;
    const sorted = [...arr].sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    return sorted.length % 2 !== 0 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
  }

  function formatTime(dateObj = new Date()) {
    const p = (n) => String(n).padStart(2, '0');
    return `${p(dateObj.getHours())}:${p(dateObj.getMinutes())}:${p(dateObj.getSeconds())}`;
  }

  function defaultConfig() {
    return {
      ear_threshold: 0.21,
      ear_hysteresis: 0.02,
      blink_min_ms: 60,
      blink_max_ms: 700,
      yellow_warning_ms: 1000,
      red_warning_ms: 2000,
      emergency_ms: 3000,
      mar_threshold: 0.55,
      mar_hysteresis: 0.08,
      yawn_min_ms: 1200,
      yawn_dip_grace_ms: 180,
      yawn_alert_count: 3,
      yawn_window_s: 60,
      yaw_threshold: 32,
      pitch_threshold: 25,
      look_away_ms: 1200,
      night_mode: 'auto',
      night_brightness_threshold: 70,
      insufficient_light_threshold: 28,
      rolling_window_s: 60,
      sample_interval_s: 0.25,
    };
  }

  class BrowserFatigueMonitor {
    constructor(config = null) {
      this.config = { ...defaultConfig(), ...(config || {}) };
      this.reset(performance.now() / 1000, true);
    }

    reset(nowSec = performance.now() / 1000, keepConfig = true) {
      if (!keepConfig) {
        this.config = defaultConfig();
      }
      this.sessionStartMono = nowSec;
      this.lastUpdateMono = null;
      this.lastSampleMono = null;

      this.eyeState = 'NO_FACE';
      this.eyeClosedSince = null;
      this.currentClosureMs = 0;
      this.longestClosureMs = 0;
      this.lastClosureMs = 0;

      this.totalBlinks = 0;
      this.totalClosureCycles = 0;
      this.longClosureCount = 0;
      this.blinkDurationsMs = [];
      this.blinkTimestamps = [];
      this.longClosureTimestamps = [];

      this.perclosSamples = [];
      this.perclosPct = 0;

      this.mouthOpenSince = null;
      this.mouthBelowSince = null;
      this.yawnCountedInOpen = false;
      this.isYawning = false;
      this.totalYawns = 0;
      this.yawnTimestamps = [];
      this.yawnFatigueAlert = false;

      this.lookAwaySince = null;
      this.lookingAway = false;
      this.headYaw = 0;
      this.headPitch = 0;
      this.headRoll = 0;

      this.faceDetected = false;
      this.faceLostLogged = false;

      this.brightness = 0;
      this.nightModeActive = false;
      this.insufficientLight = false;
      this.lowLightLogged = false;

      this.alertLevel = 0;
      this.meshColor = 'green';
      this.alarmActive = false;
      this.statusLabel = 'STANDBY';
      this.primaryMessage = '';
      this.secondaryMessage = '';
      this.lastEyeAlertLevel = 0;

      this.fatigueScore = 0;
      this.fatigueZone = 'Alert';
      this.fatigueBreakdown = {
        perclos: 0,
        closure_duration: 0,
        yawns: 0,
        long_closures: 0,
        blink_anomaly: 0,
      };

      this.ear = null;
      this.leftEar = null;
      this.rightEar = null;
      this.mar = null;

      this.calibrating = false;
      this.calibrationStart = null;
      this.calibrationDurationS = 3.0;
      this.calEarSamples = [];
      this.calMarSamples = [];
      this.calibrated = false;
      this.calibrationStatus = 'Not calibrated (using defaults)';

      this.alerts = [];
      this.rollingHistory = [];
      this.sessionSamples = [];
      this.maxSessionSamples = 36000;
      this.validFaceSeconds = 0;
    }

    updateConfig(updates = {}) {
      const bounds = {
        ear_threshold: [0.10, 0.35],
        ear_hysteresis: [0.005, 0.06],
        blink_min_ms: [20, 200],
        blink_max_ms: [300, 1200],
        yellow_warning_ms: [500, 3000],
        red_warning_ms: [1000, 5000],
        emergency_ms: [2000, 8000],
        mar_threshold: [0.35, 0.90],
        mar_hysteresis: [0.02, 0.20],
        yawn_min_ms: [600, 3000],
        yawn_alert_count: [1, 10],
        yaw_threshold: [15, 60],
        pitch_threshold: [12, 50],
        look_away_ms: [400, 4000],
        night_brightness_threshold: [30, 140],
        insufficient_light_threshold: [5, 60],
      };
      Object.entries(updates).forEach(([key, value]) => {
        if (key === 'night_mode' && ['auto', 'on', 'off'].includes(value)) {
          this.config.night_mode = value;
        } else if (bounds[key] && value !== undefined && value !== null && !Number.isNaN(Number(value))) {
          const [lo, hi] = bounds[key];
          const num = key === 'yawn_alert_count' ? Math.round(Number(value)) : Number(value);
          this.config[key] = clamp(num, lo, hi);
        }
      });
      if (this.config.red_warning_ms < this.config.yellow_warning_ms) {
        this.config.red_warning_ms = this.config.yellow_warning_ms + 500;
      }
      if (this.config.emergency_ms < this.config.red_warning_ms) {
        this.config.emergency_ms = this.config.red_warning_ms + 500;
      }
      return { ...this.config };
    }

    startCalibration(nowSec = performance.now() / 1000) {
      this.calibrating = true;
      this.calibrationStart = nowSec;
      this.calEarSamples = [];
      this.calMarSamples = [];
      this.calibrationStatus = 'Calibrating... look forward with eyes open';
      this._logAlert('info', 'CALIBRATION_START', 'Personal calibration started (3s). Look straight ahead with eyes open.');
    }

    _processCalibration(ts, faceValid, ear, mar) {
      if (!this.calibrating || this.calibrationStart === null) return;
      if (faceValid && ear !== null && mar !== null) {
        if (ear >= 0.12 && ear <= 0.55 && mar >= 0 && mar <= 0.65) {
          this.calEarSamples.push(ear);
          this.calMarSamples.push(mar);
        }
      }
      if (ts - this.calibrationStart >= this.calibrationDurationS) {
        this.calibrating = false;
        if (this.calEarSamples.length >= 8) {
          const openEar = median(this.calEarSamples);
          const neutralMar = median(this.calMarSamples);
          const newEar = Number(clamp(openEar * 0.72, 0.14, 0.30).toFixed(3));
          const newMar = Number(clamp(Math.max(0.48, neutralMar + 0.38), 0.45, 0.75).toFixed(2));
          this.config.ear_threshold = newEar;
          this.config.mar_threshold = newMar;
          this.calibrated = true;
          this.calibrationStatus = `Calibrated (Open EAR ${openEar.toFixed(3)} → Thresh ${newEar.toFixed(3)}, MAR ${newMar.toFixed(2)})`;
          this._logAlert('info', 'CALIBRATION_DONE', `Calibration complete: EAR threshold ${newEar.toFixed(3)}, MAR threshold ${newMar.toFixed(2)}.`);
        } else {
          this.calibrationStatus = 'Calibration failed: keep face visible and well-lit';
          this._logAlert('caution', 'CALIBRATION_FAILED', 'Calibration incomplete due to insufficient face samples.');
        }
      }
    }

    calibrationProgress(nowSec = performance.now() / 1000) {
      if (!this.calibrating || this.calibrationStart === null) {
        return this.calibrated ? 100 : 0;
      }
      return Number(clamp(((nowSec - this.calibrationStart) / this.calibrationDurationS) * 100, 0, 100).toFixed(1));
    }

    _logAlert(level, code, message) {
      const now = new Date();
      this.alerts.unshift({
        timestamp: formatTime(now),
        epoch: now.getTime() / 1000,
        level,
        code,
        message,
      });
      if (this.alerts.length > 200) this.alerts.pop();
    }

    update({
      now = performance.now() / 1000,
      faceDetected = false,
      ear = null,
      leftEar = null,
      rightEar = null,
      mar = null,
      headYaw = 0,
      headPitch = 0,
      headRoll = 0,
      brightness = 120,
      nightModeActive = false,
      insufficientLight = false,
      recordSample = true,
    } = {}) {
      const ts = Number(now);
      const dt = this.lastUpdateMono === null ? 0 : Math.max(0, Math.min(ts - this.lastUpdateMono, 1.5));
      this.lastUpdateMono = ts;

      this.faceDetected = Boolean(faceDetected);
      this.ear = this.faceDetected ? ear : null;
      this.leftEar = this.faceDetected ? leftEar : null;
      this.rightEar = this.faceDetected ? rightEar : null;
      this.mar = this.faceDetected ? mar : null;
      this.headYaw = this.faceDetected ? Number(headYaw || 0) : 0;
      this.headPitch = this.faceDetected ? Number(headPitch || 0) : 0;
      this.headRoll = this.faceDetected ? Number(headRoll || 0) : 0;
      this.brightness = Number(brightness || 0);
      this.nightModeActive = Boolean(nightModeActive);
      this.insufficientLight = Boolean(insufficientLight);

      if (this.insufficientLight && !this.lowLightLogged) {
        this.lowLightLogged = true;
        this._logAlert('caution', 'LOW_LIGHT', 'Insufficient ambient light detected. Complete darkness requires infrared hardware.');
      } else if (!this.insufficientLight && this.lowLightLogged) {
        this.lowLightLogged = false;
      }

      // 1. Missing face safety — NEVER classify missing face as closed eyes
      if (!this.faceDetected || ear === null) {
        if (!this.faceLostLogged && ts - this.sessionStartMono > 0.5) {
          this.faceLostLogged = true;
          this._logAlert('caution', 'FACE_LOST', 'Tracking lost: no face visible in frame. Eye closure paused.');
        }
        this.eyeState = 'NO_FACE';
        this.eyeClosedSince = null;
        this.currentClosureMs = 0;
        this.lookAwaySince = null;
        this.lookingAway = false;
        this.mouthOpenSince = null;
        this.mouthBelowSince = null;
        this.isYawning = false;
        this.yawnCountedInOpen = false;
        this.lastEyeAlertLevel = 0;
        this.alarmActive = false;

        this._updatePerclos(ts, dt, false, false);
        this._pruneWindows(ts);
        this._computeFatigueScore(ts, false);

        this.alertLevel = 0;
        this.meshColor = 'yellow';
        this.statusLabel = 'NO FACE';
        this.primaryMessage = 'TRACKING LOST – NO FACE DETECTED';
        this.secondaryMessage = this.insufficientLight
          ? 'Insufficient light – add lighting or use an IR camera.'
          : 'Position face inside the camera frame. Missing frames are never counted as closed eyes.';

        this._processCalibration(ts, false, null, null);
        if (recordSample) this._maybeRecordSample(ts);
        return this.getSnapshot(ts);
      }

      if (this.faceLostLogged) {
        this.faceLostLogged = false;
        this._logAlert('info', 'FACE_RESTORED', 'Driver face tracking restored.');
      }

      // 2. Head pose / Looking away
      const isTurnedAway =
        Math.abs(this.headYaw) > this.config.yaw_threshold ||
        Math.abs(this.headPitch) > this.config.pitch_threshold;

      if (isTurnedAway) {
        if (this.lookAwaySince === null) this.lookAwaySince = ts;
        if ((ts - this.lookAwaySince) * 1000 >= this.config.look_away_ms) {
          if (!this.lookingAway) {
            this.lookingAway = true;
            this._logAlert('caution', 'LOOKING_AWAY', `Driver looking away (yaw ${this.headYaw.toFixed(0)}°, pitch ${this.headPitch.toFixed(0)}°).`);
          }
        }
      } else {
        this.lookAwaySince = null;
        this.lookingAway = false;
      }

      if (this.lookingAway) {
        this.eyeState = 'LOOKING_AWAY';
        this.eyeClosedSince = null;
        this.currentClosureMs = 0;
        this.lastEyeAlertLevel = 0;
        this.alarmActive = false;
        this._updatePerclos(ts, dt, false, false);
        this._pruneWindows(ts);
        this._computeFatigueScore(ts, false);
        this.alertLevel = 1;
        this.meshColor = 'yellow';
        this.statusLabel = 'DISTRACTED';
        this.primaryMessage = 'DRIVER LOOKING AWAY';
        this.secondaryMessage = 'Keep eyes on the road. Eye closure alarm paused during steep head turn.';
        if (recordSample) this._maybeRecordSample(ts);
        return this.getSnapshot(ts);
      }

      // Forward-facing valid frame
      this.validFaceSeconds += dt;
      this._processCalibration(ts, true, ear, mar);

      // 3. Eye closure & blink cycle state machine (elapsed time + hysteresis)
      const closeThresh = this.config.ear_threshold;
      const openThresh = this.config.ear_threshold + this.config.ear_hysteresis;

      if (this.eyeState === 'NO_FACE' || this.eyeState === 'LOOKING_AWAY') {
        this.eyeState = ear < closeThresh ? 'CLOSED' : 'OPEN';
        if (this.eyeState === 'CLOSED') this.eyeClosedSince = ts;
      }

      let eyeAlertLevel = 0;
      if (this.eyeState === 'OPEN') {
        if (ear < closeThresh) {
          this.eyeState = 'CLOSED';
          this.eyeClosedSince = ts;
          this.currentClosureMs = 0;
        }
      } else if (this.eyeState === 'CLOSED') {
        if (this.eyeClosedSince === null) this.eyeClosedSince = ts;
        if (ear >= openThresh) {
          const durationMs = Math.max(0, (ts - this.eyeClosedSince) * 1000);
          this._completeEyeClosureCycle(ts, durationMs);
          this.eyeState = 'OPEN';
          this.eyeClosedSince = null;
          this.currentClosureMs = 0;
          if (this.lastEyeAlertLevel >= 1) {
            if (this.lastEyeAlertLevel >= 2) {
              this._logAlert('info', 'ALARM_CLEARED', `Eyes reopened after ${Math.round(durationMs)} ms closure. Alarm stopped immediately.`);
            }
            this.lastEyeAlertLevel = 0;
          }
        } else {
          this.currentClosureMs = Math.max(0, (ts - this.eyeClosedSince) * 1000);
          if (this.currentClosureMs > this.longestClosureMs) {
            this.longestClosureMs = this.currentClosureMs;
          }
          if (this.currentClosureMs >= this.config.emergency_ms) {
            eyeAlertLevel = 3;
          } else if (this.currentClosureMs >= this.config.red_warning_ms) {
            eyeAlertLevel = 2;
          } else if (this.currentClosureMs >= this.config.yellow_warning_ms) {
            eyeAlertLevel = 1;
          }

          if (eyeAlertLevel > this.lastEyeAlertLevel) {
            if (eyeAlertLevel === 1) {
              this._logAlert('warning', 'EYE_WARNING_1S', `Yellow warning: eyes closed for ${(this.currentClosureMs / 1000).toFixed(1)}s.`);
            } else if (eyeAlertLevel === 2) {
              this._logAlert('danger', 'DROWSY_ALARM_2S', `WAKE UP! Eyes closed for ${(this.currentClosureMs / 1000).toFixed(1)}s — continuous alarm active.`);
            } else if (eyeAlertLevel === 3) {
              this._logAlert('emergency', 'EMERGENCY_3S', `EMERGENCY! Eyes closed for ${(this.currentClosureMs / 1000).toFixed(1)}s — pull over safely!`);
            }
            this.lastEyeAlertLevel = eyeAlertLevel;
          }
        }
      }

      this._updatePerclos(ts, dt, this.eyeState === 'CLOSED', true);

      // 4. Yawn detection
      if (mar !== null) this._updateYawnState(ts, mar);

      // 5. Rolling windows & fatigue score
      this._pruneWindows(ts);
      this._computeFatigueScore(ts, true);

      // 6. Unified banner & status state
      this.alarmActive = eyeAlertLevel >= 2;
      if (eyeAlertLevel === 3) {
        this.alertLevel = 3;
        this.meshColor = 'red';
        this.statusLabel = 'EMERGENCY';
        this.primaryMessage = 'WAKE UP! DROWSINESS DETECTED';
        this.secondaryMessage = `EMERGENCY – Eyes closed for ${(this.currentClosureMs / 1000).toFixed(1)}s. Stop vehicle safely immediately!`;
      } else if (eyeAlertLevel === 2) {
        this.alertLevel = 2;
        this.meshColor = 'red';
        this.statusLabel = 'DROWSY';
        this.primaryMessage = 'WAKE UP! DROWSINESS DETECTED';
        this.secondaryMessage = `Eyes closed for ${(this.currentClosureMs / 1000).toFixed(1)}s – continuous alarm active.`;
      } else if (eyeAlertLevel === 1) {
        this.alertLevel = 1;
        this.meshColor = 'yellow';
        this.statusLabel = 'WARNING';
        this.primaryMessage = 'EYE CLOSURE WARNING';
        this.secondaryMessage = `Eyes closed for ${(this.currentClosureMs / 1000).toFixed(1)}s – stay alert!`;
      } else if (this.yawnFatigueAlert) {
        this.alertLevel = 1;
        this.meshColor = 'yellow';
        this.statusLabel = 'FATIGUE';
        this.primaryMessage = 'YAWNING DETECTED – TAKE A BREAK';
        this.secondaryMessage = `${this.yawnTimestamps.length} yawns detected in the last 60 seconds.`;
      } else if (this.isYawning) {
        this.alertLevel = 1;
        this.meshColor = 'yellow';
        this.statusLabel = 'YAWNING';
        this.primaryMessage = 'YAWNING DETECTED – TAKE A BREAK';
        this.secondaryMessage = 'Sustained mouth opening detected.';
      } else if (this.fatigueScore >= 61) {
        this.alertLevel = 1;
        this.meshColor = this.fatigueScore >= 81 ? 'red' : 'yellow';
        this.statusLabel = this.fatigueScore < 81 ? 'DROWSY' : 'CRITICAL';
        this.primaryMessage = 'ELEVATED FATIGUE SCORE';
        this.secondaryMessage = 'Heuristic fatigue level is high. Consider resting.';
      } else if (this.fatigueScore >= 31) {
        this.alertLevel = 0;
        this.meshColor = 'yellow';
        this.statusLabel = 'MILD FATIGUE';
        this.primaryMessage = '';
        this.secondaryMessage = 'Early signs of fatigue detected.';
      } else {
        this.alertLevel = 0;
        this.meshColor = 'green';
        this.statusLabel = 'ALERT';
        this.primaryMessage = '';
        this.secondaryMessage = '';
      }

      if (this.insufficientLight && !this.primaryMessage) {
        this.secondaryMessage = 'Low ambient light – accuracy reduced. Complete darkness requires IR hardware.';
      }

      if (recordSample) this._maybeRecordSample(ts);
      return this.getSnapshot(ts);
    }

    _completeEyeClosureCycle(ts, durationMs) {
      if (durationMs < this.config.blink_min_ms) return;
      this.totalClosureCycles += 1;
      this.lastClosureMs = durationMs;
      if (durationMs > this.longestClosureMs) this.longestClosureMs = durationMs;

      if (durationMs >= this.config.yellow_warning_ms) {
        this.longClosureCount += 1;
        this.longClosureTimestamps.push(ts);
        this._logAlert('warning', 'LONG_CLOSURE', `Prolonged eye closure cycle completed (${(durationMs / 1000).toFixed(2)}s).`);
      } else {
        this.totalBlinks += 1;
        this.blinkDurationsMs.push(durationMs);
        if (this.blinkDurationsMs.length > 500) this.blinkDurationsMs.shift();
        this.blinkTimestamps.push(ts);
      }
    }

    _updateYawnState(ts, mar) {
      const openThresh = this.config.mar_threshold;
      const closeThresh = this.config.mar_threshold - this.config.mar_hysteresis;

      if (mar >= openThresh) {
        this.mouthBelowSince = null;
        if (this.mouthOpenSince === null) this.mouthOpenSince = ts;
        const openMs = (ts - this.mouthOpenSince) * 1000;
        if (openMs >= this.config.yawn_min_ms) {
          this.isYawning = true;
          if (!this.yawnCountedInOpen) {
            this.yawnCountedInOpen = true;
            this.totalYawns += 1;
            this.yawnTimestamps.push(ts);
            this._logAlert('warning', 'YAWN_DETECTED', `Yawn #${this.totalYawns} detected (MAR ${mar.toFixed(2)} for ${(openMs / 1000).toFixed(1)}s).`);
            this._pruneWindows(ts);
            if (this.yawnTimestamps.length >= this.config.yawn_alert_count) {
              this.yawnFatigueAlert = true;
              this._logAlert('danger', 'YAWN_FATIGUE_3X', `YAWNING DETECTED – TAKE A BREAK (${this.yawnTimestamps.length} yawns in 60s).`);
            }
          }
        }
      } else if (mar <= closeThresh) {
        this.mouthOpenSince = null;
        this.mouthBelowSince = null;
        this.isYawning = false;
        this.yawnCountedInOpen = false;
      } else if (this.mouthOpenSince !== null) {
        if (this.mouthBelowSince === null) {
          this.mouthBelowSince = ts;
        } else if ((ts - this.mouthBelowSince) * 1000 > this.config.yawn_dip_grace_ms) {
          this.mouthOpenSince = null;
          this.mouthBelowSince = null;
          this.isYawning = false;
          this.yawnCountedInOpen = false;
        }
      }
    }

    _updatePerclos(ts, dt, isClosed, faceValid) {
      if (dt > 0) this.perclosSamples.push([ts, dt, isClosed, faceValid]);
      const cutoff = ts - this.config.rolling_window_s;
      while (this.perclosSamples.length && this.perclosSamples[0][0] < cutoff) {
        this.perclosSamples.shift();
      }
      let totalValid = 0;
      let closedDt = 0;
      for (const [, sdt, sclosed, svalid] of this.perclosSamples) {
        if (svalid) {
          totalValid += sdt;
          if (sclosed) closedDt += sdt;
        }
      }
      this.perclosPct = totalValid > 0 ? Number(((closedDt / totalValid) * 100).toFixed(1)) : 0;
    }

    _pruneWindows(ts) {
      const cutoff = ts - this.config.rolling_window_s;
      while (this.blinkTimestamps.length && this.blinkTimestamps[0] < cutoff) this.blinkTimestamps.shift();
      while (this.longClosureTimestamps.length && this.longClosureTimestamps[0] < cutoff) this.longClosureTimestamps.shift();
      const yCutoff = ts - this.config.yawn_window_s;
      while (this.yawnTimestamps.length && this.yawnTimestamps[0] < yCutoff) this.yawnTimestamps.shift();
      this.yawnFatigueAlert = this.yawnTimestamps.length >= this.config.yawn_alert_count;
    }

    get avgBlinkDurationMs() {
      if (!this.blinkDurationsMs.length) return 0;
      return Number((this.blinkDurationsMs.reduce((a, b) => a + b, 0) / this.blinkDurationsMs.length).toFixed(1));
    }

    blinksPerMin(ts) {
      const win = Math.max(10, Math.min(this.config.rolling_window_s, ts - this.sessionStartMono));
      if (ts - this.sessionStartMono < 3 && !this.blinkTimestamps.length) return 0;
      return Number(((this.blinkTimestamps.length * 60) / win).toFixed(1));
    }

    yawnsPerMin(ts) {
      if (!this.yawnTimestamps.length) return 0;
      const win = Math.max(15, Math.min(this.config.yawn_window_s, ts - this.sessionStartMono));
      return Number(((this.yawnTimestamps.length * 60) / win).toFixed(1));
    }

    _computeFatigueScore(ts, faceValid) {
      const perclosPts = clamp(this.perclosPct / 40, 0, 1) * 30;
      const cMs = faceValid ? this.currentClosureMs : 0;
      let closurePts = 0;
      if (cMs > 0) {
        if (cMs <= this.config.yellow_warning_ms) {
          closurePts = (cMs / this.config.yellow_warning_ms) * 10;
        } else if (cMs <= this.config.red_warning_ms) {
          closurePts = 10 + ((cMs - this.config.yellow_warning_ms) / Math.max(1, this.config.red_warning_ms - this.config.yellow_warning_ms)) * 12;
        } else if (cMs <= this.config.emergency_ms) {
          closurePts = 22 + ((cMs - this.config.red_warning_ms) / Math.max(1, this.config.emergency_ms - this.config.red_warning_ms)) * 8;
        } else {
          closurePts = 30;
        }
      }
      const yawnPts = clamp(this.yawnTimestamps.length / Math.max(1, this.config.yawn_alert_count), 0, 1) * 15;
      const longPts = clamp(this.longClosureTimestamps.length / 3, 0, 1) * 15;

      const avgBlink = this.avgBlinkDurationMs;
      const durAnom = avgBlink > 0 ? clamp((avgBlink - 280) / 220, 0, 1) * 6 : 0;
      const bpm = this.blinksPerMin(ts);
      let rateAnom = 0;
      if (this.validFaceSeconds >= 15) {
        if (bpm > 28) rateAnom = clamp((bpm - 28) / 17, 0, 1) * 4;
        else if (bpm < 6) rateAnom = clamp((6 - bpm) / 6, 0, 1) * 3;
      }
      const blinkPts = clamp(durAnom + rateAnom, 0, 10);

      const raw = clamp(perclosPts + closurePts + yawnPts + longPts + blinkPts, 0, 100);
      const alpha = raw > this.fatigueScore ? (cMs >= this.config.yellow_warning_ms ? 0.65 : 0.35) : 0.18;
      this.fatigueScore = Number((this.fatigueScore + alpha * (raw - this.fatigueScore)).toFixed(1));
      if (cMs >= this.config.emergency_ms) this.fatigueScore = Math.max(this.fatigueScore, 88);
      else if (cMs >= this.config.red_warning_ms) this.fatigueScore = Math.max(this.fatigueScore, 68);
      else if (cMs >= this.config.yellow_warning_ms) this.fatigueScore = Math.max(this.fatigueScore, 40);

      this.fatigueBreakdown = {
        perclos: Number(perclosPts.toFixed(1)),
        closure_duration: Number(closurePts.toFixed(1)),
        yawns: Number(yawnPts.toFixed(1)),
        long_closures: Number(longPts.toFixed(1)),
        blink_anomaly: Number(blinkPts.toFixed(1)),
      };
      this.fatigueZone = this.fatigueScore <= 30 ? 'Alert' : this.fatigueScore <= 60 ? 'Mild Fatigue' : this.fatigueScore <= 80 ? 'Drowsy' : 'Critical';
    }

    _maybeRecordSample(ts) {
      if (this.lastSampleMono !== null && ts - this.lastSampleMono < this.config.sample_interval_s) return;
      this.lastSampleMono = ts;
      const nowDate = new Date();
      const epoch = nowDate.getTime() / 1000;
      const sample = {
        timestamp: formatTime(nowDate),
        t_rel_s: Number((ts - this.sessionStartMono).toFixed(2)),
        epoch: Number(epoch.toFixed(3)),
        ear: this.ear !== null ? Number(this.ear.toFixed(4)) : null,
        left_ear: this.leftEar !== null ? Number(this.leftEar.toFixed(4)) : null,
        right_ear: this.rightEar !== null ? Number(this.rightEar.toFixed(4)) : null,
        mar: this.mar !== null ? Number(this.mar.toFixed(4)) : null,
        eye_state: this.eyeState,
        closure_ms: Number(this.currentClosureMs.toFixed(1)),
        blinks_per_min: this.blinksPerMin(ts),
        total_blinks: this.totalBlinks,
        total_cycles: this.totalClosureCycles,
        total_yawns: this.totalYawns,
        yawns_per_min: this.yawnsPerMin(ts),
        perclos_pct: this.perclosPct,
        fatigue_score: this.fatigueScore,
        brightness: Number(this.brightness.toFixed(1)),
        night_mode_active: this.nightModeActive,
        face_detected: this.faceDetected,
        looking_away: this.lookingAway,
        alert_level: this.alertLevel,
        status_label: this.statusLabel,
      };
      this.rollingHistory.push(sample);
      const cutEpoch = epoch - this.config.rolling_window_s;
      while (this.rollingHistory.length && this.rollingHistory[0].epoch < cutEpoch) {
        this.rollingHistory.shift();
      }
      if (this.sessionSamples.length < this.maxSessionSamples) {
        this.sessionSamples.push(sample);
      }
    }

    getSnapshot(ts = performance.now() / 1000) {
      return {
        session_duration_s: Number(Math.max(0, ts - this.sessionStartMono).toFixed(1)),
        valid_face_seconds: Number(this.validFaceSeconds.toFixed(1)),
        face_detected: this.faceDetected,
        looking_away: this.lookingAway,
        head_pose: {
          yaw: Number(this.headYaw.toFixed(1)),
          pitch: Number(this.headPitch.toFixed(1)),
          roll: Number(this.headRoll.toFixed(1)),
        },
        ear: this.ear !== null ? Number(this.ear.toFixed(4)) : null,
        left_ear: this.leftEar !== null ? Number(this.leftEar.toFixed(4)) : null,
        right_ear: this.rightEar !== null ? Number(this.rightEar.toFixed(4)) : null,
        mar: this.mar !== null ? Number(this.mar.toFixed(4)) : null,
        eye_state: this.eyeState,
        current_closure_ms: Math.round(this.currentClosureMs),
        longest_closure_ms: Math.round(this.longestClosureMs),
        total_blinks: this.totalBlinks,
        total_closure_cycles: this.totalClosureCycles,
        blinks_per_min: this.blinksPerMin(ts),
        long_closure_count: this.longClosureCount,
        avg_blink_duration_ms: this.avgBlinkDurationMs,
        perclos_pct: this.perclosPct,
        is_yawning: this.isYawning,
        total_yawns: this.totalYawns,
        yawns_last_60s: this.yawnTimestamps.length,
        yawns_per_min: this.yawnsPerMin(ts),
        yawn_fatigue_alert: this.yawnFatigueAlert,
        brightness: Number(this.brightness.toFixed(1)),
        night_mode_setting: this.config.night_mode,
        night_mode_active: this.nightModeActive,
        insufficient_light: this.insufficientLight,
        fatigue_score: this.fatigueScore,
        fatigue_zone: this.fatigueZone,
        fatigue_breakdown: { ...this.fatigueBreakdown },
        alert_level: this.alertLevel,
        alarm_active: this.alarmActive,
        mesh_color: this.meshColor,
        status_label: this.statusLabel,
        primary_message: this.primaryMessage,
        secondary_message: this.secondaryMessage,
        calibration: {
          active: this.calibrating,
          calibrated: this.calibrated,
          progress: this.calibrationProgress(ts),
          status: this.calibrationStatus,
        },
        config: { ...this.config },
        alerts: this.alerts.slice(0, 30),
        history: this.rollingHistory.slice(),
        sample_count: this.sessionSamples.length,
      };
    }

    exportCsv() {
      const headers = [
        'timestamp', 'elapsed_s', 'face_detected', 'looking_away', 'eye_state',
        'ear', 'left_ear', 'right_ear', 'mar', 'closure_ms', 'total_blinks',
        'total_cycles', 'blinks_per_min', 'total_yawns', 'yawns_per_min',
        'perclos_pct', 'fatigue_score', 'brightness', 'night_mode_active',
        'alert_level', 'status_label',
      ];
      const rows = this.sessionSamples.map((s) => [
        s.timestamp, s.t_rel_s, s.face_detected ? 1 : 0, s.looking_away ? 1 : 0,
        s.eye_state, s.ear ?? '', s.left_ear ?? '', s.right_ear ?? '', s.mar ?? '',
        s.closure_ms, s.total_blinks, s.total_cycles, s.blinks_per_min,
        s.total_yawns, s.yawns_per_min, s.perclos_pct, s.fatigue_score,
        s.brightness, s.night_mode_active ? 1 : 0, s.alert_level, s.status_label,
      ].join(','));
      return [headers.join(','), ...rows].join('\n');
    }

    buildReport() {
      const snap = this.getSnapshot();
      const peakFatigue = this.sessionSamples.reduce((m, s) => Math.max(m, s.fatigue_score), 0);
      return {
        title: 'Night Driver Monitoring System - Session Report',
        mode: 'Pure Browser HTML/JS (MediaPipe WebAssembly)',
        disclaimer: 'Educational prototype only. Not a certified automotive safety system or medically validated fatigue measurement.',
        institution: 'Cambridge Institute of Technology - CSE Mini Project',
        team: [
          { name: 'Gopal', id: '1CX25CS056' },
          { name: 'Harshit', id: '1CX25CS062' },
          { name: 'Sanket', id: 'DIP 27' },
        ],
        generated_at: new Date().toISOString(),
        session_duration_s: snap.session_duration_s,
        valid_face_seconds: snap.valid_face_seconds,
        recorded_samples: snap.sample_count,
        summary: {
          total_blinks: snap.total_blinks,
          total_closure_cycles: snap.total_closure_cycles,
          long_closure_count: snap.long_closure_count,
          avg_blink_duration_ms: snap.avg_blink_duration_ms,
          longest_closure_ms: snap.longest_closure_ms,
          perclos_pct: snap.perclos_pct,
          total_yawns: snap.total_yawns,
          yawns_per_min: snap.yawns_per_min,
          final_fatigue_score: snap.fatigue_score,
          final_fatigue_zone: snap.fatigue_zone,
          peak_fatigue_score: Number(peakFatigue.toFixed(1)),
        },
        thresholds: snap.config,
        calibration: snap.calibration,
        alerts: this.alerts.slice(),
      };
    }
  }

  global.BrowserFatigueMonitor = BrowserFatigueMonitor;
})(window);
