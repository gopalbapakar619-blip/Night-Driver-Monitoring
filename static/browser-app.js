/* ==========================================================================
   static/browser-app.js — 100% Client-Side Night Driver Monitoring System
   Runs directly in Chrome/Safari/Edge using:
     - navigator.mediaDevices.getUserMedia (real laptop webcam)
     - Bundled @mediapipe/tasks-vision Face Landmarker (WASM + local .task model)
     - Adaptive Gamma LUT + contrast Night Mode enhancement on HTML5 Canvas
     - BrowserFatigueMonitor (elapsed-time EAR/MAR/PERCLOS/yawn/fatigue score)
     - Local Chart.js (6 live rolling 60s graphs + full-screen view)
     - Web Audio API alarm beeps + optional SpeechSynthesis voice alert
   Zero Python, zero server backend, zero cloud APIs, zero saved facial images.
   ========================================================================== */

import { FaceLandmarker, FilesetResolver } from './vendor/mediapipe/vision_bundle.mjs';

const GAUGE_CIRCUMFERENCE = 2 * Math.PI * 68;
const LEFT_EYE_EAR_IDX = [33, 160, 158, 133, 153, 144];
const RIGHT_EYE_EAR_IDX = [362, 385, 387, 263, 373, 380];
const LEFT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
const RIGHT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398];
const LEFT_EYEBROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46];
const RIGHT_EYEBROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276];
const NOSE_BRIDGE = [168, 6, 197, 195, 5, 4, 1];
const NOSE_WING = [98, 97, 2, 326, 327];
const MAR_VERT_PAIRS = [[13, 14], [82, 87], [312, 317]];
const MAR_CORNERS = [78, 308];
const OUTER_LIP = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185];
const INNER_LIP = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191];

const MESH_HEX = {
  green: '#10b981',
  yellow: '#f59e0b',
  red: '#ef4444',
  accent: '#dc2626',
};

// --------------------------------------------------------------------------
// Geometry & Head Pose Helpers
// --------------------------------------------------------------------------
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

function computeEAR(lms, idx, w, h) {
  const p = idx.map((i) => ({ x: lms[i].x * w, y: lms[i].y * h }));
  const horiz = dist(p[0], p[3]);
  if (horiz <= 1e-5) return 0;
  return (dist(p[1], p[5]) + dist(p[2], p[4])) / (2 * horiz);
}

function computeMAR(lms, w, h) {
  const c0 = { x: lms[MAR_CORNERS[0]].x * w, y: lms[MAR_CORNERS[0]].y * h };
  const c1 = { x: lms[MAR_CORNERS[1]].x * w, y: lms[MAR_CORNERS[1]].y * h };
  const horiz = dist(c0, c1);
  if (horiz <= 1e-5) return 0;
  let sum = 0;
  for (const [u, l] of MAR_VERT_PAIRS) {
    sum += dist(
      { x: lms[u].x * w, y: lms[u].y * h },
      { x: lms[l].x * w, y: lms[l].y * h }
    );
  }
  return sum / (3 * horiz);
}

function extractHeadPose(matrixArr) {
  if (!matrixArr || matrixArr.length < 16) return { yaw: 0, pitch: 0, roll: 0 };
  // Column-major 4x4 transformation matrix from MediaPipe
  const m00 = matrixArr[0], m10 = matrixArr[1], m20 = matrixArr[2];
  const m21 = matrixArr[6], m22 = matrixArr[10];
  const sy = Math.hypot(m00, m10);
  let pitch, yaw, roll;
  if (sy > 1e-5) {
    pitch = (Math.atan2(m21, m22) * 180) / Math.PI;
    yaw = (Math.atan2(-m20, sy) * 180) / Math.PI;
    roll = (Math.atan2(m10, m00) * 180) / Math.PI;
  } else {
    pitch = (Math.atan2(-matrixArr[9], matrixArr[5]) * 180) / Math.PI;
    yaw = (Math.atan2(-m20, sy) * 180) / Math.PI;
    roll = 0;
  }
  return { yaw, pitch, roll };
}

// Fast brightness & adaptive gamma LUT enhancement
const gammaLutCache = new Map();
function getGammaLut(gamma) {
  const key = gamma.toFixed(2);
  if (gammaLutCache.has(key)) return gammaLutCache.get(key);
  const lut = new Uint8ClampedArray(256);
  const inv = 1 / gamma;
  for (let i = 0; i < 256; i++) {
    lut[i] = Math.round(((i / 255) ** inv) * 255);
  }
  gammaLutCache.set(key, lut);
  return lut;
}

function measureBrightness(ctx, w, h) {
  const img = ctx.getImageData(0, 0, w, h).data;
  let sum = 0;
  let count = 0;
  // Stride by 16 pixels for blazing real-time speed
  for (let i = 0; i < img.length; i += 64) {
    sum += 0.299 * img[i] + 0.587 * img[i + 1] + 0.114 * img[i + 2];
    count++;
  }
  return count ? sum / count : 120;
}

function applyNightEnhancement(ctx, w, h, brightness) {
  const gamma = brightness < 35 ? 2.2 : brightness < 55 ? 1.85 : brightness < 80 ? 1.5 : 1.25;
  const lut = getGammaLut(gamma);
  const imgData = ctx.getImageData(0, 0, w, h);
  const d = imgData.data;
  // Gamma brighten + gentle contrast stretch around midpoint
  const contrast = 1.12;
  for (let i = 0; i < d.length; i += 4) {
    const r = (lut[d[i]] - 128) * contrast + 128;
    const g = (lut[d[i + 1]] - 128) * contrast + 128;
    const b = (lut[d[i + 2]] - 128) * contrast + 128;
    d[i] = r < 0 ? 0 : r > 255 ? 255 : r;
    d[i + 1] = g < 0 ? 0 : g > 255 ? 255 : g;
    d[i + 2] = b < 0 ? 0 : b > 255 ? 255 : b;
  }
  ctx.putImageData(imgData, 0, 0);
}

// --------------------------------------------------------------------------
// Web Audio API Alarm & Voice Engine
// --------------------------------------------------------------------------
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
      if (AudioCtx) this.ctx = new AudioCtx();
    }
    if (this.ctx && this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
  }

  setVolume(pct) { this.volume = Math.max(0, Math.min(1, Number(pct) / 100)); }
  setVoiceEnabled(v) { this.voiceEnabled = Boolean(v); }

  _beep(freq, durationMs, type = 'sawtooth') {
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
      const u = new SpeechSynthesisUtterance(text);
      u.rate = 1.02;
      u.volume = Math.max(0.2, this.volume);
      window.speechSynthesis.speak(u);
    } catch (_) {}
  }

  syncAlarmLevel(level, yawnFatigueAlert) {
    if (this.isTesting) return;
    if (level < 2 && yawnFatigueAlert) {
      this._speak('Please take a break. Repeated yawning detected.', 15000);
    }
    if (level === this.activeLevel) return;
    this.stopLoop();
    this.activeLevel = level;
    if (level === 2) {
      const pulse = () => this._beep(1180, 180, 'sawtooth');
      pulse();
      this.intervalId = setInterval(pulse, 340);
      this._speak('Please wake up and take a break.', 6500);
    } else if (level >= 3) {
      let flip = false;
      const pulse = () => {
        flip = !flip;
        this._beep(flip ? 1760 : 1320, 130, 'sawtooth');
      };
      pulse();
      this.intervalId = setInterval(pulse, 175);
      this._speak('Emergency! Please wake up and take a break immediately.', 5000);
    } else if ('speechSynthesis' in window) {
      try { window.speechSynthesis.cancel(); } catch (_) {}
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

    this._beep(1250, 180);
    setTimeout(() => this._beep(1650, 180), 260);
    setTimeout(() => this._beep(1250, 220), 520);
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

// --------------------------------------------------------------------------
// Application State
// --------------------------------------------------------------------------
const monitor = new window.BrowserFatigueMonitor();
const audioEngine = new AlarmAudioEngine();
let chartsManager = null;
let landmarker = null;
let videoStream = null;
let rafId = null;
let isRunning = false;
let showMesh = true;
let nightModeActive = false;
let lastFrameTime = performance.now();
let fpsSmooth = 0;
let lastUiRender = 0;
let lastVideoTsMs = 0;
let cameraError = '';
let backendMode = 'Browser WASM (Not loaded)';

const videoEl = document.getElementById('webcamVideo');
const canvasEl = document.getElementById('videoCanvas');
const ctx = canvasEl.getContext('2d', { willReadFrequently: true });
const procCanvas = document.createElement('canvas');
const procCtx = procCanvas.getContext('2d', { willReadFrequently: true });

// --------------------------------------------------------------------------
// UI Helpers
// --------------------------------------------------------------------------
function toast(msg, kind = 'ok') {
  const stack = document.getElementById('toastStack');
  if (!stack) return;
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = msg;
  stack.appendChild(el);
  setTimeout(() => {
    el.style.opacity = '0';
    el.style.transition = 'opacity 250ms ease';
    setTimeout(() => el.remove(), 260);
  }, 3400);
}

function formatDuration(sec) {
  const total = Math.max(0, Math.floor(sec || 0));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const p = (n) => String(n).padStart(2, '0');
  return h > 0 ? `${p(h)}:${p(m)}:${p(s)}` : `${p(m)}:${p(s)}`;
}

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function updateClock() {
  const el = document.getElementById('liveClock');
  if (el) {
    el.textContent = new Date().toLocaleString(undefined, {
      weekday: 'short', month: 'short', day: '2-digit',
      hour: '2-digit', minute: '2-digit', second: '2-digit',
    });
  }
}

function downloadBlob(text, filename, mime) {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function drawStandby(title, subtitle, hint, isError = false) {
  const w = canvasEl.width;
  const h = canvasEl.height;
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, '#fcfafb');
  grad.addColorStop(1, '#fef2f2');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  const col = isError ? '#b91c1c' : '#dc2626';
  const cx = w / 2;
  const cy = h * 0.42;

  ctx.beginPath();
  ctx.arc(cx, cy, 48, 0, Math.PI * 2);
  ctx.fillStyle = '#fee2e2';
  ctx.fill();
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = col;
  ctx.stroke();

  // Camera glyph
  ctx.strokeStyle = col;
  ctx.lineWidth = 2.4;
  ctx.strokeRect(cx - 20, cy - 12, 32, 24);
  ctx.beginPath();
  ctx.moveTo(cx + 12, cy - 6);
  ctx.lineTo(cx + 22, cy - 12);
  ctx.lineTo(cx + 22, cy + 12);
  ctx.lineTo(cx + 12, cy + 6);
  ctx.closePath();
  ctx.stroke();

  ctx.textAlign = 'center';
  ctx.fillStyle = '#0f172a';
  ctx.font = '700 30px -apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif';
  ctx.fillText(title, cx, h * 0.60);

  ctx.fillStyle = '#475569';
  ctx.font = '500 17px -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif';
  ctx.fillText(subtitle, cx, h * 0.68);

  ctx.fillStyle = col;
  ctx.font = '600 14px -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif';
  ctx.fillText(hint, cx, h * 0.75);
  ctx.textAlign = 'left';
}

function drawMeshAndHud(landmarks, snap, w, h) {
  const color = MESH_HEX[snap.mesh_color] || MESH_HEX.green;

  if (landmarks && showMesh) {
    // Full tessellation mesh
    ctx.save();
    ctx.strokeStyle = color;
    ctx.globalAlpha = 0.28;
    ctx.lineWidth = 0.9;
    const tess = FaceLandmarker.FACE_LANDMARKS_TESSELATION || [];
    ctx.beginPath();
    for (const conn of tess) {
      const a = landmarks[conn.start];
      const b = landmarks[conn.end];
      if (!a || !b) continue;
      ctx.moveTo(a.x * w, a.y * h);
      ctx.lineTo(b.x * w, b.y * h);
    }
    ctx.stroke();
    ctx.restore();

    const drawPoly = (indices, stroke, closed = true, lw = 2) => {
      ctx.beginPath();
      indices.forEach((idx, i) => {
        const pt = landmarks[idx];
        if (!pt) return;
        if (i === 0) ctx.moveTo(pt.x * w, pt.y * h);
        else ctx.lineTo(pt.x * w, pt.y * h);
      });
      if (closed) ctx.closePath();
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lw;
      ctx.stroke();
    };

    drawPoly(LEFT_EYEBROW, color, false, 1.4);
    drawPoly(RIGHT_EYEBROW, color, false, 1.4);
    drawPoly(NOSE_BRIDGE, '#dc2626', false, 1.3);
    drawPoly(NOSE_WING, '#dc2626', false, 1.3);
    drawPoly(LEFT_EYE_CONTOUR, color, true, 2.2);
    drawPoly(RIGHT_EYE_CONTOUR, color, true, 2.2);

    const lipCol = snap.is_yawning ? '#f59e0b' : color;
    drawPoly(OUTER_LIP, lipCol, true, snap.is_yawning ? 2.4 : 1.4);
    drawPoly(INNER_LIP, lipCol, true, 2.0);

    // Key tracking dots
    ctx.fillStyle = '#ffffff';
    for (const idx of [...LEFT_EYE_EAR_IDX, ...RIGHT_EYE_EAR_IDX, 13, 14, 78, 308, 82, 87, 312, 317]) {
      const p = landmarks[idx];
      if (!p) continue;
      ctx.beginPath();
      ctx.arc(p.x * w, p.y * h, 2.1, 0, Math.PI * 2);
      ctx.fill();
    }

    // Iris dots (478-point refined landmarks)
    if (landmarks.length >= 478) {
      ctx.strokeStyle = '#dc2626';
      ctx.lineWidth = 1.4;
      for (const idx of [468, 473]) {
        const p = landmarks[idx];
        ctx.beginPath();
        ctx.arc(p.x * w, p.y * h, 3.6, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
  }

  // Danger / warning frame border
  if (snap.alert_level >= 2) {
    ctx.strokeStyle = '#dc2626';
    ctx.lineWidth = 8;
    ctx.strokeRect(4, 4, w - 8, h - 8);
  } else if (snap.alert_level === 1) {
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 4;
    ctx.strokeRect(2, 2, w - 4, h - 4);
  }

  // Viewfinder corner brackets
  const bLen = 28;
  const pad = 16;
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.5;
  for (const [x, y, dx, dy] of [
    [pad, pad, 1, 1], [w - pad, pad, -1, 1],
    [pad, h - pad, 1, -1], [w - pad, h - pad, -1, -1],
  ]) {
    ctx.beginPath();
    ctx.moveTo(x + dx * bLen, y);
    ctx.lineTo(x, y);
    ctx.lineTo(x, y + dy * bLen);
    ctx.stroke();
  }

  // Minimal live HUD chip (top-left)
  const earTxt = snap.ear !== null ? snap.ear.toFixed(3) : '--';
  const marTxt = snap.mar !== null ? snap.mar.toFixed(2) : '--';
  ctx.fillStyle = 'rgba(15, 23, 42, 0.72)';
  ctx.fillRect(24, 24, 340, 32);
  ctx.fillStyle = '#ffffff';
  ctx.font = '600 13px "SF Mono", ui-monospace, Menlo, monospace';
  ctx.fillText(`FPS ${fpsSmooth.toFixed(1).padStart(4, ' ')}  |  EAR ${earTxt}  |  MAR ${marTxt}`, 36, 45);

  if (snap.night_mode_active) {
    ctx.fillStyle = 'rgba(220, 38, 38, 0.88)';
    ctx.fillRect(w - 170, 24, 146, 32);
    ctx.fillStyle = '#ffffff';
    ctx.font = '700 12px "SF Mono", ui-monospace, Menlo, monospace';
    ctx.fillText('NIGHT MODE ON', w - 154, 45);
  }

  // Calibration progress bar
  if (snap.calibration.active) {
    const bw = Math.round(w * 0.48);
    const bx = Math.round((w - bw) / 2);
    const by = h - 44;
    ctx.fillStyle = 'rgba(15, 23, 42, 0.78)';
    ctx.fillRect(bx - 10, by - 26, bw + 20, 46);
    ctx.fillStyle = '#ffffff';
    ctx.font = '600 12px "SF Mono", ui-monospace, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.fillText(`CALIBRATING ${Math.round(snap.calibration.progress)}% — KEEP EYES OPEN & LOOK FORWARD`, w / 2, by - 9);
    ctx.textAlign = 'left';
    ctx.fillStyle = 'rgba(255,255,255,0.25)';
    ctx.fillRect(bx, by, bw, 10);
    ctx.fillStyle = '#dc2626';
    ctx.fillRect(bx, by, Math.round((bw * snap.calibration.progress) / 100), 10);
  }
}

// --------------------------------------------------------------------------
// Load Local MediaPipe Face Landmarker Model (WASM)
// --------------------------------------------------------------------------
async function ensureLandmarker() {
  if (landmarker) return landmarker;
  drawStandby('LOADING AI MODEL', 'Initializing MediaPipe Face Landmarker in browser...', '100% local WebAssembly — no cloud upload.');

  const fileset = await FilesetResolver.forVisionTasks('./static/vendor/mediapipe/wasm');
  try {
    landmarker = await FaceLandmarker.createFromOptions(fileset, {
      baseOptions: {
        modelAssetPath: './models/face_landmarker.task',
        delegate: 'GPU',
      },
      runningMode: 'VIDEO',
      numFaces: 1,
      minFaceDetectionConfidence: 0.45,
      minFacePresenceConfidence: 0.45,
      minTrackingConfidence: 0.45,
      outputFacialTransformationMatrixes: true,
    });
    backendMode = 'Browser WASM (GPU)';
  } catch (gpuErr) {
    landmarker = await FaceLandmarker.createFromOptions(fileset, {
      baseOptions: {
        modelAssetPath: './models/face_landmarker.task',
        delegate: 'CPU',
      },
      runningMode: 'VIDEO',
      numFaces: 1,
      minFaceDetectionConfidence: 0.45,
      minFacePresenceConfidence: 0.45,
      minTrackingConfidence: 0.45,
      outputFacialTransformationMatrixes: true,
    });
    backendMode = 'Browser WASM (CPU)';
  }
  return landmarker;
}

// --------------------------------------------------------------------------
// Real-Time Webcam Loop
// --------------------------------------------------------------------------
async function startMonitoring() {
  if (isRunning) return;
  audioEngine.ensureContext();
  cameraError = '';

  if (window.location.protocol === 'file:') {
    const msg = 'Browsers block AI model/camera on file:// URLs. Open the GitHub Pages link or VS Code Live Server.';
    cameraError = msg;
    drawStandby('OPEN VIA HTTP / HTTPS', msg, 'Use GitHub Pages or VS Code Live Server (no Python needed).', true);
    toast(msg, 'err');
    renderUI(monitor.getSnapshot());
    return;
  }

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    const msg = 'Webcam API unavailable in this browser. Use Chrome, Safari, or Edge.';
    cameraError = msg;
    drawStandby('CAMERA UNAVAILABLE', msg, 'Try opening in Google Chrome or Safari.', true);
    toast(msg, 'err');
    return;
  }

  document.getElementById('btnStart').disabled = true;
  try {
    await ensureLandmarker();
    try {
      videoStream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
        audio: false,
      });
    } catch (constraintErr) {
      if (
        constraintErr &&
        (constraintErr.name === 'OverconstrainedError' || constraintErr.name === 'ConstraintNotSatisfiedError')
      ) {
        videoStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      } else {
        throw constraintErr;
      }
    }
    videoEl.srcObject = videoStream;
    await videoEl.play();

    const vw = videoEl.videoWidth || 960;
    const vh = videoEl.videoHeight || 540;
    const targetW = Math.min(960, vw);
    const targetH = Math.round((vh / vw) * targetW);
    canvasEl.width = targetW;
    canvasEl.height = targetH;
    procCanvas.width = targetW;
    procCanvas.height = targetH;

    monitor.reset(performance.now() / 1000, true);
    isRunning = true;
    lastFrameTime = performance.now();
    fpsSmooth = 0;
    document.getElementById('btnStop').disabled = false;
    toast('Live webcam monitoring started.');
    rafId = requestAnimationFrame(processLoop);
  } catch (err) {
    const errName = err?.name || '';
    const errMsg = err?.message || 'Unable to start webcam or AI model.';
    let title = 'CAMERA / MODEL ERROR';
    let hint = 'Allow Camera access in browser & macOS System Settings → Privacy → Camera.';

    if (errName === 'NotAllowedError' || errName === 'PermissionDeniedError') {
      title = 'CAMERA PERMISSION DENIED';
      hint = 'Allow Camera for this browser in the address bar AND macOS System Settings → Privacy & Security → Camera.';
    } else if (errName === 'NotFoundError' || errName === 'DevicesNotFoundError') {
      title = 'NO WEBCAM FOUND';
      hint = 'Connect a webcam or open this page on a laptop/MacBook with a built-in camera.';
    } else if (errName === 'NotReadableError' || errName === 'TrackStartError') {
      title = 'CAMERA IN USE';
      hint = 'Close Zoom, FaceTime, Photo Booth, or other apps using the webcam, then click Start again.';
    }

    cameraError = errMsg;
    drawStandby(title, errMsg.slice(0, 82), hint, true);
    document.getElementById('btnStart').disabled = false;
    document.getElementById('btnStop').disabled = true;
    toast(`Error: ${errMsg}`, 'err');
    renderUI(monitor.getSnapshot());
  }
}

function stopMonitoring() {
  isRunning = false;
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  if (videoStream) {
    videoStream.getTracks().forEach((t) => t.stop());
    videoStream = null;
  }
  videoEl.srcObject = null;
  fpsSmooth = 0;
  audioEngine.syncAlarmLevel(0, false);
  document.body.classList.remove('alarm-flash');
  document.getElementById('btnStart').disabled = false;
  document.getElementById('btnStop').disabled = true;
  saveSessionSummary();
  drawStandby('STANDBY', "Click 'Start Monitoring' to activate your webcam", 'All processing stays inside your browser — zero uploads.');
  renderUI(monitor.getSnapshot());
  toast('Monitoring stopped and webcam released.');
}

function saveSessionSummary() {
  try {
    localStorage.setItem('ndms_last_session', JSON.stringify(monitor.buildReport()));
  } catch (_) {}
}

function processLoop(nowMs) {
  if (!isRunning) return;

  const dtMs = Math.max(1, nowMs - lastFrameTime);
  lastFrameTime = nowMs;
  const instFps = 1000 / dtMs;
  fpsSmooth = fpsSmooth === 0 ? instFps : 0.85 * fpsSmooth + 0.15 * instFps;

  const w = procCanvas.width;
  const h = procCanvas.height;

  if (videoEl.readyState >= 2) {
    // Draw mirrored frame into processing canvas
    procCtx.save();
    procCtx.translate(w, 0);
    procCtx.scale(-1, 1);
    procCtx.drawImage(videoEl, 0, 0, w, h);
    procCtx.restore();

    const brightness = measureBrightness(procCtx, w, h);
    const nmSet = monitor.config.night_mode;
    if (nmSet === 'on') nightModeActive = true;
    else if (nmSet === 'off') nightModeActive = false;
    else {
      const th = monitor.config.night_brightness_threshold;
      if (!nightModeActive && brightness < th) nightModeActive = true;
      else if (nightModeActive && brightness > th + 12) nightModeActive = false;
    }

    if (nightModeActive) {
      applyNightEnhancement(procCtx, w, h, brightness);
    }

    const insufficientLight = brightness < monitor.config.insufficient_light_threshold;

    // Strictly increasing video timestamp for MediaPipe
    const tsMs = Math.max(lastVideoTsMs + 1, Math.round(nowMs));
    lastVideoTsMs = tsMs;

    const result = landmarker.detectForVideo(procCanvas, tsMs);
    const hasFace = result && result.faceLandmarks && result.faceLandmarks.length > 0;
    const lms = hasFace ? result.faceLandmarks[0] : null;

    let snap;
    if (lms) {
      const leftEar = computeEAR(lms, LEFT_EYE_EAR_IDX, w, h);
      const rightEar = computeEAR(lms, RIGHT_EYE_EAR_IDX, w, h);
      const ear = (leftEar + rightEar) / 2;
      const mar = computeMAR(lms, w, h);
      let pose = { yaw: 0, pitch: 0, roll: 0 };
      if (result.facialTransformationMatrixes && result.facialTransformationMatrixes.length) {
        pose = extractHeadPose(result.facialTransformationMatrixes[0].data);
      }
      snap = monitor.update({
        now: nowMs / 1000,
        faceDetected: true,
        ear, leftEar, rightEar, mar,
        headYaw: pose.yaw, headPitch: pose.pitch, headRoll: pose.roll,
        brightness, nightModeActive, insufficientLight,
      });
    } else {
      snap = monitor.update({
        now: nowMs / 1000,
        faceDetected: false,
        brightness, nightModeActive, insufficientLight,
      });
    }

    // Paint frame + mesh + minimal HUD to visible canvas
    ctx.drawImage(procCanvas, 0, 0, canvasEl.width, canvasEl.height);
    drawMeshAndHud(lms, snap, canvasEl.width, canvasEl.height);

    // Update audio/LED instantly every frame for zero alarm latency
    if (!audioEngine.isTesting) {
      audioEngine.syncAlarmLevel(snap.alert_level, snap.yawn_fatigue_alert);
    }

    // Throttle DOM & Chart.js updates to ~5 Hz for smooth 30–60 FPS video
    if (nowMs - lastUiRender >= 190) {
      lastUiRender = nowMs;
      renderUI(snap);
      if (monitor.sessionSamples.length % 12 === 0) saveSessionSummary();
    }
  }

  rafId = requestAnimationFrame(processLoop);
}

// --------------------------------------------------------------------------
// Render Dashboard Telemetry UI
// --------------------------------------------------------------------------
function renderUI(d) {
  if (!d) return;

  // Mesh button
  const btnMesh = document.getElementById('btnToggleMesh');
  btnMesh.textContent = `Face Mesh: ${showMesh ? 'ON' : 'OFF'}`;
  btnMesh.classList.toggle('btn-active', showMesh);
  document.getElementById('meshStatusLabel').textContent = `Mesh: ${showMesh ? 'Enabled' : 'Disabled'}`;

  // Night mode segmented buttons
  const nmSet = d.night_mode_setting || 'auto';
  const nmActive = isRunning ? d.night_mode_active : nmSet === 'on';
  document.querySelectorAll('[data-night-mode]').forEach((b) => {
    b.classList.toggle('active', b.dataset.nightMode === nmSet);
  });
  document.getElementById('nightChip').style.display = nmActive ? 'inline-flex' : 'none';
  document.getElementById('nightStatusText').textContent = `Night: ${nmSet.toUpperCase()} (${nmActive ? 'ON' : 'OFF'})`;

  // Top status pill
  const chip = document.getElementById('systemStatusChip');
  const chipTxt = document.getElementById('systemStatusText');
  if (!isRunning) {
    chip.className = 'status-chip';
    chipTxt.textContent = cameraError ? 'CAMERA ERROR' : 'STANDBY';
  } else if (d.alert_level >= 2) {
    chip.className = 'status-chip danger';
    chipTxt.textContent = d.status_label;
  } else if (d.alert_level === 1 || !d.face_detected || d.looking_away) {
    chip.className = 'status-chip caution';
    chipTxt.textContent = d.status_label;
  } else {
    chip.className = 'status-chip safe';
    chipTxt.textContent = `LIVE • ${d.status_label}`;
  }

  // Alert banner
  const banner = document.getElementById('alertBanner');
  const showBanner = Boolean(isRunning && d.primary_message);
  banner.classList.toggle('visible', showBanner);
  banner.classList.toggle('level-danger', showBanner && d.alert_level >= 2);
  banner.classList.toggle('level-caution', showBanner && d.alert_level < 2);
  document.getElementById('alertBannerTitle').textContent = d.primary_message || '';
  document.getElementById('alertBannerSub').textContent = d.secondary_message || '';
  document.getElementById('alertBannerDuration').textContent = d.current_closure_ms > 0
    ? `${(d.current_closure_ms / 1000).toFixed(1)}s`
    : (d.is_yawning ? 'YAWN' : (d.looking_away ? 'AWAY' : 'NO FACE'));

  // Virtual LED
  if (!audioEngine.isTesting) {
    const lvl = isRunning ? (d.alert_level || 0) : 0;
    const led = document.getElementById('virtualLed');
    const ledLbl = document.getElementById('ledLabel');
    if (lvl >= 2) {
      led.className = 'led-dome on-danger';
      ledLbl.textContent = lvl >= 3 ? 'Warning LED: EMERGENCY' : 'Warning LED: ALARM ON';
    } else if (lvl === 1) {
      led.className = 'led-dome on-caution';
      ledLbl.textContent = 'Warning LED: CAUTION';
    } else {
      led.className = 'led-dome';
      ledLbl.textContent = 'Warning LED: OFF';
    }
    document.body.classList.toggle('alarm-flash', lvl >= 2);
  }

  // Video strip
  document.getElementById('valFps').textContent = fpsSmooth.toFixed(1);
  const valFace = document.getElementById('valFace');
  if (!isRunning) { valFace.textContent = 'Standby'; valFace.className = 'meta-value'; }
  else if (!d.face_detected) { valFace.textContent = 'Tracking Lost'; valFace.className = 'meta-value caution'; }
  else if (d.looking_away) { valFace.textContent = 'Looking Away'; valFace.className = 'meta-value caution'; }
  else { valFace.textContent = 'Detected'; valFace.className = 'meta-value safe'; }

  document.getElementById('valPose').textContent = `${Math.round(d.head_pose.yaw)}° / ${Math.round(d.head_pose.pitch)}°`;
  const earStr = d.ear !== null ? d.ear.toFixed(3) : '--';
  const marStr = d.mar !== null ? d.mar.toFixed(2) : '--';
  document.getElementById('valEarMar').textContent = `${earStr} / ${marStr}`;

  const br = Math.round(d.brightness || 0);
  document.getElementById('valBrightness').textContent = isRunning ? `${br} / 255` : '-- / 255';
  document.getElementById('brightnessFill').style.width = isRunning ? `${Math.min(100, (br / 255) * 100)}%` : '0%';
  document.getElementById('lowLightNotice').classList.toggle('visible', Boolean(isRunning && d.insufficient_light));

  // Circular fatigue gauge
  const score = Math.max(0, Math.min(100, Number(d.fatigue_score || 0)));
  const strokeColor = score > 80 ? '#dc2626' : score > 60 ? '#ea580c' : score > 30 ? '#d97706' : '#059669';
  const arc = document.getElementById('fatigueArc');
  arc.style.strokeDashoffset = String(GAUGE_CIRCUMFERENCE * (1 - score / 100));
  arc.style.stroke = strokeColor;
  document.getElementById('fatigueValue').textContent = Math.round(score);
  const zoneEl = document.getElementById('fatigueZone');
  zoneEl.textContent = d.fatigue_zone;
  zoneEl.style.color = strokeColor;

  const bd = d.fatigue_breakdown;
  const setBd = (tId, bId, val, max) => {
    document.getElementById(tId).textContent = Number(val || 0).toFixed(1);
    document.getElementById(bId).style.width = `${Math.min(100, (Number(val || 0) / max) * 100)}%`;
  };
  setBd('bdPerclos', 'barPerclos', bd.perclos, 30);
  setBd('bdClosure', 'barClosure', bd.closure_duration, 30);
  setBd('bdYawns', 'barYawns', bd.yawns, 15);
  setBd('bdLong', 'barLong', bd.long_closures, 15);
  setBd('bdBlink', 'barBlink', bd.blink_anomaly, 10);

  // Counters
  const eyeTile = document.getElementById('tileEyeState');
  document.getElementById('valEyeState').textContent = d.eye_state;
  eyeTile.className = 'stat-tile ' + (d.eye_state === 'CLOSED' ? (d.alert_level >= 2 ? 'tone-danger' : 'tone-caution') : d.eye_state === 'OPEN' ? 'tone-safe' : 'tone-caution');
  document.getElementById('valClosureMs').textContent = `Closure: ${d.current_closure_ms} ms`;
  document.getElementById('valBlinks').textContent = d.total_blinks;
  document.getElementById('valBpm').textContent = `${d.blinks_per_min.toFixed(1)} / min`;
  document.getElementById('valCycles').textContent = d.total_closure_cycles;
  document.getElementById('valYawns').textContent = d.total_yawns;
  document.getElementById('valYpm').textContent = `${d.yawns_per_min.toFixed(1)} / min`;
  document.getElementById('tileYawns').className = 'stat-tile ' + (d.yawn_fatigue_alert ? 'tone-danger' : d.is_yawning ? 'tone-caution' : '');
  document.getElementById('valLongClosures').textContent = d.long_closure_count;
  document.getElementById('tileLongClosures').className = 'stat-tile ' + (d.long_closure_count > 0 ? 'tone-caution' : '');
  document.getElementById('valPerclos').textContent = `${d.perclos_pct.toFixed(1)}%`;
  document.getElementById('tilePerclos').className = 'stat-tile ' + (d.perclos_pct >= 25 ? 'tone-danger' : d.perclos_pct >= 12 ? 'tone-caution' : 'tone-safe');
  document.getElementById('valAvgBlink').textContent = `${Math.round(d.avg_blink_duration_ms)} ms`;
  document.getElementById('valLongest').textContent = `${d.longest_closure_ms} ms`;
  document.getElementById('valDuration').textContent = formatDuration(d.session_duration_s);
  document.getElementById('valSampleCount').textContent = `${d.sample_count} samples`;

  // Graph readouts
  document.getElementById('readoutEar').textContent = earStr;
  document.getElementById('readoutMar').textContent = marStr;
  document.getElementById('readoutBpm').textContent = `${d.blinks_per_min.toFixed(1)}/m`;
  document.getElementById('readoutYawns').textContent = String(d.total_yawns);
  document.getElementById('readoutClosure').textContent = `${d.current_closure_ms} ms`;
  document.getElementById('readoutFatigue').textContent = String(Math.round(score));

  // Calibration & diagnostics
  const cal = d.calibration;
  document.getElementById('calBadge').textContent = cal.active ? `Calibrating ${Math.round(cal.progress)}%` : (cal.calibrated ? 'Calibrated' : 'Default Thresholds');
  document.getElementById('diagEarThresh').textContent = d.config.ear_threshold.toFixed(3);
  document.getElementById('diagMarThresh').textContent = d.config.mar_threshold.toFixed(2);
  document.getElementById('diagTimings').textContent = `${(d.config.yellow_warning_ms / 1000).toFixed(1)}s / ${(d.config.red_warning_ms / 1000).toFixed(1)}s / ${(d.config.emergency_ms / 1000).toFixed(1)}s`;
  document.getElementById('diagValidTime').textContent = `${d.valid_face_seconds.toFixed(1)} s`;
  document.getElementById('diagCalStatus').textContent = cal.calibrated ? 'Calibrated' : (cal.active ? 'In progress...' : 'Default');
  document.getElementById('diagBackend').textContent = backendMode;

  // Alert log
  const alerts = d.alerts || [];
  document.getElementById('alertCountBadge').textContent = `${alerts.length} event${alerts.length === 1 ? '' : 's'}`;
  const listEl = document.getElementById('alertList');
  if (!alerts.length) {
    listEl.innerHTML = '<div style="color: var(--text-muted); font-size: 12.5px; padding: 12px 4px;">No events logged yet. Click Start Monitoring to begin real-time webcam tracking.</div>';
  } else {
    listEl.innerHTML = alerts.slice(0, 25).map((a) => `
      <div class="alert-item">
        <span class="alert-time">${a.timestamp}</span>
        <span class="alert-badge ${a.level}">${a.level}</span>
        <span style="color: var(--text-primary);">${escapeHtml(a.message)}</span>
      </div>
    `).join('');
  }

  // Update 6 Chart.js graphs
  if (chartsManager) {
    chartsManager.update(d.history, d.config);
  }
}

function populateSettingsForm() {
  const c = monitor.config;
  document.getElementById('setEar').value = c.ear_threshold;
  document.getElementById('setMar').value = c.mar_threshold;
  document.getElementById('setYellow').value = c.yellow_warning_ms;
  document.getElementById('setRed').value = c.red_warning_ms;
  document.getElementById('setEmergency').value = c.emergency_ms;
  document.getElementById('setYawnMin').value = c.yawn_min_ms;
  document.getElementById('setYawnCount').value = c.yawn_alert_count;
  document.getElementById('setNightBright').value = c.night_brightness_threshold;
  document.getElementById('setYaw').value = c.yaw_threshold;
  document.getElementById('setPitch').value = c.pitch_threshold;
}

function bindEvents() {
  document.getElementById('btnStart').addEventListener('click', startMonitoring);
  document.getElementById('btnStop').addEventListener('click', stopMonitoring);

  document.getElementById('btnReset').addEventListener('click', () => {
    audioEngine.syncAlarmLevel(0, false);
    monitor.reset(performance.now() / 1000, true);
    renderUI(monitor.getSnapshot());
    toast('All counters, timers, and session history reset.');
  });

  document.getElementById('btnCalibrate').addEventListener('click', () => {
    if (!isRunning) {
      toast('Start webcam monitoring first before calibrating.', 'err');
      return;
    }
    monitor.startCalibration(performance.now() / 1000);
    toast('Calibration started. Look straight ahead with eyes open for 3 seconds.');
  });

  document.getElementById('btnTestAlarm').addEventListener('click', () => {
    audioEngine.testAlarm(() => renderUI(monitor.getSnapshot()));
    toast('Testing audio beep, red LED, and voice alert.');
  });

  document.getElementById('btnToggleMesh').addEventListener('click', () => {
    showMesh = !showMesh;
    renderUI(monitor.getSnapshot());
    toast(`Facial mesh ${showMesh ? 'enabled' : 'disabled'}.`);
  });

  document.querySelectorAll('[data-night-mode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const mode = btn.dataset.nightMode;
      monitor.updateConfig({ night_mode: mode });
      if (!isRunning) nightModeActive = mode === 'on';
      renderUI(monitor.getSnapshot());
      toast(`Night Mode set to ${mode.toUpperCase()}.`);
    });
  });

  document.getElementById('btnExportCsv').addEventListener('click', () => {
    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
    downloadBlob(monitor.exportCsv(), `ndms_session_${stamp}.csv`, 'text/csv');
    toast('Downloaded session CSV report.');
  });

  document.getElementById('btnExportReport').addEventListener('click', () => {
    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
    downloadBlob(JSON.stringify(monitor.buildReport(), null, 2), `ndms_report_${stamp}.json`, 'application/json');
    toast('Downloaded session JSON report.');
  });

  document.getElementById('btnFullscreen').addEventListener('click', () => {
    if (!document.fullscreenElement) document.documentElement.requestFullscreen?.().catch(() => {});
    else document.exitFullscreen?.().catch(() => {});
  });

  const vol = document.getElementById('volumeSlider');
  vol.addEventListener('input', () => {
    audioEngine.setVolume(vol.value);
    document.getElementById('volumeText').textContent = `${vol.value}%`;
  });

  document.getElementById('voiceToggle').addEventListener('change', (e) => {
    audioEngine.setVoiceEnabled(e.target.checked);
  });

  const settingsModal = document.getElementById('settingsModal');
  document.getElementById('btnSettings').addEventListener('click', () => {
    populateSettingsForm();
    settingsModal.classList.add('open');
  });
  document.getElementById('btnCloseSettings').addEventListener('click', () => settingsModal.classList.remove('open'));
  settingsModal.addEventListener('click', (e) => {
    if (e.target === settingsModal) settingsModal.classList.remove('open');
  });
  document.getElementById('btnSaveSettings').addEventListener('click', () => {
    monitor.updateConfig({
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
    });
    populateSettingsForm();
    settingsModal.classList.remove('open');
    renderUI(monitor.getSnapshot());
    toast('Thresholds updated.');
  });

  document.querySelectorAll('[data-expand-chart]').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (chartsManager) chartsManager.openExpanded(btn.dataset.expandChart);
    });
  });
  document.getElementById('btnCloseChartModal').addEventListener('click', () => chartsManager?.closeExpanded());
  document.getElementById('chartModal').addEventListener('click', (e) => {
    if (e.target.id === 'chartModal') chartsManager?.closeExpanded();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      settingsModal.classList.remove('open');
      chartsManager?.closeExpanded();
    }
  });

  window.addEventListener('beforeunload', () => {
    if (videoStream) videoStream.getTracks().forEach((t) => t.stop());
  });
}

// --------------------------------------------------------------------------
// Boot
// --------------------------------------------------------------------------
updateClock();
setInterval(updateClock, 1000);
if (typeof window.LiveChartsManager === 'function') {
  chartsManager = new window.LiveChartsManager();
}
drawStandby('STANDBY', "Click 'Start Monitoring' to activate your webcam", 'Pure HTML/JS — runs 100% locally in your browser (no Python needed).');
populateSettingsForm();
bindEvents();
renderUI(monitor.getSnapshot());
