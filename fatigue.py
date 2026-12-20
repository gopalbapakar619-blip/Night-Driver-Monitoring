"""
fatigue.py — Elapsed-time drowsiness analysis, blink/closure cycle counter,
yawn counter, PERCLOS calculator, personal calibration, alert history, and
explainable heuristic fatigue scoring for Night Driver Monitoring System.

Educational Prototype Disclaimer:
The fatigue score computed by this module is an experimental heuristic metric
for academic demonstration and is NOT a medically validated measurement.
"""

from __future__ import annotations

import csv
import io
import math
import statistics
import time
from collections import deque
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Deque, Dict, List, Optional, Tuple


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


@dataclass
class FatigueConfig:
    """User-adjustable detection thresholds and timing rules."""

    # Eye Aspect Ratio (EAR) thresholds
    ear_threshold: float = 0.21
    ear_hysteresis: float = 0.02

    # Elapsed-time eye closure rules (milliseconds)
    blink_min_ms: float = 60.0        # Ignore sub-60ms tracking noise
    blink_max_ms: float = 700.0       # Normal blinks are <= 700ms
    yellow_warning_ms: float = 1000.0 # 1s closed -> Yellow warning
    red_warning_ms: float = 2000.0    # 2s closed -> Red warning + continuous beep
    emergency_ms: float = 3000.0      # 3s closed -> Emergency warning

    # Mouth Aspect Ratio (MAR) yawn thresholds
    mar_threshold: float = 0.55
    mar_hysteresis: float = 0.08
    yawn_min_ms: float = 1200.0       # Sustained opening to filter talking
    yawn_dip_grace_ms: float = 180.0  # Brief landmark jitter tolerance
    yawn_alert_count: int = 3         # 3 yawns in 60s -> Fatigue warning
    yawn_window_s: float = 60.0

    # Head pose thresholds (degrees)
    yaw_threshold: float = 32.0
    pitch_threshold: float = 25.0
    look_away_ms: float = 1200.0

    # Night mode brightness thresholds (0-255 mean luminance)
    night_mode: str = "auto"          # "auto" | "on" | "off"
    night_brightness_threshold: float = 70.0
    insufficient_light_threshold: float = 28.0

    # Rolling window duration (seconds)
    rolling_window_s: float = 60.0

    # History sampling interval (seconds) for graphs & CSV
    sample_interval_s: float = 0.25

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class AlertEvent:
    timestamp: str
    epoch: float
    level: str        # "info" | "caution" | "warning" | "danger" | "emergency"
    code: str
    message: str

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class TelemetrySample:
    """Single real-time measurement snapshot for Chart.js & CSV export."""

    timestamp: str
    t_rel_s: float
    epoch: float
    ear: Optional[float]
    left_ear: Optional[float]
    right_ear: Optional[float]
    mar: Optional[float]
    eye_state: str
    closure_ms: float
    blinks_per_min: float
    total_blinks: int
    total_cycles: int
    total_yawns: int
    yawns_per_min: float
    perclos_pct: float
    fatigue_score: float
    brightness: float
    night_mode_active: bool
    face_detected: bool
    looking_away: bool
    alert_level: int
    status_label: str

    def to_dict(self) -> Dict:
        return asdict(self)


class FatigueMonitor:
    """
    Stateful elapsed-time fatigue & event detector.

    All timers operate on a monotonic timestamp (seconds) passed into `update()`,
    making behavior independent of camera frame rate and deterministically testable.
    """

    def __init__(self, config: Optional[FatigueConfig] = None) -> None:
        self.config: FatigueConfig = config or FatigueConfig()
        self.reset(now=time.monotonic())

    # ------------------------------------------------------------------
    # Lifecycle & Reset
    # ------------------------------------------------------------------
    def reset(self, now: Optional[float] = None, keep_config: bool = True) -> None:
        """Reset all counters, timers, history buffers, and active alerts."""
        ts = time.monotonic() if now is None else float(now)
        if not keep_config:
            self.config = FatigueConfig()

        self.session_start_mono: float = ts
        self.session_start_wall: float = time.time()
        self.last_update_mono: Optional[float] = None
        self.last_sample_mono: Optional[float] = None

        # Eye closure state machine: "NO_FACE" | "OPEN" | "CLOSED" | "LOOKING_AWAY"
        self.eye_state: str = "NO_FACE"
        self.eye_closed_since: Optional[float] = None
        self.current_closure_ms: float = 0.0
        self.longest_closure_ms: float = 0.0
        self.last_closure_ms: float = 0.0

        # Counters (strictly incremented once per completed cycle)
        self.total_blinks: int = 0
        self.total_closure_cycles: int = 0
        self.long_closure_count: int = 0
        self.blink_durations_ms: Deque[float] = deque(maxlen=500)
        self.blink_timestamps: Deque[float] = deque()
        self.long_closure_timestamps: Deque[float] = deque()

        # Rolling PERCLOS buffer: (timestamp, dt, is_closed, face_valid)
        self.perclos_samples: Deque[Tuple[float, float, bool, bool]] = deque()
        self.perclos_pct: float = 0.0

        # Yawn state machine
        self.mouth_open_since: Optional[float] = None
        self.mouth_below_since: Optional[float] = None
        self.yawn_counted_in_current_open: bool = False
        self.is_yawning: bool = False
        self.total_yawns: int = 0
        self.yawn_timestamps: Deque[float] = deque()
        self.yawn_fatigue_alert_active: bool = False

        # Head pose / looking away state
        self.look_away_since: Optional[float] = None
        self.looking_away: bool = False
        self.head_yaw: float = 0.0
        self.head_pitch: float = 0.0
        self.head_roll: float = 0.0

        # Face tracking state
        self.face_detected: bool = False
        self.face_lost_logged: bool = False

        # Night mode / brightness state
        self.brightness: float = 0.0
        self.night_mode_active: bool = False
        self.insufficient_light: bool = False
        self.low_light_logged: bool = False

        # Alert & banner state
        self.alert_level: int = 0           # 0=safe, 1=yellow, 2=red(beep), 3=emergency
        self.mesh_color: str = "green"      # "green" | "yellow" | "red"
        self.alarm_active: bool = False
        self.status_label: str = "STANDBY"
        self.primary_message: str = ""
        self.secondary_message: str = ""
        self._last_eye_alert_level: int = 0

        # Fatigue score state
        self.fatigue_score: float = 0.0
        self.fatigue_zone: str = "Alert"
        self.fatigue_breakdown: Dict[str, float] = {
            "perclos": 0.0,
            "closure_duration": 0.0,
            "yawns": 0.0,
            "long_closures": 0.0,
            "blink_anomaly": 0.0,
        }

        # Latest raw measurements
        self.ear: Optional[float] = None
        self.left_ear: Optional[float] = None
        self.right_ear: Optional[float] = None
        self.mar: Optional[float] = None

        # Calibration state
        self.calibrating: bool = False
        self.calibration_start: Optional[float] = None
        self.calibration_duration_s: float = 3.0
        self.calibration_ear_samples: List[float] = []
        self.calibration_mar_samples: List[float] = []
        self.calibrated: bool = False
        self.calibration_status: str = "Not calibrated (using defaults)"

        # Histories (real measurements only)
        self.alerts: Deque[AlertEvent] = deque(maxlen=200)
        self.rolling_history: Deque[TelemetrySample] = deque(maxlen=600)
        self.session_samples: List[TelemetrySample] = []
        self._max_session_samples: int = 36000

        # Tracking time for accurate BPM/YPM early in session
        self.valid_face_seconds: float = 0.0

    # ------------------------------------------------------------------
    # Configuration & Calibration
    # ------------------------------------------------------------------
    def update_config(self, updates: Dict) -> Dict:
        """Apply validated user threshold updates."""
        bounds = {
            "ear_threshold": (0.10, 0.35),
            "ear_hysteresis": (0.005, 0.06),
            "blink_min_ms": (20.0, 200.0),
            "blink_max_ms": (300.0, 1200.0),
            "yellow_warning_ms": (500.0, 3000.0),
            "red_warning_ms": (1000.0, 5000.0),
            "emergency_ms": (2000.0, 8000.0),
            "mar_threshold": (0.35, 0.90),
            "mar_hysteresis": (0.02, 0.20),
            "yawn_min_ms": (600.0, 3000.0),
            "yawn_alert_count": (1, 10),
            "yaw_threshold": (15.0, 60.0),
            "pitch_threshold": (12.0, 50.0),
            "look_away_ms": (400.0, 4000.0),
            "night_brightness_threshold": (30.0, 140.0),
            "insufficient_light_threshold": (5.0, 60.0),
        }
        for key, value in updates.items():
            if key == "night_mode" and value in ("auto", "on", "off"):
                self.config.night_mode = value
            elif key in bounds and value is not None:
                lo, hi = bounds[key]
                coerced = int(value) if key == "yawn_alert_count" else float(value)
                setattr(self.config, key, _clamp(coerced, lo, hi))

        # Maintain logical ordering of closure thresholds
        if self.config.red_warning_ms < self.config.yellow_warning_ms:
            self.config.red_warning_ms = self.config.yellow_warning_ms + 500.0
        if self.config.emergency_ms < self.config.red_warning_ms:
            self.config.emergency_ms = self.config.red_warning_ms + 500.0

        return self.config.to_dict()

    def start_calibration(self, now: Optional[float] = None) -> None:
        """Start personal EAR/MAR baseline calibration (3 seconds)."""
        ts = time.monotonic() if now is None else float(now)
        self.calibrating = True
        self.calibration_start = ts
        self.calibration_ear_samples.clear()
        self.calibration_mar_samples.clear()
        self.calibration_status = "Calibrating... look forward with eyes open"
        self._log_alert("info", "CALIBRATION_START", "Personal calibration started (3s). Look straight ahead with eyes open.")

    def _process_calibration(self, ts: float, face_valid: bool, ear: Optional[float], mar: Optional[float]) -> None:
        if not self.calibrating or self.calibration_start is None:
            return
        if face_valid and ear is not None and mar is not None:
            if 0.12 <= ear <= 0.55 and 0.0 <= mar <= 0.65:
                self.calibration_ear_samples.append(ear)
                self.calibration_mar_samples.append(mar)

        elapsed = ts - self.calibration_start
        if elapsed >= self.calibration_duration_s:
            self.calibrating = False
            if len(self.calibration_ear_samples) >= 8:
                open_ear = statistics.median(self.calibration_ear_samples)
                neutral_mar = statistics.median(self.calibration_mar_samples)
                new_ear = round(_clamp(open_ear * 0.72, 0.14, 0.30), 3)
                new_mar = round(_clamp(max(0.48, neutral_mar + 0.38), 0.45, 0.75), 3)
                self.config.ear_threshold = new_ear
                self.config.mar_threshold = new_mar
                self.calibrated = True
                self.calibration_status = (
                    f"Calibrated (Open EAR {open_ear:.3f} → Thresh {new_ear:.3f}, MAR Thresh {new_mar:.2f})"
                )
                self._log_alert(
                    "info",
                    "CALIBRATION_DONE",
                    f"Calibration complete: EAR threshold set to {new_ear:.3f}, MAR threshold set to {new_mar:.2f}.",
                )
            else:
                self.calibration_status = "Calibration failed: keep face visible and well-lit"
                self._log_alert(
                    "caution",
                    "CALIBRATION_FAILED",
                    "Calibration incomplete due to insufficient face samples. Using previous thresholds.",
                )

    def calibration_progress(self, now: Optional[float] = None) -> float:
        if not self.calibrating or self.calibration_start is None:
            return 100.0 if self.calibrated else 0.0
        ts = time.monotonic() if now is None else float(now)
        return round(_clamp((ts - self.calibration_start) / self.calibration_duration_s * 100.0, 0.0, 100.0), 1)

    # ------------------------------------------------------------------
    # Alert Logging
    # ------------------------------------------------------------------
    def _log_alert(self, level: str, code: str, message: str, wall_time: Optional[float] = None) -> None:
        epoch = time.time() if wall_time is None else wall_time
        stamp = datetime.fromtimestamp(epoch).strftime("%H:%M:%S")
        self.alerts.appendleft(AlertEvent(timestamp=stamp, epoch=epoch, level=level, code=code, message=message))

    # ------------------------------------------------------------------
    # Core Per-Frame Update
    # ------------------------------------------------------------------
    def update(
        self,
        *,
        now: Optional[float] = None,
        face_detected: bool,
        ear: Optional[float] = None,
        left_ear: Optional[float] = None,
        right_ear: Optional[float] = None,
        mar: Optional[float] = None,
        head_yaw: float = 0.0,
        head_pitch: float = 0.0,
        head_roll: float = 0.0,
        brightness: float = 120.0,
        night_mode_active: bool = False,
        insufficient_light: bool = False,
        record_sample: bool = True,
    ) -> Dict:
        """
        Process one frame's measurements using elapsed monotonic time.
        Never classifies missing face frames as closed eyes.
        """
        ts = time.monotonic() if now is None else float(now)
        if self.last_update_mono is None:
            dt = 0.0
        else:
            dt = max(0.0, min(ts - self.last_update_mono, 1.5))
        self.last_update_mono = ts

        self.face_detected = bool(face_detected)
        self.ear = ear if face_detected else None
        self.left_ear = left_ear if face_detected else None
        self.right_ear = right_ear if face_detected else None
        self.mar = mar if face_detected else None
        self.head_yaw = float(head_yaw) if face_detected else 0.0
        self.head_pitch = float(head_pitch) if face_detected else 0.0
        self.head_roll = float(head_roll) if face_detected else 0.0
        self.brightness = float(brightness)
        self.night_mode_active = bool(night_mode_active)
        self.insufficient_light = bool(insufficient_light)

        # Log insufficient light transitions
        if self.insufficient_light and not self.low_light_logged:
            self.low_light_logged = True
            self._log_alert(
                "caution",
                "LOW_LIGHT",
                "Insufficient ambient light detected. Standard webcams require infrared hardware in complete darkness.",
            )
        elif not self.insufficient_light and self.low_light_logged:
            self.low_light_logged = False

        # 1. Handle missing face strictly (never count as closed eyes!)
        if not self.face_detected or ear is None:
            if not self.face_lost_logged and (ts - self.session_start_mono) > 0.5:
                self.face_lost_logged = True
                self._log_alert("caution", "FACE_LOST", "Tracking lost: no face visible in frame. Eye closure paused.")

            # If an eye alarm was active and face vanished, stop accumulating closure
            self.eye_state = "NO_FACE"
            self.eye_closed_since = None
            self.current_closure_ms = 0.0
            self.look_away_since = None
            self.looking_away = False
            self.mouth_open_since = None
            self.mouth_below_since = None
            self.is_yawning = False
            self.yawn_counted_in_current_open = False
            self._last_eye_alert_level = 0
            self.alarm_active = False

            # Record invalid face sample so PERCLOS denominator excludes missing time
            self._update_perclos(ts, dt, is_closed=False, face_valid=False)
            self._prune_rolling_windows(ts)
            self._compute_fatigue_score(ts, face_valid=False)

            self.alert_level = 0
            self.mesh_color = "yellow"
            self.status_label = "NO FACE"
            self.primary_message = "TRACKING LOST – NO FACE DETECTED"
            self.secondary_message = (
                "Insufficient light – add lighting or use an IR camera."
                if self.insufficient_light
                else "Position face inside the camera frame. Missing frames are never counted as closed eyes."
            )

            self._process_calibration(ts, False, None, None)
            if record_sample:
                self._maybe_record_sample(ts)
            return self.get_snapshot(ts)

        # Face is present
        if self.face_lost_logged:
            self.face_lost_logged = False
            self._log_alert("info", "FACE_RESTORED", "Driver face tracking restored.")

        # 2. Head pose / Looking away detection
        is_turned_away = (
            abs(self.head_yaw) > self.config.yaw_threshold
            or abs(self.head_pitch) > self.config.pitch_threshold
        )
        if is_turned_away:
            if self.look_away_since is None:
                self.look_away_since = ts
            if (ts - self.look_away_since) * 1000.0 >= self.config.look_away_ms:
                if not self.looking_away:
                    self.looking_away = True
                    self._log_alert(
                        "caution",
                        "LOOKING_AWAY",
                        f"Driver looking away (yaw {self.head_yaw:.0f}°, pitch {self.head_pitch:.0f}°).",
                    )
        else:
            self.look_away_since = None
            self.looking_away = False

        # When driver is looking significantly away, side-angle EAR is unreliable;
        # pause closure accumulation rather than firing false eye-closure alarms.
        if self.looking_away:
            self.eye_state = "LOOKING_AWAY"
            self.eye_closed_since = None
            self.current_closure_ms = 0.0
            self._last_eye_alert_level = 0
            self.alarm_active = False
            self._update_perclos(ts, dt, is_closed=False, face_valid=False)
            self._prune_rolling_windows(ts)
            self._compute_fatigue_score(ts, face_valid=False)
            self.alert_level = 1
            self.mesh_color = "yellow"
            self.status_label = "DISTRACTED"
            self.primary_message = "DRIVER LOOKING AWAY"
            self.secondary_message = "Keep eyes on the road. Eye closure alarm paused during steep head turn."
            if record_sample:
                self._maybe_record_sample(ts)
            return self.get_snapshot(ts)

        # Valid forward-facing face frame
        self.valid_face_seconds += dt
        self._process_calibration(ts, True, ear, mar)

        # 3. Eye Closure & Blink Cycle State Machine (with hysteresis)
        close_thresh = self.config.ear_threshold
        open_thresh = self.config.ear_threshold + self.config.ear_hysteresis

        if self.eye_state in ("NO_FACE", "LOOKING_AWAY"):
            self.eye_state = "CLOSED" if ear < close_thresh else "OPEN"
            if self.eye_state == "CLOSED":
                self.eye_closed_since = ts

        eye_alert_level = 0
        if self.eye_state == "OPEN":
            if ear < close_thresh:
                # Transition: OPEN -> CLOSED
                self.eye_state = "CLOSED"
                self.eye_closed_since = ts
                self.current_closure_ms = 0.0
        elif self.eye_state == "CLOSED":
            if self.eye_closed_since is None:
                self.eye_closed_since = ts
            if ear >= open_thresh:
                # Transition: CLOSED -> OPEN  (1 complete cycle finished!)
                duration_ms = max(0.0, (ts - self.eye_closed_since) * 1000.0)
                self._complete_eye_closure_cycle(ts, duration_ms)
                self.eye_state = "OPEN"
                self.eye_closed_since = None
                self.current_closure_ms = 0.0
                if self._last_eye_alert_level >= 1:
                    if self._last_eye_alert_level >= 2:
                        self._log_alert(
                            "info",
                            "ALARM_CLEARED",
                            f"Eyes reopened after {duration_ms:.0f} ms closure. Alarm stopped immediately.",
                        )
                    self._last_eye_alert_level = 0
            else:
                # Still closed: compute elapsed duration in ms
                self.current_closure_ms = max(0.0, (ts - self.eye_closed_since) * 1000.0)
                if self.current_closure_ms > self.longest_closure_ms:
                    self.longest_closure_ms = self.current_closure_ms

                if self.current_closure_ms >= self.config.emergency_ms:
                    eye_alert_level = 3
                elif self.current_closure_ms >= self.config.red_warning_ms:
                    eye_alert_level = 2
                elif self.current_closure_ms >= self.config.yellow_warning_ms:
                    eye_alert_level = 1

                # Log state escalation once per level
                if eye_alert_level > self._last_eye_alert_level:
                    if eye_alert_level == 1:
                        self._log_alert(
                            "warning",
                            "EYE_WARNING_1S",
                            f"Yellow warning: eyes closed for {self.current_closure_ms/1000:.1f}s.",
                        )
                    elif eye_alert_level == 2:
                        self._log_alert(
                            "danger",
                            "DROWSY_ALARM_2S",
                            f"WAKE UP! Eyes closed for {self.current_closure_ms/1000:.1f}s — continuous alarm active.",
                        )
                    elif eye_alert_level == 3:
                        self._log_alert(
                            "emergency",
                            "EMERGENCY_3S",
                            f"EMERGENCY! Eyes closed for {self.current_closure_ms/1000:.1f}s — pull over safely!",
                        )
                    self._last_eye_alert_level = eye_alert_level

        # Update PERCLOS with real valid-face sample
        self._update_perclos(ts, dt, is_closed=(self.eye_state == "CLOSED"), face_valid=True)

        # 4. Yawn Detection & Counting (sustained MAR opening)
        if mar is not None:
            self._update_yawn_state(ts, mar)

        # 5. Prune 60-second windows and compute fatigue score
        self._prune_rolling_windows(ts)
        self._compute_fatigue_score(ts, face_valid=True)

        # 6. Derive unified UI alert level, mesh color, and banners
        self.alarm_active = eye_alert_level >= 2

        if eye_alert_level == 3:
            self.alert_level = 3
            self.mesh_color = "red"
            self.status_label = "EMERGENCY"
            self.primary_message = "WAKE UP! DROWSINESS DETECTED"
            self.secondary_message = (
                f"EMERGENCY – Eyes closed for {self.current_closure_ms/1000:.1f}s. Stop vehicle safely immediately!"
            )
        elif eye_alert_level == 2:
            self.alert_level = 2
            self.mesh_color = "red"
            self.status_label = "DROWSY"
            self.primary_message = "WAKE UP! DROWSINESS DETECTED"
            self.secondary_message = (
                f"Eyes closed for {self.current_closure_ms/1000:.1f}s – continuous alarm active."
            )
        elif eye_alert_level == 1:
            self.alert_level = 1
            self.mesh_color = "yellow"
            self.status_label = "WARNING"
            self.primary_message = "EYE CLOSURE WARNING"
            self.secondary_message = f"Eyes closed for {self.current_closure_ms/1000:.1f}s – stay alert!"
        elif self.yawn_fatigue_alert_active:
            self.alert_level = 1
            self.mesh_color = "yellow"
            self.status_label = "FATIGUE"
            self.primary_message = "YAWNING DETECTED – TAKE A BREAK"
            self.secondary_message = (
                f"{len(self.yawn_timestamps)} yawns detected in the last 60 seconds."
            )
        elif self.is_yawning:
            self.alert_level = 1
            self.mesh_color = "yellow"
            self.status_label = "YAWNING"
            self.primary_message = "YAWNING DETECTED – TAKE A BREAK"
            self.secondary_message = "Sustained mouth opening detected."
        elif self.fatigue_score >= 61:
            self.alert_level = 1
            self.mesh_color = "red" if self.fatigue_score >= 81 else "yellow"
            self.status_label = "DROWSY" if self.fatigue_score < 81 else "CRITICAL"
            self.primary_message = "ELEVATED FATIGUE SCORE"
            self.secondary_message = "Heuristic fatigue level is high. Consider resting."
        elif self.fatigue_score >= 31:
            self.alert_level = 0
            self.mesh_color = "yellow"
            self.status_label = "MILD FATIGUE"
            self.primary_message = ""
            self.secondary_message = "Early signs of fatigue detected."
        else:
            self.alert_level = 0
            self.mesh_color = "green"
            self.status_label = "ALERT"
            self.primary_message = ""
            self.secondary_message = ""

        if self.insufficient_light and not self.primary_message:
            self.secondary_message = "Low ambient light – accuracy reduced. Complete darkness requires IR hardware."

        if record_sample:
            self._maybe_record_sample(ts)

        return self.get_snapshot(ts)

    def _complete_eye_closure_cycle(self, ts: float, duration_ms: float) -> None:
        """Record exactly one completed Open -> Closed -> Open cycle."""
        if duration_ms < self.config.blink_min_ms:
            return  # Ignore sub-60ms landmark flicker

        self.total_closure_cycles += 1
        self.last_closure_ms = duration_ms
        if duration_ms > self.longest_closure_ms:
            self.longest_closure_ms = duration_ms

        if duration_ms >= self.config.yellow_warning_ms:
            self.long_closure_count += 1
            self.long_closure_timestamps.append(ts)
            self._log_alert(
                "warning",
                "LONG_CLOSURE",
                f"Prolonged eye closure cycle completed ({duration_ms/1000:.2f}s).",
            )
        elif duration_ms <= self.config.blink_max_ms:
            self.total_blinks += 1
            self.blink_durations_ms.append(duration_ms)
            self.blink_timestamps.append(ts)
        else:
            # 700ms - 999ms closure: completed cycle & blink duration record without alarm
            self.total_blinks += 1
            self.blink_durations_ms.append(duration_ms)
            self.blink_timestamps.append(ts)

    def _update_yawn_state(self, ts: float, mar: float) -> None:
        """
        Detect sustained yawning while ignoring brief speech movements.
        Each completed yawn is counted exactly once.
        """
        open_thresh = self.config.mar_threshold
        close_thresh = self.config.mar_threshold - self.config.mar_hysteresis

        if mar >= open_thresh:
            self.mouth_below_since = None
            if self.mouth_open_since is None:
                self.mouth_open_since = ts
            open_ms = (ts - self.mouth_open_since) * 1000.0
            if open_ms >= self.config.yawn_min_ms:
                self.is_yawning = True
                if not self.yawn_counted_in_current_open:
                    self.yawn_counted_in_current_open = True
                    self.total_yawns += 1
                    self.yawn_timestamps.append(ts)
                    self._log_alert(
                        "warning",
                        "YAWN_DETECTED",
                        f"Yawn #{self.total_yawns} detected (sustained MAR {mar:.2f} for {open_ms/1000:.1f}s).",
                    )
                    self._prune_rolling_windows(ts)
                    if len(self.yawn_timestamps) >= self.config.yawn_alert_count:
                        self.yawn_fatigue_alert_active = True
                        self._log_alert(
                            "danger",
                            "YAWN_FATIGUE_3X",
                            f"YAWNING DETECTED – TAKE A BREAK ({len(self.yawn_timestamps)} yawns in 60s).",
                        )
        elif mar <= close_thresh:
            # Mouth clearly closed: reset yawn cycle latch
            self.mouth_open_since = None
            self.mouth_below_since = None
            self.is_yawning = False
            self.yawn_counted_in_current_open = False
        else:
            # Inside hysteresis band: allow brief jitter grace while mouth stays partially open
            if self.mouth_open_since is not None:
                if self.mouth_below_since is None:
                    self.mouth_below_since = ts
                elif (ts - self.mouth_below_since) * 1000.0 > self.config.yawn_dip_grace_ms:
                    self.mouth_open_since = None
                    self.mouth_below_since = None
                    self.is_yawning = False
                    self.yawn_counted_in_current_open = False

    def _update_perclos(self, ts: float, dt: float, is_closed: bool, face_valid: bool) -> None:
        if dt > 0.0:
            self.perclos_samples.append((ts, dt, is_closed, face_valid))
        cutoff = ts - self.config.rolling_window_s
        while self.perclos_samples and self.perclos_samples[0][0] < cutoff:
            self.perclos_samples.popleft()

        total_valid_dt = 0.0
        closed_dt = 0.0
        for _, sample_dt, sample_closed, sample_valid in self.perclos_samples:
            if sample_valid:
                total_valid_dt += sample_dt
                if sample_closed:
                    closed_dt += sample_dt

        self.perclos_pct = round((closed_dt / total_valid_dt * 100.0), 1) if total_valid_dt > 0.0 else 0.0

    def _prune_rolling_windows(self, ts: float) -> None:
        cutoff = ts - self.config.rolling_window_s
        while self.blink_timestamps and self.blink_timestamps[0] < cutoff:
            self.blink_timestamps.popleft()
        while self.long_closure_timestamps and self.long_closure_timestamps[0] < cutoff:
            self.long_closure_timestamps.popleft()
        yawn_cutoff = ts - self.config.yawn_window_s
        while self.yawn_timestamps and self.yawn_timestamps[0] < yawn_cutoff:
            self.yawn_timestamps.popleft()

        self.yawn_fatigue_alert_active = len(self.yawn_timestamps) >= self.config.yawn_alert_count

    def _compute_fatigue_score(self, ts: float, face_valid: bool) -> None:
        """
        Explainable heuristic fatigue score (0-100). NOT medically validated.

        Formula components:
          1. PERCLOS (0-30 pts): min(perclos_pct / 40, 1) * 30
          2. Current eye closure duration (0-30 pts): piecewise ramp
             (0ms -> 0, 1000ms -> 10, 2000ms -> 22, >=3000ms -> 30)
          3. Yawn frequency in last 60s (0-15 pts): min(yawns_60s / 3, 1) * 15
          4. Repeated prolonged closures in last 60s (0-15 pts): min(long_60s / 3, 1) * 15
          5. Blink duration / rate anomaly (0-10 pts)
        """
        # 1. PERCLOS
        perclos_pts = _clamp(self.perclos_pct / 40.0, 0.0, 1.0) * 30.0

        # 2. Current eye closure duration (responsive during live demo)
        c_ms = self.current_closure_ms if face_valid else 0.0
        if c_ms <= 0.0:
            closure_pts = 0.0
        elif c_ms <= self.config.yellow_warning_ms:
            closure_pts = (c_ms / self.config.yellow_warning_ms) * 10.0
        elif c_ms <= self.config.red_warning_ms:
            frac = (c_ms - self.config.yellow_warning_ms) / max(1.0, self.config.red_warning_ms - self.config.yellow_warning_ms)
            closure_pts = 10.0 + frac * 12.0
        elif c_ms <= self.config.emergency_ms:
            frac = (c_ms - self.config.red_warning_ms) / max(1.0, self.config.emergency_ms - self.config.red_warning_ms)
            closure_pts = 22.0 + frac * 8.0
        else:
            closure_pts = 30.0

        # 3. Yawn frequency (last 60s)
        yawn_pts = _clamp(len(self.yawn_timestamps) / max(1, self.config.yawn_alert_count), 0.0, 1.0) * 15.0

        # 4. Repeated prolonged eye closures (last 60s)
        long_pts = _clamp(len(self.long_closure_timestamps) / 3.0, 0.0, 1.0) * 15.0

        # 5. Blink duration & rate anomaly
        avg_blink = self.avg_blink_duration_ms
        dur_anomaly = _clamp((avg_blink - 280.0) / 220.0, 0.0, 1.0) * 6.0 if avg_blink > 0 else 0.0
        bpm = self.blinks_per_min(ts)
        rate_anomaly = 0.0
        if self.valid_face_seconds >= 15.0:
            if bpm > 28.0:
                rate_anomaly = _clamp((bpm - 28.0) / 17.0, 0.0, 1.0) * 4.0
            elif bpm < 6.0:
                # Staring / micro-fixation can also indicate fatigue
                rate_anomaly = _clamp((6.0 - bpm) / 6.0, 0.0, 1.0) * 3.0
        blink_pts = _clamp(dur_anomaly + rate_anomaly, 0.0, 10.0)

        raw_score = _clamp(perclos_pts + closure_pts + yawn_pts + long_pts + blink_pts, 0.0, 100.0)

        # Jump upward rapidly on active prolonged closures; smooth downward gently
        if raw_score > self.fatigue_score:
            alpha = 0.65 if c_ms >= self.config.yellow_warning_ms else 0.35
        else:
            alpha = 0.18
        self.fatigue_score = round(self.fatigue_score + alpha * (raw_score - self.fatigue_score), 1)
        # Ensure active red/emergency warnings always reflect strongly on meter
        if c_ms >= self.config.emergency_ms:
            self.fatigue_score = max(self.fatigue_score, 88.0)
        elif c_ms >= self.config.red_warning_ms:
            self.fatigue_score = max(self.fatigue_score, 68.0)
        elif c_ms >= self.config.yellow_warning_ms:
            self.fatigue_score = max(self.fatigue_score, 40.0)

        self.fatigue_breakdown = {
            "perclos": round(perclos_pts, 1),
            "closure_duration": round(closure_pts, 1),
            "yawns": round(yawn_pts, 1),
            "long_closures": round(long_pts, 1),
            "blink_anomaly": round(blink_pts, 1),
        }

        if self.fatigue_score <= 30.0:
            self.fatigue_zone = "Alert"
        elif self.fatigue_score <= 60.0:
            self.fatigue_zone = "Mild Fatigue"
        elif self.fatigue_score <= 80.0:
            self.fatigue_zone = "Drowsy"
        else:
            self.fatigue_zone = "Critical"

    # ------------------------------------------------------------------
    # Derived Metrics
    # ------------------------------------------------------------------
    @property
    def avg_blink_duration_ms(self) -> float:
        if not self.blink_durations_ms:
            return 0.0
        return round(sum(self.blink_durations_ms) / len(self.blink_durations_ms), 1)

    def blinks_per_min(self, now: Optional[float] = None) -> float:
        ts = time.monotonic() if now is None else float(now)
        window = max(10.0, min(self.config.rolling_window_s, ts - self.session_start_mono))
        if (ts - self.session_start_mono) < 3.0 and not self.blink_timestamps:
            return 0.0
        return round(len(self.blink_timestamps) * (60.0 / window), 1)

    def yawns_per_min(self, now: Optional[float] = None) -> float:
        ts = time.monotonic() if now is None else float(now)
        window = max(15.0, min(self.config.yawn_window_s, ts - self.session_start_mono))
        if not self.yawn_timestamps:
            return 0.0
        return round(len(self.yawn_timestamps) * (60.0 / window), 1)

    # ------------------------------------------------------------------
    # History & Export
    # ------------------------------------------------------------------
    def _maybe_record_sample(self, ts: float) -> None:
        if self.last_sample_mono is not None and (ts - self.last_sample_mono) < self.config.sample_interval_s:
            return
        self.last_sample_mono = ts
        epoch = time.time()
        sample = TelemetrySample(
            timestamp=datetime.fromtimestamp(epoch).strftime("%H:%M:%S"),
            t_rel_s=round(ts - self.session_start_mono, 2),
            epoch=round(epoch, 3),
            ear=round(self.ear, 4) if self.ear is not None else None,
            left_ear=round(self.left_ear, 4) if self.left_ear is not None else None,
            right_ear=round(self.right_ear, 4) if self.right_ear is not None else None,
            mar=round(self.mar, 4) if self.mar is not None else None,
            eye_state=self.eye_state,
            closure_ms=round(self.current_closure_ms, 1),
            blinks_per_min=self.blinks_per_min(ts),
            total_blinks=self.total_blinks,
            total_cycles=self.total_closure_cycles,
            total_yawns=self.total_yawns,
            yawns_per_min=self.yawns_per_min(ts),
            perclos_pct=self.perclos_pct,
            fatigue_score=self.fatigue_score,
            brightness=round(self.brightness, 1),
            night_mode_active=self.night_mode_active,
            face_detected=self.face_detected,
            looking_away=self.looking_away,
            alert_level=self.alert_level,
            status_label=self.status_label,
        )
        self.rolling_history.append(sample)
        cutoff_epoch = epoch - self.config.rolling_window_s
        while self.rolling_history and self.rolling_history[0].epoch < cutoff_epoch:
            self.rolling_history.popleft()

        if len(self.session_samples) < self._max_session_samples:
            self.session_samples.append(sample)

    def get_snapshot(self, now: Optional[float] = None) -> Dict:
        ts = time.monotonic() if now is None else float(now)
        return {
            "session_duration_s": round(max(0.0, ts - self.session_start_mono), 1),
            "valid_face_seconds": round(self.valid_face_seconds, 1),
            "face_detected": self.face_detected,
            "looking_away": self.looking_away,
            "head_pose": {
                "yaw": round(self.head_yaw, 1),
                "pitch": round(self.head_pitch, 1),
                "roll": round(self.head_roll, 1),
            },
            "ear": round(self.ear, 4) if self.ear is not None else None,
            "left_ear": round(self.left_ear, 4) if self.left_ear is not None else None,
            "right_ear": round(self.right_ear, 4) if self.right_ear is not None else None,
            "mar": round(self.mar, 4) if self.mar is not None else None,
            "eye_state": self.eye_state,
            "current_closure_ms": round(self.current_closure_ms, 0),
            "longest_closure_ms": round(self.longest_closure_ms, 0),
            "last_closure_ms": round(self.last_closure_ms, 0),
            "total_blinks": self.total_blinks,
            "total_closure_cycles": self.total_closure_cycles,
            "blinks_per_min": self.blinks_per_min(ts),
            "long_closure_count": self.long_closure_count,
            "avg_blink_duration_ms": self.avg_blink_duration_ms,
            "perclos_pct": self.perclos_pct,
            "is_yawning": self.is_yawning,
            "total_yawns": self.total_yawns,
            "yawns_last_60s": len(self.yawn_timestamps),
            "yawns_per_min": self.yawns_per_min(ts),
            "yawn_fatigue_alert": self.yawn_fatigue_alert_active,
            "brightness": round(self.brightness, 1),
            "night_mode_setting": self.config.night_mode,
            "night_mode_active": self.night_mode_active,
            "insufficient_light": self.insufficient_light,
            "fatigue_score": self.fatigue_score,
            "fatigue_zone": self.fatigue_zone,
            "fatigue_breakdown": dict(self.fatigue_breakdown),
            "alert_level": self.alert_level,
            "alarm_active": self.alarm_active,
            "mesh_color": self.mesh_color,
            "status_label": self.status_label,
            "primary_message": self.primary_message,
            "secondary_message": self.secondary_message,
            "calibration": {
                "active": self.calibrating,
                "calibrated": self.calibrated,
                "progress": self.calibration_progress(ts),
                "status": self.calibration_status,
            },
            "config": self.config.to_dict(),
            "alerts": [a.to_dict() for a in list(self.alerts)[:30]],
            "history": [s.to_dict() for s in self.rolling_history],
            "sample_count": len(self.session_samples),
        }

    def export_csv(self) -> str:
        """Return actual recorded session telemetry as CSV text."""
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow([
            "timestamp",
            "elapsed_s",
            "face_detected",
            "looking_away",
            "eye_state",
            "ear",
            "left_ear",
            "right_ear",
            "mar",
            "closure_ms",
            "total_blinks",
            "total_cycles",
            "blinks_per_min",
            "total_yawns",
            "yawns_per_min",
            "perclos_pct",
            "fatigue_score",
            "brightness",
            "night_mode_active",
            "alert_level",
            "status_label",
        ])
        for s in self.session_samples:
            writer.writerow([
                s.timestamp,
                s.t_rel_s,
                int(s.face_detected),
                int(s.looking_away),
                s.eye_state,
                "" if s.ear is None else s.ear,
                "" if s.left_ear is None else s.left_ear,
                "" if s.right_ear is None else s.right_ear,
                "" if s.mar is None else s.mar,
                s.closure_ms,
                s.total_blinks,
                s.total_cycles,
                s.blinks_per_min,
                s.total_yawns,
                s.yawns_per_min,
                s.perclos_pct,
                s.fatigue_score,
                s.brightness,
                int(s.night_mode_active),
                s.alert_level,
                s.status_label,
            ])
        return output.getvalue()

    def build_session_report(self) -> Dict:
        """Build a structured JSON summary of the actual monitoring session."""
        snap = self.get_snapshot()
        return {
            "title": "Night Driver Monitoring System - Session Report",
            "disclaimer": (
                "Educational prototype only. Not a certified automotive safety "
                "system or medically validated fatigue measurement."
            ),
            "institution": "Cambridge Institute of Technology - CSE Mini Project",
            "team": [
                {"name": "Gopal", "id": "1CX25CS056"},
                {"name": "Harshit", "id": "1CX25CS062"},
                {"name": "Sanket", "id": "DIP 27"},
            ],
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "session_duration_s": snap["session_duration_s"],
            "valid_face_seconds": snap["valid_face_seconds"],
            "recorded_samples": snap["sample_count"],
            "summary": {
                "total_blinks": snap["total_blinks"],
                "total_closure_cycles": snap["total_closure_cycles"],
                "long_closure_count": snap["long_closure_count"],
                "avg_blink_duration_ms": snap["avg_blink_duration_ms"],
                "longest_closure_ms": snap["longest_closure_ms"],
                "perclos_pct": snap["perclos_pct"],
                "total_yawns": snap["total_yawns"],
                "yawns_per_min": snap["yawns_per_min"],
                "final_fatigue_score": snap["fatigue_score"],
                "final_fatigue_zone": snap["fatigue_zone"],
                "peak_fatigue_score": max(
                    (s.fatigue_score for s in self.session_samples),
                    default=0.0,
                ),
                "avg_ear": round(
                    statistics.mean(s.ear for s in self.session_samples if s.ear is not None), 4
                ) if any(s.ear is not None for s in self.session_samples) else None,
                "avg_mar": round(
                    statistics.mean(s.mar for s in self.session_samples if s.mar is not None), 4
                ) if any(s.mar is not None for s in self.session_samples) else None,
                "avg_brightness": round(
                    statistics.mean(s.brightness for s in self.session_samples), 1
                ) if self.session_samples else None,
            },
            "thresholds": snap["config"],
            "calibration": snap["calibration"],
            "alerts": [a.to_dict() for a in list(self.alerts)],
        }
