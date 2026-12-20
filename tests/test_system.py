"""
Comprehensive automated test suite for the Night Driver Monitoring System.

Covers all deterministic computer-vision math, elapsed-time state machine rules,
yawn detection, missing-face safety, low-light enhancement, live history,
CSV/JSON export, Flask API routes, and MediaPipe Face Landmarker model loading.

Note: Scenarios requiring live human facial expressions and a physical webcam
are documented in README.md for manual live verification before demo.
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app
from detector import (
    LEFT_EYE_EAR_IDX,
    MAR_CORNERS,
    MAR_VERT_PAIRS,
    _LandmarkBackend,
    apply_night_enhancement,
    compute_ear,
    compute_mar,
    measure_brightness,
)
from fatigue import FatigueConfig, FatigueMonitor


def _step_series(monitor: FatigueMonitor, t_start: float, t_end: float, step: float = 0.05, **kwargs):
    """Feed evenly spaced monotonic timestamps into FatigueMonitor."""
    t = t_start
    snap = None
    while t <= t_end + 1e-9:
        snap = monitor.update(now=t, **kwargs)
        t += step
    return snap


# ---------------------------------------------------------------------------
# 1. Geometry: EAR & MAR Math
# ---------------------------------------------------------------------------
def test_compute_ear_open_vs_closed():
    pts = [(0.0, 0.0)] * 468
    # Horizontal eye width = 100, open vertical height = 32 -> EAR = 0.32
    p1, p2, p3, p4, p5, p6 = LEFT_EYE_EAR_IDX
    pts[p1] = (0.0, 50.0)
    pts[p4] = (100.0, 50.0)
    pts[p2] = (30.0, 34.0)
    pts[p6] = (30.0, 66.0)
    pts[p3] = (70.0, 34.0)
    pts[p5] = (70.0, 66.0)
    assert pytest.approx(compute_ear(pts, LEFT_EYE_EAR_IDX), rel=1e-3) == 0.32

    # Closed eye vertical height = 8 -> EAR = 0.08
    pts[p2] = (30.0, 46.0)
    pts[p6] = (30.0, 54.0)
    pts[p3] = (70.0, 46.0)
    pts[p5] = (70.0, 54.0)
    assert pytest.approx(compute_ear(pts, LEFT_EYE_EAR_IDX), rel=1e-3) == 0.08


def test_compute_mar_closed_vs_yawn():
    pts = [(0.0, 0.0)] * 468
    pts[MAR_CORNERS[0]] = (0.0, 100.0)
    pts[MAR_CORNERS[1]] = (100.0, 100.0)
    for (u, l) in MAR_VERT_PAIRS:
        pts[u] = (50.0, 95.0)
        pts[l] = (50.0, 105.0)
    assert pytest.approx(compute_mar(pts), rel=1e-3) == 0.10

    for (u, l) in MAR_VERT_PAIRS:
        pts[u] = (50.0, 60.0)
        pts[l] = (50.0, 140.0)
    assert pytest.approx(compute_mar(pts), rel=1e-3) == 0.80


# ---------------------------------------------------------------------------
# 2. Normal Open Eyes & Blink Counting
# ---------------------------------------------------------------------------
def test_normal_open_eyes_no_alarm():
    m = FatigueMonitor()
    snap = _step_series(m, 0.0, 4.0, 0.1, face_detected=True, ear=0.31, mar=0.14)
    assert snap["eye_state"] == "OPEN"
    assert snap["alert_level"] == 0
    assert snap["alarm_active"] is False
    assert snap["mesh_color"] == "green"
    assert snap["total_blinks"] == 0
    assert snap["total_closure_cycles"] == 0
    assert snap["fatigue_score"] <= 30.0


def test_normal_blink_counted_once_no_alarm():
    m = FatigueMonitor()
    _step_series(m, 0.0, 1.0, 0.05, face_detected=True, ear=0.31, mar=0.12)
    # 250ms blink
    snap_closed = _step_series(m, 1.05, 1.25, 0.05, face_detected=True, ear=0.12, mar=0.12)
    assert snap_closed["eye_state"] == "CLOSED"
    assert snap_closed["total_blinks"] == 0  # Not counted until reopened!
    assert snap_closed["alarm_active"] is False

    # Reopen
    snap_open = _step_series(m, 1.30, 2.0, 0.05, face_detected=True, ear=0.32, mar=0.12)
    assert snap_open["total_blinks"] == 1
    assert snap_open["total_closure_cycles"] == 1
    assert snap_open["long_closure_count"] == 0
    assert snap_open["alarm_active"] is False
    assert 200 <= snap_open["avg_blink_duration_ms"] <= 320


# ---------------------------------------------------------------------------
# 3. 1s Yellow, 2s Red + Beep, 3s Emergency & Immediate Clear
# ---------------------------------------------------------------------------
def test_prolonged_closure_escalation_and_immediate_stop():
    m = FatigueMonitor()
    _step_series(m, 0.0, 1.0, 0.05, face_detected=True, ear=0.30, mar=0.12)

    # 1.1s closed -> Yellow warning (level 1), no continuous alarm yet
    s1 = _step_series(m, 1.05, 2.15, 0.05, face_detected=True, ear=0.11, mar=0.12)
    assert s1["alert_level"] == 1
    assert s1["mesh_color"] == "yellow"
    assert s1["alarm_active"] is False
    assert s1["total_closure_cycles"] == 0  # Still closed — must NOT increment yet!

    # 2.2s closed -> Red warning (level 2) + continuous alarm
    s2 = _step_series(m, 2.20, 3.25, 0.05, face_detected=True, ear=0.11, mar=0.12)
    assert s2["alert_level"] == 2
    assert s2["mesh_color"] == "red"
    assert s2["alarm_active"] is True
    assert "WAKE UP" in s2["primary_message"]
    assert s2["total_closure_cycles"] == 0  # Still closed!

    # 3.2s closed -> Emergency warning (level 3)
    s3 = _step_series(m, 3.30, 4.25, 0.05, face_detected=True, ear=0.11, mar=0.12)
    assert s3["alert_level"] == 3
    assert s3["status_label"] == "EMERGENCY"
    assert s3["fatigue_score"] >= 81.0

    # Reopen eyes -> Alarm stops IMMEDIATELY & cycle counts ONCE
    s_open = m.update(now=4.35, face_detected=True, ear=0.32, mar=0.12)
    assert s_open["alarm_active"] is False
    assert s_open["current_closure_ms"] == 0
    assert s_open["total_closure_cycles"] == 1
    assert s_open["long_closure_count"] == 1
    assert any(a["code"] == "ALARM_CLEARED" for a in s_open["alerts"])


def test_multiple_eye_closure_cycles():
    m = FatigueMonitor()
    t = 0.0
    _step_series(m, t, t + 0.5, 0.05, face_detected=True, ear=0.30, mar=0.10)
    t += 0.55

    # 3 normal blinks + 1 long 1.3s closure = 4 total cycles
    for dur in (0.20, 0.25, 0.30, 1.30):
        _step_series(m, t, t + dur, 0.05, face_detected=True, ear=0.11, mar=0.10)
        t += dur + 0.05
        _step_series(m, t, t + 0.45, 0.05, face_detected=True, ear=0.31, mar=0.10)
        t += 0.50

    snap = m.get_snapshot(now=t)
    assert snap["total_closure_cycles"] == 4
    assert snap["total_blinks"] == 3
    assert snap["long_closure_count"] == 1
    assert snap["longest_closure_ms"] >= 1200


# ---------------------------------------------------------------------------
# 4. Yawn Detection & Anti-Talking Filter
# ---------------------------------------------------------------------------
def test_talking_ignored_and_three_yawns_trigger_warning():
    m = FatigueMonitor()
    t = 0.0
    _step_series(m, t, t + 1.0, 0.05, face_detected=True, ear=0.30, mar=0.15)
    t += 1.05

    # Brief mouth opening (0.4s talking) -> must NOT count as yawn
    _step_series(m, t, t + 0.40, 0.05, face_detected=True, ear=0.30, mar=0.68)
    t += 0.45
    snap = _step_series(m, t, t + 0.50, 0.05, face_detected=True, ear=0.30, mar=0.15)
    assert snap["total_yawns"] == 0
    t += 0.55

    # 3 sustained yawns (>= 1.5s each) inside 60s
    for i in range(3):
        snap_y = _step_series(m, t, t + 1.60, 0.05, face_detected=True, ear=0.30, mar=0.74)
        # Holding mouth open longer must still only count ONCE per yawn
        assert snap_y["total_yawns"] == i + 1
        t += 1.65
        snap = _step_series(m, t, t + 1.00, 0.05, face_detected=True, ear=0.30, mar=0.15)
        t += 1.05

    assert snap["total_yawns"] == 3
    assert snap["yawn_fatigue_alert"] is True
    assert "YAWNING DETECTED" in snap["primary_message"]


# ---------------------------------------------------------------------------
# 5. Missing Face & Looking Away Safety
# ---------------------------------------------------------------------------
def test_missing_face_never_counts_as_closed_eyes():
    m = FatigueMonitor()
    _step_series(m, 0.0, 2.0, 0.1, face_detected=True, ear=0.31, mar=0.12)
    snap = _step_series(m, 2.1, 7.0, 0.1, face_detected=False, ear=None, mar=None)

    assert snap["eye_state"] == "NO_FACE"
    assert snap["current_closure_ms"] == 0
    assert snap["alarm_active"] is False
    assert snap["perclos_pct"] == 0.0
    assert snap["long_closure_count"] == 0
    assert "TRACKING LOST" in snap["primary_message"]


def test_looking_away_pauses_eye_alarm():
    m = FatigueMonitor()
    _step_series(m, 0.0, 1.0, 0.1, face_detected=True, ear=0.31, mar=0.12, head_yaw=0.0)
    # Turn head 45° sideways for 3s with distorted low EAR
    snap = _step_series(m, 1.1, 4.1, 0.1, face_detected=True, ear=0.10, mar=0.12, head_yaw=45.0)
    assert snap["looking_away"] is True
    assert snap["alarm_active"] is False
    assert snap["eye_state"] == "LOOKING_AWAY"
    assert "LOOKING AWAY" in snap["primary_message"]


# ---------------------------------------------------------------------------
# 6. Night Mode Enhancement & Brightness
# ---------------------------------------------------------------------------
def test_low_light_detection_and_clahe_gamma_enhancement():
    dark_frame = np.full((240, 320, 3), 22, dtype=np.uint8)
    # Add mild facial-like contrast pattern
    dark_frame[80:160, 110:210] = 38
    before = measure_brightness(dark_frame)
    enhanced = apply_night_enhancement(dark_frame, before)
    after = measure_brightness(enhanced)

    assert before < 30.0
    assert after > before + 25.0  # Significant shadow brightening!
    assert enhanced.shape == dark_frame.shape

    m = FatigueMonitor()
    snap = m.update(
        now=1.0,
        face_detected=True,
        ear=0.30,
        mar=0.12,
        brightness=before,
        night_mode_active=True,
        insufficient_light=True,
    )
    assert snap["insufficient_light"] is True
    assert any(a["code"] == "LOW_LIGHT" for a in snap["alerts"])


# ---------------------------------------------------------------------------
# 7. Personal Calibration, History, Reset, CSV & Report Export
# ---------------------------------------------------------------------------
def test_personal_calibration():
    m = FatigueMonitor()
    m.start_calibration(now=0.0)
    _step_series(m, 0.05, 3.2, 0.1, face_detected=True, ear=0.34, mar=0.12)
    snap = m.get_snapshot(now=3.2)
    assert snap["calibration"]["calibrated"] is True
    assert pytest.approx(snap["config"]["ear_threshold"], abs=0.01) == round(0.34 * 0.72, 3)


def test_history_csv_export_and_reset():
    m = FatigueMonitor()
    _step_series(m, 0.0, 5.0, 0.1, face_detected=True, ear=0.31, mar=0.15)
    snap = m.get_snapshot(now=5.0)
    assert len(snap["history"]) >= 10

    csv_text = m.export_csv()
    rows = list(csv.reader(io.StringIO(csv_text)))
    assert rows[0][0] == "timestamp"
    assert len(rows) > 10

    report = m.build_session_report()
    assert report["recorded_samples"] >= 10
    assert "not a certified" in report["disclaimer"].lower()

    m.reset(now=10.0)
    after = m.get_snapshot(now=10.0)
    assert after["total_blinks"] == 0
    assert after["total_closure_cycles"] == 0
    assert after["total_yawns"] == 0
    assert after["sample_count"] == 0
    assert len(after["history"]) == 0


# ---------------------------------------------------------------------------
# 8. Flask Routes & API Integration
# ---------------------------------------------------------------------------
def test_flask_routes_and_apis():
    app = create_app()
    client = app.test_client()

    assert client.get("/").status_code == 200
    assert b"Cambridge Institute of Technology" in client.get("/").data
    assert b"Gopal" in client.get("/").data
    assert b"Harshit" in client.get("/").data
    assert b"Sanket" in client.get("/").data

    dash = client.get("/dashboard")
    assert dash.status_code == 200
    assert b"chartEar" in dash.data
    assert b"chartFatigue" in dash.data

    health = client.get("/api/health").get_json()
    assert health["ok"] is True
    assert health["model_present"] is True

    status = client.get("/api/status").get_json()
    assert "fatigue_score" in status
    assert "history" in status

    r_mesh = client.post("/api/mesh", json={"enabled": False}).get_json()
    assert r_mesh["show_mesh"] is False
    r_mesh2 = client.post("/api/mesh", json={"enabled": True}).get_json()
    assert r_mesh2["show_mesh"] is True

    r_nm = client.post("/api/night_mode", json={"mode": "on"}).get_json()
    assert r_nm["night_mode"] == "on"
    st_nm = client.get("/api/status").get_json()
    assert st_nm["night_mode_setting"] == "on"
    assert st_nm["config"]["night_mode"] == "on"
    assert st_nm["night_mode_active"] is True
    assert client.get("/favicon.ico").status_code == 200

    r_cfg = client.post("/api/settings", json={"ear_threshold": 0.23}).get_json()
    assert r_cfg["config"]["ear_threshold"] == 0.23

    r_reset = client.post("/api/reset").get_json()
    assert r_reset["ok"] is True

    r_csv = client.get("/api/export/csv")
    assert r_csv.status_code == 200
    assert "text/csv" in r_csv.content_type

    r_rep = client.get("/api/export/report")
    assert r_rep.status_code == 200
    data = json.loads(r_rep.data)
    assert "summary" in data

    # Calibration requires active webcam stream
    r_cal = client.post("/api/calibrate")
    assert r_cal.status_code == 400


# ---------------------------------------------------------------------------
# 9. MediaPipe Model Load Smoke Test
# ---------------------------------------------------------------------------
def test_mediapipe_face_landmarker_loads_and_runs():
    model_path = PROJECT_ROOT / "models" / "face_landmarker.task"
    assert model_path.exists()
    backend = _LandmarkBackend(model_path)
    try:
        assert backend.mode in ("tasks", "solutions")
        assert len(backend.connections) > 100
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        result = backend.detect(blank, 0.1)
        assert result is None  # No face in blank image
    finally:
        backend.close()
