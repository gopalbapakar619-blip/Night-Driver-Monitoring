"""
app.py — Flask backend for the Night Driver Monitoring System.

Serves:
  - /             Project presentation & documentation site
  - /dashboard    Real-time automotive driver monitoring dashboard
  - /video_feed   Live MJPEG webcam stream with facial mesh overlay
  - /api/*        REST endpoints for controls, calibration, telemetry, and reports

Port: 8000 (avoids macOS AirPlay Receiver conflict on port 5000).
"""

from __future__ import annotations

import atexit
import json
import os
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

from flask import Flask, Response, jsonify, render_template, request

from detector import DriverMonitoringPipeline
from fatigue import FatigueMonitor

BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)


class OptionalArduinoBridge:
    """
    Optional USB-serial bridge to an Arduino running arduino/driver_alert.ino.
    Runs safely as a no-op if pyserial is unavailable or no port is connected.
    """

    def __init__(self, port: Optional[str] = None, baud: int = 9600) -> None:
        self._lock = threading.Lock()
        self.port: Optional[str] = port or None
        self.baud: int = baud
        self._serial = None
        self._last_sent: Optional[str] = None
        self.status_message: str = "Optional hardware not connected"
        if self.port:
            self.connect(self.port)

    def connect(self, port: str) -> Tuple[bool, str]:
        port = (port or "").strip()
        if not port:
            self.disconnect()
            return True, "Arduino disconnected."
        try:
            import serial  # type: ignore
        except ImportError:
            self.status_message = "pyserial not installed (optional)"
            return False, "Optional dependency 'pyserial' is not installed. Run: pip install pyserial"

        with self._lock:
            self._close_locked()
            try:
                self._serial = serial.Serial(port, self.baud, timeout=1)
                self.port = port
                self._last_sent = None
                self.status_message = f"Connected on {port}"
                return True, self.status_message
            except Exception as exc:
                self.port = None
                self.status_message = f"Connection failed: {exc}"
                return False, self.status_message

    def disconnect(self) -> None:
        with self._lock:
            self._close_locked()
            self.port = None
            self.status_message = "Optional hardware not connected"

    def _close_locked(self) -> None:
        if self._serial is not None:
            try:
                self._serial.write(b"0")
                self._serial.close()
            except Exception:
                pass
            self._serial = None

    def send_level(self, alert_level: int) -> None:
        code = str(max(0, min(3, int(alert_level))))
        with self._lock:
            if self._serial is None or code == self._last_sent:
                return
            try:
                self._serial.write(code.encode("ascii"))
                self._last_sent = code
            except Exception as exc:
                self.status_message = f"Serial write error: {exc}"
                self._close_locked()

    def get_info(self) -> Dict:
        return {
            "connected": self._serial is not None,
            "port": self.port,
            "status": self.status_message,
        }


def create_app(pipeline_instance: Optional[DriverMonitoringPipeline] = None) -> Flask:
    application = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )
    application.config["JSON_SORT_KEYS"] = False

    monitor = pipeline_instance.monitor if pipeline_instance else FatigueMonitor()
    pipeline = pipeline_instance or DriverMonitoringPipeline(monitor=monitor)
    arduino = OptionalArduinoBridge(port=os.environ.get("ARDUINO_PORT"))

    application.extensions["monitor"] = monitor
    application.extensions["pipeline"] = pipeline
    application.extensions["arduino"] = arduino

    # ------------------------------------------------------------------
    # Page Routes
    # ------------------------------------------------------------------
    @application.route("/")
    def index():
        snap = pipeline.get_status()
        return render_template("index.html", initial_status=snap)

    @application.route("/dashboard")
    def dashboard():
        return render_template("dashboard.html")

    # ------------------------------------------------------------------
    # MJPEG Video Stream
    # ------------------------------------------------------------------
    @application.route("/video_feed")
    def video_feed():
        def generate():
            while True:
                frame_bytes = pipeline.get_latest_jpeg()
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Cache-Control: no-cache\r\n\r\n"
                    + frame_bytes
                    + b"\r\n"
                )
                time.sleep(0.033 if pipeline.is_running else 0.2)

        return Response(
            generate(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    # ------------------------------------------------------------------
    # Telemetry & Control APIs
    # ------------------------------------------------------------------
    @application.route("/api/health")
    def api_health():
        return jsonify({
            "ok": True,
            "service": "Night Driver Monitoring System",
            "model_present": (BASE_DIR / "models" / "face_landmarker.task").exists(),
            "monitoring": pipeline.is_running,
        })

    @application.route("/api/status")
    def api_status():
        status = pipeline.get_status()
        arduino.send_level(status.get("alert_level", 0) if status.get("is_running") else 0)
        status["arduino"] = arduino.get_info()
        return jsonify(status)

    @application.route("/api/start", methods=["POST"])
    def api_start():
        ok, message = pipeline.start()
        return jsonify({"ok": ok, "message": message, "is_running": pipeline.is_running}), (200 if ok else 503)

    @application.route("/api/stop", methods=["POST"])
    def api_stop():
        ok, message = pipeline.stop()
        arduino.send_level(0)
        return jsonify({"ok": ok, "message": message, "is_running": pipeline.is_running})

    @application.route("/api/reset", methods=["POST"])
    def api_reset():
        monitor.reset(now=time.monotonic(), keep_config=True)
        # Keep the refreshed snapshot immediately visible even while stopped
        with pipeline._lock:
            pipeline._latest_snapshot = monitor.get_snapshot()
        arduino.send_level(0)
        return jsonify({"ok": True, "message": "All counters, timers, and session history reset."})

    @application.route("/api/mesh", methods=["POST"])
    def api_mesh():
        data = request.get_json(silent=True) or {}
        if "enabled" in data:
            enabled = pipeline.set_show_mesh(bool(data["enabled"]))
        else:
            enabled = pipeline.set_show_mesh(not pipeline.show_mesh)
        return jsonify({"ok": True, "show_mesh": enabled})

    @application.route("/favicon.ico")
    def favicon():
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
            '<rect width="32" height="32" rx="7" fill="#ffffff" stroke="#dc2626" stroke-width="2"/>'
            '<path d="M5 16s4-7 11-7 11 7 11 7-4 7-11 7-11-7-11-7z" fill="none" stroke="#dc2626" stroke-width="2.2"/>'
            '<circle cx="16" cy="16" r="3.5" fill="#b91c1c"/></svg>'
        )
        return Response(svg, mimetype="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})

    @application.route("/api/night_mode", methods=["POST"])
    def api_night_mode():
        data = request.get_json(silent=True) or {}
        mode = str(data.get("mode", "auto")).lower()
        if mode not in ("auto", "on", "off"):
            return jsonify({"ok": False, "message": "Mode must be 'auto', 'on', or 'off'."}), 400
        cfg = monitor.update_config({"night_mode": mode})
        with pipeline._lock:
            pipeline._latest_snapshot = monitor.get_snapshot()
        return jsonify({"ok": True, "night_mode": cfg["night_mode"], "config": cfg})

    @application.route("/api/calibrate", methods=["POST"])
    def api_calibrate():
        if not pipeline.is_running:
            return jsonify({
                "ok": False,
                "message": "Start webcam monitoring first before calibrating.",
            }), 400
        monitor.start_calibration(now=time.monotonic())
        return jsonify({
            "ok": True,
            "message": "Calibration started. Look straight ahead with eyes open for 3 seconds.",
        })

    @application.route("/api/settings", methods=["POST"])
    def api_settings():
        data = request.get_json(silent=True) or {}
        cfg = monitor.update_config(data)
        with pipeline._lock:
            pipeline._latest_snapshot = monitor.get_snapshot()
        return jsonify({"ok": True, "config": cfg})

    @application.route("/api/arduino", methods=["POST"])
    def api_arduino():
        data = request.get_json(silent=True) or {}
        action = str(data.get("action", "connect"))
        if action == "disconnect":
            arduino.disconnect()
            return jsonify({"ok": True, "arduino": arduino.get_info()})
        port = str(data.get("port", "")).strip()
        ok, message = arduino.connect(port)
        return jsonify({"ok": ok, "message": message, "arduino": arduino.get_info()})

    # ------------------------------------------------------------------
    # Export Session Data (Real Measurements Only)
    # ------------------------------------------------------------------
    @application.route("/api/export/csv")
    def api_export_csv():
        csv_text = monitor.export_csv()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"ndms_session_{stamp}.csv"
        if monitor.session_samples:
            try:
                (REPORTS_DIR / filename).write_text(csv_text, encoding="utf-8")
            except OSError:
                pass
        return Response(
            csv_text,
            mimetype="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @application.route("/api/export/report")
    def api_export_report():
        report = monitor.build_session_report()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"ndms_report_{stamp}.json"
        body = json.dumps(report, indent=2)
        if monitor.session_samples:
            try:
                (REPORTS_DIR / filename).write_text(body, encoding="utf-8")
            except OSError:
                pass
        return Response(
            body,
            mimetype="application/json",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @application.route("/api/session_summary")
    def api_session_summary():
        """Used by the presentation website to display actual session results."""
        return jsonify(monitor.build_session_report())

    return application


app = create_app()


def _cleanup() -> None:
    try:
        app.extensions["arduino"].disconnect()
    except Exception:
        pass
    try:
        app.extensions["pipeline"].shutdown()
    except Exception:
        pass


atexit.register(_cleanup)


def _handle_signal(signum, frame) -> None:
    _cleanup()
    sys.exit(0)


if __name__ == "__main__":
    import argparse
    import webbrowser

    parser = argparse.ArgumentParser(description="Night Driver Monitoring System (Local Flask Server)")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"), help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")), help="Bind port (default: 8000)")
    parser.add_argument("--camera", type=int, default=int(os.environ.get("CAMERA_INDEX", "0")), help="Webcam index (default: 0)")
    parser.add_argument("--arduino-port", default=os.environ.get("ARDUINO_PORT", ""), help="Optional Arduino serial port")
    parser.add_argument("--open-browser", action="store_true", help="Open dashboard in default browser after launch")
    args = parser.parse_args()

    app.extensions["pipeline"].camera_index = args.camera
    if args.arduino_port:
        app.extensions["arduino"].connect(args.arduino_port)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    url_root = f"http://{args.host}:{args.port}/"
    url_dash = f"http://{args.host}:{args.port}/dashboard"

    if args.open_browser:
        def _open_later() -> None:
            time.sleep(1.2)
            try:
                webbrowser.open(url_dash)
            except Exception:
                pass
        threading.Thread(target=_open_later, daemon=True).start()

    print("=" * 60)
    print("  Night Driver Monitoring System (100% Local & Offline)")
    print(f"  Presentation Site : {url_root}")
    print(f"  Live Dashboard    : {url_dash}")
    print(f"  Webcam Index      : {args.camera}")
    print("=" * 60)
    app.run(host=args.host, port=args.port, debug=False, threaded=True, use_reloader=False)
