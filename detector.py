"""
detector.py — Real-time webcam capture, Night Mode (CLAHE + gamma correction),
MediaPipe Face Landmarker (Tasks API + legacy FaceMesh fallback), EAR/MAR
calculation, 6-point PnP head pose estimation, and automotive-style mesh overlay.

Privacy Guarantee:
All video frames are processed strictly in local memory. No facial images or
video frames are written to disk.
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from fatigue import FatigueMonitor

# MediaPipe canonical landmark indices (468 / 478-point topology)
# Eye landmarks ordered: [p1(outer), p2(upper1), p3(upper2), p4(inner), p5(lower2), p6(lower1)]
LEFT_EYE_EAR_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_EAR_IDX = [362, 385, 387, 263, 373, 380]

# Eye contour polygons for clean highlighting
LEFT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

# Eyebrow, nose, and lip contours
LEFT_EYEBROW_CONTOUR = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
RIGHT_EYEBROW_CONTOUR = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
NOSE_BRIDGE = [168, 6, 197, 195, 5, 4, 1]
NOSE_WING = [98, 97, 2, 326, 327]

# Inner lip landmarks for MAR (robust against closed-mouth lip thickness)
# Vertical pairs: (13, 14), (82, 87), (312, 317); horizontal corners: (78, 308)
MAR_VERT_PAIRS = [(13, 14), (82, 87), (312, 317)]
MAR_CORNERS = (78, 308)

OUTER_LIP_CONTOUR = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
INNER_LIP_CONTOUR = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]

# 6-point canonical 3D head model for solvePnP head pose estimation (mm)
HEAD_POSE_IDX = [1, 152, 33, 263, 61, 291]  # nose tip, chin, eye corners, mouth corners
HEAD_POSE_MODEL_3D = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, -63.6, -12.5),      # Chin
        (-43.3, 32.7, -26.0),     # Left eye outer corner
        (43.3, 32.7, -26.0),      # Right eye outer corner
        (-28.9, -28.9, -24.1),    # Left mouth corner
        (28.9, -28.9, -24.1),     # Right mouth corner
    ],
    dtype=np.float64,
)

# Color palette (BGR for OpenCV)
BGR_COLORS = {
    "green": (129, 185, 16),      # #10b981
    "yellow": (11, 158, 245),     # #f59e0b
    "red": (68, 68, 239),         # #ef4444
    "cyan": (212, 182, 6),        # #06b6d4
    "muted": (156, 163, 175),
}


def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def compute_ear(points: Sequence[Tuple[float, float]], indices: Sequence[int]) -> float:
    """
    Eye Aspect Ratio (Soukupová & Čech, 2016):
        EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
    """
    p1, p2, p3, p4, p5, p6 = [points[i] for i in indices]
    horiz = euclidean_distance(p1, p4)
    if horiz <= 1e-6:
        return 0.0
    vert1 = euclidean_distance(p2, p6)
    vert2 = euclidean_distance(p3, p5)
    return (vert1 + vert2) / (2.0 * horiz)


def compute_mar(points: Sequence[Tuple[float, float]]) -> float:
    """
    Mouth Aspect Ratio using inner lip landmarks:
        MAR = (||13-14|| + ||82-87|| + ||312-317||) / (3 * ||78-308||)
    """
    left_c = points[MAR_CORNERS[0]]
    right_c = points[MAR_CORNERS[1]]
    horiz = euclidean_distance(left_c, right_c)
    if horiz <= 1e-6:
        return 0.0
    vert_sum = sum(euclidean_distance(points[a], points[b]) for a, b in MAR_VERT_PAIRS)
    return vert_sum / (3.0 * horiz)


def measure_brightness(frame_bgr: np.ndarray) -> float:
    """Estimate mean ambient luminance (0-255) from the Y channel in YCrCb."""
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    return float(np.mean(ycrcb[:, :, 0]))


def apply_night_enhancement(frame_bgr: np.ndarray, brightness: float) -> np.ndarray:
    """
    Enhance low-light frames using adaptive gamma correction (LUT) + CLAHE
    on the Y luminance channel to boost facial landmark visibility without
    distorting color balance.
    """
    # Map darker brightness to stronger gamma boost (1.35 to 2.25)
    if brightness < 35:
        gamma = 2.25
    elif brightness < 55:
        gamma = 1.85
    elif brightness < 80:
        gamma = 1.50
    else:
        gamma = 1.25

    inv_gamma = 1.0 / gamma
    lut = np.array([((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)], dtype=np.uint8)
    gamma_corrected = cv2.LUT(frame_bgr, lut)

    ycrcb = cv2.cvtColor(gamma_corrected, cv2.COLOR_BGR2YCrCb)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    ycrcb[:, :, 0] = clahe.apply(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def estimate_head_pose(points_px: Sequence[Tuple[float, float]], width: int, height: int) -> Tuple[float, float, float]:
    """
    Estimate approximate (yaw, pitch, roll) in degrees using 6-point solvePnP.
    """
    try:
        image_points = np.array([points_px[i] for i in HEAD_POSE_IDX], dtype=np.float64)
        focal_length = float(width)
        center = (width / 2.0, height / 2.0)
        camera_matrix = np.array(
            [[focal_length, 0.0, center[0]], [0.0, focal_length, center[1]], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        success, rvec, tvec = cv2.solvePnP(
            HEAD_POSE_MODEL_3D,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return 0.0, 0.0, 0.0

        rmat, _ = cv2.Rodrigues(rvec)
        # Decompose rotation matrix into Euler angles
        sy = math.sqrt(rmat[0, 0] * rmat[0, 0] + rmat[1, 0] * rmat[1, 0])
        singular = sy < 1e-6
        if not singular:
            pitch = math.degrees(math.atan2(rmat[2, 1], rmat[2, 2]))
            yaw = math.degrees(math.atan2(-rmat[2, 0], sy))
            roll = math.degrees(math.atan2(rmat[1, 0], rmat[0, 0]))
        else:
            pitch = math.degrees(math.atan2(-rmat[1, 2], rmat[1, 1]))
            yaw = math.degrees(math.atan2(-rmat[2, 0], sy))
            roll = 0.0

        # Normalize pitch around 0 degrees (OpenCV coordinate frame can flip ±180)
        if pitch > 90:
            pitch -= 180
        elif pitch < -90:
            pitch += 180

        return round(yaw, 1), round(pitch, 1), round(roll, 1)
    except cv2.error:
        return 0.0, 0.0, 0.0


def _default_model_path() -> Path:
    return Path(__file__).resolve().parent / "models" / "face_landmarker.task"


class _LandmarkBackend:
    """Wrapper supporting MediaPipe Tasks FaceLandmarker and legacy FaceMesh."""

    def __init__(self, model_path: Path) -> None:
        self.mode = "none"
        self._landmarker = None
        self._connections: List[Tuple[int, int]] = []
        self._last_ts_ms: int = 0
        self._mp = None

        import mediapipe as mp

        self._mp = mp

        # Preferred: MediaPipe Tasks FaceLandmarker (compatible with MediaPipe 0.10.x & 1.x)
        if hasattr(mp, "tasks") and model_path.exists():
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            options = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
                min_tracking_confidence=0.45,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
            self.mode = "tasks"
            if hasattr(vision, "FaceLandmarksConnections"):
                self._connections = [
                    (c.start, c.end)
                    for c in vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
                ]
            return

        # Fallback: Legacy mp.solutions.face_mesh (older MediaPipe versions)
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self._landmarker = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            self.mode = "solutions"
            self._connections = list(mp.solutions.face_mesh.FACEMESH_TESSELATION)
            return

        raise RuntimeError(
            f"MediaPipe Face Landmarker model missing at {model_path}. "
            "Run start.sh or download face_landmarker.task into models/."
        )

    @property
    def connections(self) -> List[Tuple[int, int]]:
        return self._connections

    def detect(self, frame_rgb: np.ndarray, timestamp_s: float) -> Optional[List[Tuple[float, float]]]:
        """Return normalized (x, y) landmark list for primary face, or None."""
        if self.mode == "tasks":
            ts_ms = max(self._last_ts_ms + 1, int(timestamp_s * 1000))
            self._last_ts_ms = ts_ms
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)
            result = self._landmarker.detect_for_video(mp_image, ts_ms)
            if not result.face_landmarks:
                return None
            return [(lm.x, lm.y) for lm in result.face_landmarks[0]]

        if self.mode == "solutions":
            result = self._landmarker.process(frame_rgb)
            if not result.multi_face_landmarks:
                return None
            return [(lm.x, lm.y) for lm in result.multi_face_landmarks[0].landmark]

        return None

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None


class DriverMonitoringPipeline:
    """
    Coordinates live webcam capture, image enhancement, MediaPipe inference,
    FatigueMonitor updates, mesh rendering, and clean resource shutdown.
    """

    def __init__(
        self,
        monitor: Optional[FatigueMonitor] = None,
        camera_index: Optional[int] = None,
        model_path: Optional[Path] = None,
    ) -> None:
        self.monitor = monitor or FatigueMonitor()
        self.camera_index = int(os.environ.get("CAMERA_INDEX", "0")) if camera_index is None else camera_index
        self.model_path = model_path or _default_model_path()

        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._cap: Optional[cv2.VideoCapture] = None
        self._backend: Optional[_LandmarkBackend] = None

        self.is_running: bool = False
        self.show_mesh: bool = True
        self.fps: float = 0.0
        self.camera_error: Optional[str] = None
        self.backend_mode: str = "uninitialized"
        self.night_mode_active: bool = False

        self._latest_jpeg: Optional[bytes] = None
        self._latest_snapshot: Dict = self.monitor.get_snapshot()

        # Pre-generate clean standby canvas
        self._standby_jpeg = self._render_status_frame(
            "STANDBY",
            "Click 'Start Monitoring' to activate your webcam",
            "All processing stays local — no facial images are saved.",
            accent="cyan",
        )

    # ------------------------------------------------------------------
    # Public Controls
    # ------------------------------------------------------------------
    def start(self) -> Tuple[bool, str]:
        with self._lock:
            if self.is_running:
                return True, "Monitoring is already running."
            self.camera_error = None
            self._stop_event.clear()

            # Initialize backend first so missing model fails clearly
            try:
                if self._backend is None:
                    self._backend = _LandmarkBackend(self.model_path)
                    self.backend_mode = self._backend.mode
            except Exception as exc:
                self.camera_error = f"Model initialization failed: {exc}"
                self._latest_jpeg = self._render_status_frame(
                    "MODEL ERROR",
                    str(exc),
                    "Ensure models/face_landmarker.task exists and MediaPipe is installed.",
                    accent="red",
                )
                return False, self.camera_error

            # Open webcam
            cap = self._open_camera(self.camera_index)
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                self.camera_error = (
                    "Unable to access webcam. On macOS, grant Camera permission in "
                    "System Settings → Privacy & Security → Camera for Terminal / VS Code, "
                    "and close other apps using the camera."
                )
                self._latest_jpeg = self._render_status_frame(
                    "CAMERA UNAVAILABLE",
                    "Could not open webcam index " + str(self.camera_index),
                    "macOS: Check Privacy & Security → Camera permissions, then retry.",
                    accent="red",
                )
                return False, self.camera_error

            self._cap = cap
            self.is_running = True
            self.monitor.reset(now=time.monotonic(), keep_config=True)
            self._thread = threading.Thread(target=self._capture_loop, name="ndms-camera", daemon=True)
            self._thread.start()
            return True, "Monitoring started."

    def stop(self) -> Tuple[bool, str]:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.5)
        self._release_camera()
        with self._lock:
            self.is_running = False
            self.fps = 0.0
            self._latest_jpeg = self._standby_jpeg
        return True, "Monitoring stopped and webcam released."

    def shutdown(self) -> None:
        self.stop()
        with self._lock:
            if self._backend is not None:
                self._backend.close()
                self._backend = None

    def set_show_mesh(self, enabled: bool) -> bool:
        with self._lock:
            self.show_mesh = bool(enabled)
            return self.show_mesh

    def get_latest_jpeg(self) -> bytes:
        with self._lock:
            return self._latest_jpeg or self._standby_jpeg

    def get_status(self) -> Dict:
        with self._lock:
            snap = dict(self._latest_snapshot) if self._latest_snapshot else self.monitor.get_snapshot()
        snap["config"] = self.monitor.config.to_dict()
        snap["night_mode_setting"] = self.monitor.config.night_mode
        if not self.is_running:
            snap["night_mode_active"] = self.monitor.config.night_mode == "on"
        snap["is_running"] = self.is_running
        snap["show_mesh"] = self.show_mesh
        snap["fps"] = round(self.fps, 1)
        snap["camera_index"] = self.camera_index
        snap["camera_error"] = self.camera_error
        snap["backend_mode"] = self.backend_mode
        return snap

    # ------------------------------------------------------------------
    # Camera Helpers
    # ------------------------------------------------------------------
    def _open_camera(self, index: int) -> Optional[cv2.VideoCapture]:
        # Prefer AVFoundation on macOS for fast startup & reliable permissions
        backends = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY] if sys.platform == "darwin" else [cv2.CAP_ANY]
        for api in backends:
            cap = cv2.VideoCapture(index, api)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap
            if cap is not None:
                cap.release()
        return None

    def _release_camera(self) -> None:
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None

    # ------------------------------------------------------------------
    # Main Real-Time Capture & Inference Loop
    # ------------------------------------------------------------------
    def _capture_loop(self) -> None:
        prev_time = time.monotonic()
        fps_smooth = 0.0
        consecutive_failures = 0

        while not self._stop_event.is_set():
            cap = self._cap
            if cap is None:
                break

            ret, frame = cap.read()
            if not ret or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= 25:
                    with self._lock:
                        self.camera_error = "Lost connection to webcam stream."
                        self._latest_jpeg = self._render_status_frame(
                            "CAMERA DISCONNECTED",
                            "Stopped receiving frames from the webcam.",
                            "Check camera connection and click Start Monitoring.",
                            accent="red",
                        )
                    break
                time.sleep(0.03)
                continue
            consecutive_failures = 0

            # Mirror frame horizontally for natural selfie view
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            if w > 960:
                scale = 960.0 / w
                frame = cv2.resize(frame, (960, int(h * scale)), interpolation=cv2.INTER_AREA)
                h, w = frame.shape[:2]

            now = time.monotonic()
            dt = max(now - prev_time, 1e-4)
            prev_time = now
            inst_fps = 1.0 / dt
            fps_smooth = inst_fps if fps_smooth == 0.0 else (0.85 * fps_smooth + 0.15 * inst_fps)

            # Night Mode detection & adaptive enhancement
            brightness = measure_brightness(frame)
            nm_setting = self.monitor.config.night_mode
            if nm_setting == "on":
                self.night_mode_active = True
            elif nm_setting == "off":
                self.night_mode_active = False
            else:
                # Auto mode with hysteresis to avoid flicker
                th = self.monitor.config.night_brightness_threshold
                if not self.night_mode_active and brightness < th:
                    self.night_mode_active = True
                elif self.night_mode_active and brightness > (th + 12.0):
                    self.night_mode_active = False

            insufficient_light = brightness < self.monitor.config.insufficient_light_threshold
            processed = apply_night_enhancement(frame, brightness) if self.night_mode_active else frame

            # MediaPipe Face Landmarker inference
            rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
            landmarks_norm = self._backend.detect(rgb, now) if self._backend else None

            if landmarks_norm is not None and len(landmarks_norm) >= 468:
                points_px = [(lm[0] * w, lm[1] * h) for lm in landmarks_norm]
                left_ear = compute_ear(points_px, LEFT_EYE_EAR_IDX)
                right_ear = compute_ear(points_px, RIGHT_EYE_EAR_IDX)
                ear = (left_ear + right_ear) / 2.0
                mar = compute_mar(points_px)
                yaw, pitch, roll = estimate_head_pose(points_px, w, h)

                snapshot = self.monitor.update(
                    now=now,
                    face_detected=True,
                    ear=ear,
                    left_ear=left_ear,
                    right_ear=right_ear,
                    mar=mar,
                    head_yaw=yaw,
                    head_pitch=pitch,
                    head_roll=roll,
                    brightness=brightness,
                    night_mode_active=self.night_mode_active,
                    insufficient_light=insufficient_light,
                )

                if self.show_mesh:
                    self._draw_face_mesh(
                        processed,
                        points_px,
                        mesh_color=snapshot["mesh_color"],
                        is_yawning=snapshot["is_yawning"],
                        ear=ear,
                        mar=mar,
                    )
            else:
                points_px = None
                snapshot = self.monitor.update(
                    now=now,
                    face_detected=False,
                    brightness=brightness,
                    night_mode_active=self.night_mode_active,
                    insufficient_light=insufficient_light,
                )

            self._draw_minimal_hud(
                processed,
                fps=fps_smooth,
                snapshot=snapshot,
            )

            ok, buffer = cv2.imencode(".jpg", processed, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok:
                with self._lock:
                    self._latest_jpeg = buffer.tobytes()
                    self._latest_snapshot = snapshot
                    self.fps = fps_smooth

        self._release_camera()
        with self._lock:
            self.is_running = False
            self.fps = 0.0

    # ------------------------------------------------------------------
    # Rendering Helpers
    # ------------------------------------------------------------------
    def _draw_face_mesh(
        self,
        frame: np.ndarray,
        points_px: Sequence[Tuple[float, float]],
        *,
        mesh_color: str,
        is_yawning: bool,
        ear: float,
        mar: float,
    ) -> None:
        primary_bgr = BGR_COLORS.get(mesh_color, BGR_COLORS["green"])
        # Semi-transparent subtle full tessellation overlay
        mesh_layer = frame.copy()
        if self._backend and self._backend.connections:
            for start_idx, end_idx in self._backend.connections:
                if start_idx < len(points_px) and end_idx < len(points_px):
                    p1 = (int(points_px[start_idx][0]), int(points_px[start_idx][1]))
                    p2 = (int(points_px[end_idx][0]), int(points_px[end_idx][1]))
                    cv2.line(mesh_layer, p1, p2, primary_bgr, 1, cv2.LINE_AA)
        cv2.addWeighted(mesh_layer, 0.28, frame, 0.72, 0, frame)

        def draw_poly(indices: Sequence[int], color: Tuple[int, int, int], closed: bool = True, thickness: int = 2) -> None:
            pts = np.array(
                [[int(points_px[i][0]), int(points_px[i][1])] for i in indices if i < len(points_px)],
                dtype=np.int32,
            )
            if len(pts) >= 2:
                cv2.polylines(frame, [pts], closed, color, thickness, cv2.LINE_AA)

        # Eyebrows & nose
        draw_poly(LEFT_EYEBROW_CONTOUR, primary_bgr, closed=False, thickness=1)
        draw_poly(RIGHT_EYEBROW_CONTOUR, primary_bgr, closed=False, thickness=1)
        draw_poly(NOSE_BRIDGE, BGR_COLORS["cyan"], closed=False, thickness=1)
        draw_poly(NOSE_WING, BGR_COLORS["cyan"], closed=False, thickness=1)

        # Eyes (crisp highlight + key tracking dots)
        draw_poly(LEFT_EYE_CONTOUR, primary_bgr, closed=True, thickness=2)
        draw_poly(RIGHT_EYE_CONTOUR, primary_bgr, closed=True, thickness=2)
        for idx in LEFT_EYE_EAR_IDX + RIGHT_EYE_EAR_IDX:
            pt = (int(points_px[idx][0]), int(points_px[idx][1]))
            cv2.circle(frame, pt, 2, (255, 255, 255), -1, cv2.LINE_AA)

        # Iris center dots if refined landmarks (478 points) are available
        if len(points_px) >= 478:
            for iris_idx in (468, 473):
                pt = (int(points_px[iris_idx][0]), int(points_px[iris_idx][1]))
                cv2.circle(frame, pt, 3, BGR_COLORS["cyan"], 1, cv2.LINE_AA)

        # Mouth / lips (vivid amber when yawning)
        lip_color = BGR_COLORS["yellow"] if is_yawning else primary_bgr
        draw_poly(OUTER_LIP_CONTOUR, lip_color, closed=True, thickness=2 if is_yawning else 1)
        draw_poly(INNER_LIP_CONTOUR, lip_color, closed=True, thickness=2)

        for idx in [MAR_CORNERS[0], MAR_CORNERS[1], 13, 14, 82, 87, 312, 317]:
            pt = (int(points_px[idx][0]), int(points_px[idx][1]))
            cv2.circle(frame, pt, 2, (255, 255, 255), -1, cv2.LINE_AA)

        # Compact numerical readout near jaw/nose
        nose_tip = points_px[1]
        cv2.circle(frame, (int(nose_tip[0]), int(nose_tip[1])), 3, BGR_COLORS["cyan"], -1, cv2.LINE_AA)

    def _draw_minimal_hud(self, frame: np.ndarray, *, fps: float, snapshot: Dict) -> None:
        h, w = frame.shape[:2]
        color = BGR_COLORS.get(snapshot["mesh_color"], BGR_COLORS["green"])

        # Subtle automotive frame border glow on danger/emergency
        if snapshot["alert_level"] >= 2:
            cv2.rectangle(frame, (2, 2), (w - 3, h - 3), BGR_COLORS["red"], 6)
        elif snapshot["alert_level"] == 1:
            cv2.rectangle(frame, (2, 2), (w - 3, h - 3), BGR_COLORS["yellow"], 3)

        # Corner viewfinder brackets
        blen = 26
        pad = 16
        for (x, y, dx, dy) in [
            (pad, pad, 1, 1),
            (w - pad, pad, -1, 1),
            (pad, h - pad, 1, -1),
            (w - pad, h - pad, -1, -1),
        ]:
            cv2.line(frame, (x, y), (x + dx * blen, y), color, 2, cv2.LINE_AA)
            cv2.line(frame, (x, y), (x, y + dy * blen), color, 2, cv2.LINE_AA)

        # Calibration progress bar on frame
        cal = snapshot["calibration"]
        if cal["active"]:
            bar_w = int(w * 0.45)
            bx = (w - bar_w) // 2
            by = h - 42
            cv2.rectangle(frame, (bx, by), (bx + bar_w, by + 10), (30, 41, 59), -1)
            fill_w = int(bar_w * (cal["progress"] / 100.0))
            cv2.rectangle(frame, (bx, by), (bx + fill_w, by + 10), BGR_COLORS["cyan"], -1)
            cv2.putText(
                frame,
                f"CALIBRATING {cal['progress']:.0f}% - KEEP EYES OPEN & LOOK FORWARD",
                (bx, by - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (226, 232, 240),
                1,
                cv2.LINE_AA,
            )

        # Minimal top-left live chip on video feed
        ear_txt = f"{snapshot['ear']:.3f}" if snapshot["ear"] is not None else "--"
        mar_txt = f"{snapshot['mar']:.2f}" if snapshot["mar"] is not None else "--"
        hud_line = f"FPS {fps:4.1f}  |  EAR {ear_txt}  |  MAR {mar_txt}"
        overlay = frame.copy()
        cv2.rectangle(overlay, (24, 24), (355, 56), (11, 17, 32), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
        cv2.putText(frame, hud_line, (36, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (226, 232, 240), 1, cv2.LINE_AA)

        # Night Mode pill top-right
        if snapshot["night_mode_active"]:
            overlay2 = frame.copy()
            cv2.rectangle(overlay2, (w - 178, 24), (w - 24, 56), (11, 17, 32), -1)
            cv2.addWeighted(overlay2, 0.75, frame, 0.25, 0, frame)
            cv2.putText(
                frame,
                "NIGHT MODE ON",
                (w - 164, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                BGR_COLORS["cyan"],
                1,
                cv2.LINE_AA,
            )

    def _render_status_frame(self, title: str, subtitle: str, hint: str, accent: str = "cyan") -> bytes:
        canvas = np.zeros((540, 960, 3), dtype=np.uint8)
        # Subtle crisp white-to-blush gradient (BGR)
        for y in range(540):
            t = y / 540.0
            b = int(248 - t * 10)
            g = int(249 - t * 13)
            r = int(252 - t * 2)
            canvas[y, :] = (b, g, r)

        # Crimson brand accent for standby, amber/red for warnings
        col = (38, 38, 220) if accent in ("cyan", "red") else BGR_COLORS.get(accent, (38, 38, 220))
        cx, cy = 480, 226
        cv2.circle(canvas, (cx, cy), 48, (226, 226, 254), -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 48, col, 2, cv2.LINE_AA)
        # Simple camera lens glyph
        cv2.rectangle(canvas, (cx - 20, cy - 12), (cx + 12, cy + 12), col, 2, cv2.LINE_AA)
        pts = np.array([[cx + 12, cy - 6], [cx + 22, cy - 12], [cx + 22, cy + 12], [cx + 12, cy + 6]], np.int32)
        cv2.polylines(canvas, [pts], True, col, 2, cv2.LINE_AA)

        def put_centered(text: str, y_pos: int, scale: float, color_bgr: Tuple[int, int, int], thick: int = 1) -> None:
            size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            tx = max(20, (960 - size[0]) // 2)
            cv2.putText(canvas, text, (tx, y_pos), cv2.FONT_HERSHEY_SIMPLEX, scale, color_bgr, thick, cv2.LINE_AA)

        put_centered(title, 320, 0.92, (42, 23, 15), 2)
        put_centered(subtitle, 360, 0.56, (105, 85, 71), 1)
        put_centered(hint, 396, 0.46, col, 1)

        ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return buf.tobytes() if ok else b""
