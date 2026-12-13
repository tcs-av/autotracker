"""
AutoTrackingV1_5.py
====================
Cross-Platform Canon CR-N300 Auto-Tracking System (macOS / Linux / Windows)
using Canon XC Protocol (c.1.* commands, 10-10000 speed scale) with kinematic
hard-stop endstops, target-loss debounce, and detection-synced PD control.

Requirements:
    pip install ultralytics opencv-python requests torch
"""

from __future__ import annotations

import collections
import os
import signal
import threading
import time
from pathlib import Path
from typing import Optional

# Force TCP transport for RTSP before importing/opening VideoCapture
# Prevents UDP packet tearing across macOS, Linux, and Windows
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2
import requests
from requests.auth import HTTPDigestAuth
import torch
from ultralytics import YOLO


# =============================================================================
# CONFIGURATION CONSTANTS
# =============================================================================

class Settings:
    """Centralized configuration for camera, tracking, and model settings."""

    # 1. Camera & Network Setup
    CAMERA_IP = "192.168.2.163"
    RTSP_URL = "rtsp://admin:yourpassword@192.168.2.163/rtpstream/config1"

    # XC Protocol Settings
    XC_PORT = 80           # Default HTTP port (use 443 for HTTPS)
    XC_USERNAME = None     # Set to camera username if authentication is enabled
    XC_PASSWORD = None     # Set to camera password if authentication is enabled
    ENCODER_POLL_HZ = 30.0 # High-frequency polling for responsive endstop braking

    # 2. Tracking Deadband with Hysteresis (pixels from screen center)
    # Motor starts moving outside ENTER deadband and stops once inside EXIT deadband
    DEADBAND_ENTER_X = 120
    DEADBAND_EXIT_X = 80
    DEADBAND_ENTER_Y = 100
    DEADBAND_EXIT_Y = 65

    # 3. Speed & PD Control Gains (Canon CR-N300 XC protocol range: 10 to 10000 = 0.1 to 100.0 deg/sec)
    MIN_PAN_SPEED = 500    # 5.0 deg/sec floor right outside deadband
    MAX_PAN_SPEED = 4500   # 45.0 deg/sec max pan speed at screen edge
    MIN_TILT_SPEED = 500   # 3.0 deg/sec floor right outside deadband
    MAX_TILT_SPEED = 1500  # 20.0 deg/sec max tilt speed at screen edge
    PAN_KD = 0.15          # Derivative damping gain on normalized error (-1.0 to +1.0)
    TILT_KD = 0.10         # Derivative damping gain on normalized vertical error

    # 4. Object Detection & Hardware Settings
    MODEL_FILENAME = "Setv9_v5_E300_ActionBallUpWeightP55.pt"
    TARGET_CLASS_NAME = "action"
    CONFIDENCE_THRESHOLD = 0.5
    INFERENCE_IMGSZ = 640
    DEVICE = "auto"        # "auto" selects CUDA (Win/Linux) -> MPS (Mac) -> CPU

    # 5. Target Loss Recovery & Debounce Settings
    TARGET_LOST_DEBOUNCE_SECONDS = 2.5  # Grace period before starting scan mode
    SCAN_DURATION_SECONDS = 2.0         # How long to scan in each direction
    SCAN_SPEED_MULTIPLIER = 0.8         # Multiplier applied to MAX_PAN_SPEED during scan

    # 6. Display & Debug Settings
    SHOW_PREVIEW = True          # Set False for headless Linux servers
    DEBUG_ENCODER_TRACKING = True
    ENABLE_MODEL_INFERENCE = True


# =============================================================================
# ENCODER TRACKING & KINEMATIC HARD-STOP SETTINGS
# =============================================================================

CENTER_ENCODER = -38          # Encoder value at center position
LEFT_ENDSTOP = -3819          # Left endstop encoder value
RIGHT_ENDSTOP = 3819          # Right endstop encoder value
SAFE_LIMIT_STEPS = 3819       # Maximum encoder delta from center in steps

STEPS_PER_DEGREE = 22.46      # CR-N300: ~3819 steps / 170 deg
MAX_DECEL_STEPS_S2 = 2500.0   # Safe physical deceleration (~111 deg/s^2)
STOP_LATENCY_SEC = 0.09       # ~33ms poll + ~20ms HTTP + ~35ms motor response
HARD_STOP_MARGIN_STEPS = 35   # Hard stop buffer before +/-3819


# =============================================================================
# CROSS-PLATFORM HARDWARE HELPER
# =============================================================================

def select_compute_device(preferred: str = "auto") -> tuple[str, int]:
    """
    Selects the optimal inference device across Windows, Linux, and macOS.
    Returns (device_string, quantize_precision).
    """
    if preferred != "auto":
        return preferred, (16 if preferred.startswith("cuda") else 32)

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[HARDWARE] Using NVIDIA CUDA GPU: {gpu_name} (FP16 enabled)")
        return "cuda", 16

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("[HARDWARE] Using Apple Silicon MPS (FP32)")
        return "mps", 32

    print("[HARDWARE] No GPU detected; falling back to CPU")
    return "cpu", 32


# =============================================================================
# CANON XC PROTOCOL CONTROLLER (THREAD-SAFE & KEEP-ALIVE)
# =============================================================================

class CanonXCController:
    """
    Thread-safe HTTP Controller for Canon PTZ cameras using the Canon XC Protocol.
    Uses canonical c.1.* parameters, 10-10000 speed units (0.01 deg/s), persistent
    HTTP Keep-Alive sessions, and a single ordered command worker.
    """
    def __init__(self, camera_ip: str, port: int = 80, username: str = None,
                 password: str = None, poll_hz: float = 30.0):
        self.base_url = f"http://{camera_ip}:{port}/-wvhttp-01-"
        self.username = username
        self.password = password

        # Separate requests.Session instances per worker thread (Session is not thread-safe)
        self._cmd_session = self._build_session()
        self._poll_session = self._build_session()

        self._cmd_queue = collections.deque(maxlen=1)
        self._cmd_event = threading.Event()
        self._last_sent_cmd = None
        self._cmd_lock = threading.Lock()

        self._pos_lock = threading.Lock()
        self._cached_position = {"pan": CENTER_ENCODER, "tilt": 0, "zoom": 0}
        self._stopped = False

        self._cmd_thread = threading.Thread(target=self._command_worker, daemon=True)
        self._cmd_thread.start()

        self._poll_interval = 1.0 / poll_hz if poll_hz > 0 else 0.033
        self._poll_thread = threading.Thread(target=self._poll_encoder_loop, daemon=True)
        self._poll_thread.start()

    def _build_session(self) -> requests.Session:
        session = requests.Session()
        session.headers.update({"User-Agent": "Python-XC-Client", "Connection": "keep-alive"})
        if self.username and self.password:
            session.auth = HTTPDigestAuth(self.username, self.password)
        return session

    def _command_worker(self):
        """Executes queued PTZ commands strictly in order on a single persistent socket."""
        while not self._stopped:
            self._cmd_event.wait(timeout=0.1)
            self._cmd_event.clear()

            if not self._cmd_queue:
                continue

            params = self._cmd_queue.popleft()
            cmd_tuple = tuple(sorted(params.items()))

            with self._cmd_lock:
                if cmd_tuple == self._last_sent_cmd:
                    continue

            try:
                resp = self._cmd_session.get(
                    f"{self.base_url}/control.cgi",
                    params=params,
                    timeout=0.4
                )
                if resp.ok:
                    with self._cmd_lock:
                        self._last_sent_cmd = cmd_tuple
            except requests.RequestException as e:
                print(f"[XC ERROR] Control request failed: {e}")

    def _poll_encoder_loop(self):
        """Polls info.cgi in the background so the control loop never blocks on I/O."""
        while not self._stopped:
            try:
                pos = self._fetch_encoder_position(self._poll_session)
                with self._pos_lock:
                    self._cached_position = pos
            except Exception:
                pass
            time.sleep(self._poll_interval)

    def _fetch_encoder_position(self, session: requests.Session) -> dict:
        resp = session.get(f"{self.base_url}/info.cgi", timeout=1.0)
        resp.raise_for_status()
        data = {}
        for line in resp.text.splitlines():
            if "=" in line:
                k, v = line.replace(":=", "=").split("=", 1)
                data[k.strip()] = v.strip()
        return {
            "pan": int(data.get("c.1.pan", CENTER_ENCODER)),
            "tilt": int(data.get("c.1.tilt", 0)),
            "zoom": int(data.get("c.1.zoom", 0)),
        }

    def get_encoder_position(self) -> dict:
        """Synchronous one-off encoder query (used during startup initialization)."""
        with self._build_session() as temp_session:
            return self._fetch_encoder_position(temp_session)

    def get_cached_position(self) -> dict:
        """Returns latest polled encoder position without network blocking."""
        with self._pos_lock:
            return self._cached_position.copy()

    def _enqueue_command(self, params: dict):
        self._cmd_queue.append(params)
        self._cmd_event.set()

    def move(self, pan_direction: int, tilt_direction: int, pan_speed: int, tilt_speed: int):
        """
        Translates directional pan/tilt inputs into Canon XC HTTP drive commands.
        Directions: 1/0x01 = Left/Up, 2/0x02 = Right/Down, 3/0x03 = Stop
        Speeds: 10 to 10000 (0.10 to 100.00 deg/sec)
        """
        params = {}

        if pan_direction in (1, 0x01) and pan_speed > 0:
            params["c.1.pan"] = "left"
            params["c.1.pan.speed"] = max(10, min(int(pan_speed), 10000))
        elif pan_direction in (2, 0x02) and pan_speed > 0:
            params["c.1.pan"] = "right"
            params["c.1.pan.speed"] = max(10, min(int(pan_speed), 10000))
        else:
            params["c.1.pan"] = "stop"

        if tilt_direction in (1, 0x01) and tilt_speed > 0:
            params["c.1.tilt"] = "up"
            params["c.1.tilt.speed"] = max(10, min(int(tilt_speed), 10000))
        elif tilt_direction in (2, 0x02) and tilt_speed > 0:
            params["c.1.tilt"] = "down"
            params["c.1.tilt.speed"] = max(10, min(int(tilt_speed), 10000))
        else:
            params["c.1.tilt"] = "stop"

        self._enqueue_command(params)

    def stop(self):
        """Sends stop command for both Pan and Tilt."""
        self._enqueue_command({"c.1.pan": "stop", "c.1.tilt": "stop"})

    def force_pan_stop(self):
        """Bypasses command deduplication and clears queued moves to stop pan immediately."""
        with self._cmd_lock:
            self._last_sent_cmd = None
        self._cmd_queue.clear()
        self._enqueue_command({"c.1.pan": "stop", "c.1.tilt": "stop"})

    def close(self):
        """Stops motors synchronously and shuts down worker threads."""
        self._stopped = True
        try:
            self._cmd_session.get(
                f"{self.base_url}/control.cgi",
                params={"c.1.pan": "stop", "c.1.tilt": "stop"},
                timeout=0.5
            )
        except Exception:
            pass
        self._cmd_session.close()
        self._poll_session.close()


# =============================================================================
# THREADED CAMERA STREAM (LOW-LATENCY RTSP WITH AUTO-RECONNECT)
# =============================================================================

class ThreadedRTSPStream:
    """Background thread for continuous RTSP frame capture."""

    def __init__(self, url: str):
        self.url = url
        self.cap = self._open_capture()
        self.status, self.frame = self.cap.read()
        self.stopped = False
        self.lock = threading.Lock()
        self._frame_ready = threading.Event()

        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def _open_capture(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def update(self):
        while not self.stopped:
            if not self.cap.isOpened():
                time.sleep(0.5)
                self.cap.release()
                self.cap = self._open_capture()
                continue

            status, frame = self.cap.read()
            if status and frame is not None:
                with self.lock:
                    self.frame = frame
                    self.status = status
                self._frame_ready.set()
            else:
                self._frame_ready.clear()
                time.sleep(0.01)

    def read(self, wait: bool = False):
        if wait and self._frame_ready.wait(timeout=0.1):
            self._frame_ready.clear()
            with self.lock:
                return self.status, self.frame
        return self.read_no_wait()

    def read_no_wait(self):
        with self.lock:
            if self.frame is not None:
                return self.status, self.frame.copy()
            return self.status, None

    def stop(self):
        self.stopped = True
        self._frame_ready.set()
        self.cap.release()


# =============================================================================
# BACKGROUND INFERENCE WORKER (LATEST-FRAME ONLY WITH DETECTION TIMESTAMP)
# =============================================================================

class InferenceWorker:
    """Runs YOLO inference in a dedicated background thread using only the freshest frame."""

    def __init__(self, model, device: str, quantize: int = 32):
        self.model = model
        self.device = device
        self.quantize = quantize
        self._queue = collections.deque(maxlen=1)  # Always drop stale frames
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._latest_result = None
        self._latest_timestamp = 0.0
        self._stopped = False

        if self.model is not None:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def submit(self, frame):
        """Non-blocking push of the newest frame for inference."""
        self._queue.append(frame)
        self._event.set()

    def get_latest(self) -> tuple:
        """Returns (latest_result, completion_timestamp)."""
        with self._lock:
            return self._latest_result, self._latest_timestamp

    def _run(self):
        while not self._stopped:
            self._event.wait(timeout=0.05)
            self._event.clear()

            if not self._queue:
                continue

            frame = self._queue.popleft()
            try:
                results = self.model(
                    frame,
                    device=self.device,
                    imgsz=Settings.INFERENCE_IMGSZ,
                    conf=Settings.CONFIDENCE_THRESHOLD,
                    quantize=self.quantize,
                    verbose=False,
                )
                with self._lock:
                    self._latest_result = results[0]
                    self._latest_timestamp = time.time()
            except Exception as e:
                print(f"[INFERENCE ERROR] {e}")

    def stop(self):
        self._stopped = True
        self._event.set()


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def initialize_camera_fixed_center(controller: CanonXCController):
    """Stops motor movement, queries initial encoder position, and logs limits."""
    print("[ENCODER TRACKING] Initializing camera at fixed center...")
    controller.force_pan_stop()

    try:
        encoder_values = controller.get_encoder_position()
        current_pan = encoder_values["pan"]
        print(
            f"[ENCODER TRACKING] Current encoder position: pan={current_pan}, "
            f"tilt={encoder_values['tilt']}, zoom={encoder_values['zoom']}"
        )
        print(f"[ENCODER TRACKING] Center encoder value: {CENTER_ENCODER}")
        print(f"[ENCODER TRACKING] Left endstop: {LEFT_ENDSTOP} (delta: {LEFT_ENDSTOP - CENTER_ENCODER:+d} steps)")
        print(f"[ENCODER TRACKING] Right endstop: {RIGHT_ENDSTOP} (delta: {RIGHT_ENDSTOP - CENTER_ENCODER:+d} steps)")
    except Exception as e:
        print(f"[FALLBACK] Encoder query failed, using default values: {e}")

    print(f"[ENCODER TRACKING] Safe limit: ±{SAFE_LIMIT_STEPS} encoder steps (hard-stop margin: {HARD_STOP_MARGIN_STEPS})")


def load_model(model_path: Path):
    """Loads YOLO model with clear cross-platform path error reporting."""
    if not model_path.exists():
        print(f"Error: Model file not found at {model_path}")
        raise SystemExit(1)
    try:
        return YOLO(str(model_path))
    except Exception as e:
        print(f"Error loading model from {model_path}: {e}")
        raise SystemExit(1)


def compute_axis_speed(
    error_px: float,
    half_span_px: float,
    deadband_px: float,
    min_speed: int,
    max_speed: int,
    kd: float,
    prev_norm_error: Optional[float],
    dt: float,
    is_new_detection: bool,
) -> tuple[int, float]:
    """
    Computes proportional-derivative speed scaled cleanly from min_speed right
    outside the deadband up to max_speed at the screen edge. Derivative damping
    is computed on normalized error (-1.0 to +1.0) only when a fresh detection arrives.

    Returns: (speed, current_norm_error)
    """
    norm_error = error_px / half_span_px
    deadband_norm = deadband_px / half_span_px

    # Map excess error outside the deadband onto [0.0, 1.0]
    excess_ratio = min(1.0, max(0.0, (abs(norm_error) - deadband_norm) / max(1e-6, 1.0 - deadband_norm)))
    base_speed = min_speed + excess_ratio * (max_speed - min_speed)

    d_adjust = 0.0
    if is_new_detection and prev_norm_error is not None and 0.01 <= dt <= 0.5:
        # Derivative of signed normalized error: negative when closing in on center
        norm_vel = (norm_error - prev_norm_error) / dt
        signed_d = kd * norm_vel
        # Project derivative onto movement direction so closing velocity gently dampens speed
        if error_px > 0:
            d_adjust = signed_d * (max_speed - min_speed)
        else:
            d_adjust = -signed_d * (max_speed - min_speed)

    final_speed = int(max(min_speed, min(max_speed, base_speed + d_adjust)))
    return final_speed, norm_error


def apply_hard_endstop(move_sign: int, desired_speed: int, current_encoder: int) -> tuple[int, bool]:
    """
    Clamps pan speed to the maximum velocity that can brake to a complete stop
    before reaching LEFT_ENDSTOP or RIGHT_ENDSTOP, accounting for latency and
    rotor inertia. Snaps to 0 (hard stop) once inside HARD_STOP_MARGIN_STEPS.

    Returns: (allowed_speed, hit_limit)
    """
    if desired_speed <= 0 or move_sign == 0:
        return 0, False

    remaining = (RIGHT_ENDSTOP - current_encoder) if move_sign > 0 else (current_encoder - LEFT_ENDSTOP)
    usable_steps = remaining - HARD_STOP_MARGIN_STEPS

    # Trigger hard stop BEFORE crossing the physical boundary
    if usable_steps <= 0:
        return 0, True

    # Max step velocity (steps/s) that can stop within usable_steps:
    # d = v * t_lat + v^2 / (2 * a)
    t = STOP_LATENCY_SEC
    a = MAX_DECEL_STEPS_S2
    max_safe_steps_per_sec = a * (-t + ((t * t) + (2.0 * usable_steps / a)) ** 0.5)

    # Convert steps/sec back to Canon XC units (0.01 deg/sec)
    max_safe_xc_speed = int((max_safe_steps_per_sec / STEPS_PER_DEGREE) * 100.0)

    # Cut power immediately once safe speed drops below practical crawl threshold
    if max_safe_xc_speed < 80:
        return 0, True

    return min(desired_speed, max_safe_xc_speed), False


def draw_debug_encoder_overlay(
    frame,
    current_encoder: int,
    encoder_delta: int,
    latched_endstop_dir: int,
    height: int,
):
    """Draws encoder telemetry, endstop latch status, and margin warnings on the preview frame."""
    if not Settings.DEBUG_ENCODER_TRACKING:
        return
    warning_steps = int(SAFE_LIMIT_STEPS * 0.95)
    cv2.putText(frame, f"ENC: {current_encoder:+d}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(frame, f"DELTA: {encoder_delta:+d} steps", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(frame, f"LIM: {LEFT_ENDSTOP} to {RIGHT_ENDSTOP}", (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    if latched_endstop_dir != 0:
        side_label = "RIGHT" if latched_endstop_dir > 0 else "LEFT"
        cv2.putText(frame, f"ENDSTOP HARD-STOP ({side_label})", (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    if abs(encoder_delta) > warning_steps:
        remaining_pct = max(0, int(100 - (abs(encoder_delta) / SAFE_LIMIT_STEPS * 100)))
        cv2.putText(frame, f"WARNING: {remaining_pct}% margin left", (10, height - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    device, quantize = select_compute_device(Settings.DEVICE)

    xc_controller = CanonXCController(
        camera_ip=Settings.CAMERA_IP,
        port=Settings.XC_PORT,
        username=Settings.XC_USERNAME,
        password=Settings.XC_PASSWORD,
        poll_hz=Settings.ENCODER_POLL_HZ,
    )

    script_dir = Path(__file__).resolve().parent
    model_path = script_dir / Settings.MODEL_FILENAME

    model = None
    if Settings.ENABLE_MODEL_INFERENCE:
        print(f"[MODEL] Loading weights from: {model_path}")
        model = load_model(model_path)

    inference_worker = InferenceWorker(model, device, quantize=quantize) if model is not None else None

    stream = ThreadedRTSPStream(Settings.RTSP_URL)
    time.sleep(0.5)

    ret, initial_frame = stream.read_no_wait()
    if initial_frame is None:
        print("Error: Unable to connect to RTSP stream.")
        if inference_worker is not None:
            inference_worker.stop()
        xc_controller.close()
        stream.stop()
        return

    # Graceful shutdown handler for Ctrl+C (SIGINT) and SIGTERM across OSes
    shutdown_requested = False

    def _signal_handler(sig, frame):
        nonlocal shutdown_requested
        shutdown_requested = True

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    height, width, _ = initial_frame.shape
    screen_center_x = width // 2
    screen_center_y = height // 2

    frame_count = 0
    target_class_lower = Settings.TARGET_CLASS_NAME.lower()
    show_preview = Settings.SHOW_PREVIEW

    # Tracking & detection-synced PD controller state
    target_last_x = screen_center_x
    target_last_y = screen_center_y
    target_lost_side = 0
    pan_active = False
    tilt_active = False
    latched_endstop_dir = 0  # -1 = left locked, +1 = right locked, 0 = free

    prev_norm_error_x = None
    prev_norm_error_y = None
    last_processed_det_ts = 0.0

    # Target loss debounce & scan state
    target_lost_since: Optional[float] = None
    in_scan_mode = False
    scan_start_time = 0.0

    window_name = "Canon CR-N300 Auto-Tracking"

    print("=" * 60)
    print("Canon CR-N300 Auto-Tracking System (v1.5 Kinematic Hard-Stop)")
    print(f"Target Class: {Settings.TARGET_CLASS_NAME.upper()} (conf >= {Settings.CONFIDENCE_THRESHOLD})")
    print(f"Pan Speed Range: {Settings.MIN_PAN_SPEED} to {Settings.MAX_PAN_SPEED} (0.01 deg/s units)")
    print(f"Target Loss Debounce: {Settings.TARGET_LOST_DEBOUNCE_SECONDS}s")
    print(f"Deadband Hysteresis: X={Settings.DEADBAND_EXIT_X}-{Settings.DEADBAND_ENTER_X}px, "
          f"Y={Settings.DEADBAND_EXIT_Y}-{Settings.DEADBAND_ENTER_Y}px")
    print(f"Encoder Limits: Left={LEFT_ENDSTOP}, Center={CENTER_ENCODER}, Right={RIGHT_ENDSTOP}")
    initialize_camera_fixed_center(xc_controller)
    print("=" * 60)

    try:
        while not shutdown_requested:
            ret, frame = stream.read(wait=True)
            if not ret or frame is None:
                continue

            frame_count += 1
            now = time.time()

            # Submit every 2nd frame to non-blocking inference worker
            if inference_worker is not None and frame_count % 2 == 0:
                inference_worker.submit(frame)

            if inference_worker is not None:
                latest_result, det_ts = inference_worker.get_latest()
            else:
                latest_result, det_ts = None, 0.0

            is_new_detection = det_ts > last_processed_det_ts
            det_dt = (det_ts - last_processed_det_ts) if last_processed_det_ts > 0.0 else 0.0
            if is_new_detection:
                last_processed_det_ts = det_ts

            current_encoder = xc_controller.get_cached_position()["pan"]
            encoder_delta = current_encoder - CENTER_ENCODER

            annotated_frame = frame.copy() if show_preview else None

            # Select best matching detection (nearest to last tracked target)
            best_target = None
            best_dist_sq = float("inf")

            if latest_result is not None and model is not None:
                if show_preview:
                    annotated_frame = latest_result.plot(img=annotated_frame)

                for box in latest_result.boxes:
                    class_id = int(box.cls[0])
                    if model.names[class_id].lower() != target_class_lower:
                        continue

                    coords = box.xyxy[0]
                    cx = int((coords[0] + coords[2]) * 0.5)
                    cy = int((coords[1] + coords[3]) * 0.5)

                    dist_sq = (cx - target_last_x) ** 2 + (cy - target_last_y) ** 2
                    if dist_sq < best_dist_sq:
                        best_dist_sq = dist_sq
                        best_target = (cx, cy)

            if best_target is not None:
                target_x, target_y = best_target
                target_last_x, target_last_y = target_x, target_y
                target_lost_since = None
                in_scan_mode = False
                target_lost_side = 0

                if show_preview:
                    cv2.circle(annotated_frame, (target_x, target_y), 8, (0, 0, 255), -1)
                    cv2.line(annotated_frame, (screen_center_x, screen_center_y),
                             (target_x, target_y), (0, 255, 255), 2)

                error_x = target_x - screen_center_x
                error_y = target_y - screen_center_y

                # Hysteresis thresholds prevent boundary chatter
                thresh_x = Settings.DEADBAND_EXIT_X if pan_active else Settings.DEADBAND_ENTER_X
                thresh_y = Settings.DEADBAND_EXIT_Y if tilt_active else Settings.DEADBAND_ENTER_Y

                pan_dir = 0x03
                pan_speed = 0
                tilt_dir = 0x03
                tilt_speed = 0

                # --- Horizontal Pan Control ---
                if abs(error_x) > thresh_x:
                    move_sign = 1 if error_x > 0 else -1

                    # Release endstop latch as soon as target moves back toward center
                    if latched_endstop_dir != 0 and move_sign != latched_endstop_dir:
                        latched_endstop_dir = 0

                    if latched_endstop_dir == move_sign:
                        pan_active = False
                        pan_dir = 0x03
                        pan_speed = 0
                    else:
                        pan_active = True
                        pan_dir = 0x02 if move_sign > 0 else 0x01

                        raw_pan_speed, norm_err_x = compute_axis_speed(
                            error_px=error_x,
                            half_span_px=screen_center_x,
                            deadband_px=thresh_x,
                            min_speed=Settings.MIN_PAN_SPEED,
                            max_speed=Settings.MAX_PAN_SPEED,
                            kd=Settings.PAN_KD,
                            prev_norm_error=prev_norm_error_x,
                            dt=det_dt,
                            is_new_detection=is_new_detection,
                        )
                        if is_new_detection:
                            prev_norm_error_x = norm_err_x

                        pan_speed, hit_limit = apply_hard_endstop(move_sign, raw_pan_speed, current_encoder)
                        if hit_limit:
                            latched_endstop_dir = move_sign
                            pan_active = False
                            pan_dir = 0x03
                            pan_speed = 0
                            xc_controller.force_pan_stop()
                else:
                    pan_active = False
                    prev_norm_error_x = None

                # --- Vertical Tilt Control ---
                if abs(error_y) > thresh_y:
                    tilt_active = True
                    tilt_dir = 0x02 if error_y > 0 else 0x01

                    tilt_speed, norm_err_y = compute_axis_speed(
                        error_px=error_y,
                        half_span_px=screen_center_y,
                        deadband_px=thresh_y,
                        min_speed=Settings.MIN_TILT_SPEED,
                        max_speed=Settings.MAX_TILT_SPEED,
                        kd=Settings.TILT_KD,
                        prev_norm_error=prev_norm_error_y,
                        dt=det_dt,
                        is_new_detection=is_new_detection,
                    )
                    if is_new_detection:
                        prev_norm_error_y = norm_err_y
                else:
                    tilt_active = False
                    prev_norm_error_y = None

                xc_controller.move(pan_dir, tilt_dir, pan_speed, tilt_speed)

            else:
                # Target lost: reset PD state and apply debounce before scanning
                pan_active = False
                tilt_active = False
                prev_norm_error_x = None
                prev_norm_error_y = None

                if target_lost_since is None:
                    target_lost_since = now
                    xc_controller.stop()

                if (now - target_lost_since) < Settings.TARGET_LOST_DEBOUNCE_SECONDS:
                    # Hold position during debounce window to ignore brief frame dropouts
                    pass
                else:
                    if not in_scan_mode:
                        in_scan_mode = True
                        scan_start_time = now
                        if target_lost_side == 0:
                            target_lost_side = -1 if target_last_x < screen_center_x else 1

                    base_scan_speed = min(int(Settings.MAX_PAN_SPEED * Settings.SCAN_SPEED_MULTIPLIER), 10000)

                    # Reverse scan direction automatically before hitting encoder boundaries
                    if target_lost_side < 0 and current_encoder <= (LEFT_ENDSTOP + HARD_STOP_MARGIN_STEPS):
                        target_lost_side = 1
                        scan_start_time = now
                        latched_endstop_dir = 0
                    elif target_lost_side > 0 and current_encoder >= (RIGHT_ENDSTOP - HARD_STOP_MARGIN_STEPS):
                        target_lost_side = -1
                        scan_start_time = now
                        latched_endstop_dir = 0

                    scan_speed, hit_limit = apply_hard_endstop(target_lost_side, base_scan_speed, current_encoder)
                    if hit_limit:
                        xc_controller.force_pan_stop()
                        target_lost_side *= -1
                        scan_start_time = now
                    else:
                        scan_dir = 0x01 if target_lost_side < 0 else 0x02
                        xc_controller.move(scan_dir, 0x03, scan_speed, 0)

                    if (now - scan_start_time) >= Settings.SCAN_DURATION_SECONDS:
                        in_scan_mode = False
                        target_lost_side *= -1
                        xc_controller.stop()

            # --- Main-Thread GUI Rendering (macOS Cocoa / Linux X11 / Windows) ---
            if show_preview and annotated_frame is not None:
                cv2.rectangle(
                    annotated_frame,
                    (screen_center_x - Settings.DEADBAND_ENTER_X, screen_center_y - Settings.DEADBAND_ENTER_Y),
                    (screen_center_x + Settings.DEADBAND_ENTER_X, screen_center_y + Settings.DEADBAND_ENTER_Y),
                    (255, 255, 0), 1
                )
                cv2.drawMarker(
                    annotated_frame, (screen_center_x, screen_center_y),
                    (255, 0, 0), cv2.MARKER_CROSS, 20, 2
                )

                if in_scan_mode:
                    time_remaining = max(0.0, Settings.SCAN_DURATION_SECONDS - (now - scan_start_time))
                    cv2.putText(annotated_frame, f"SCAN MODE: {time_remaining:.1f}s", (10, height - 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                elif target_lost_since is not None:
                    debounce_left = max(0.0, Settings.TARGET_LOST_DEBOUNCE_SECONDS - (now - target_lost_since))
                    cv2.putText(annotated_frame, f"TARGET LOST HOLD: {debounce_left:.2f}s", (10, height - 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

                draw_debug_encoder_overlay(
                    annotated_frame,
                    current_encoder,
                    encoder_delta,
                    latched_endstop_dir,
                    height,
                )

                try:
                    cv2.imshow(window_name, annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("\nExiting...")
                        break
                except cv2.error as e:
                    print(f"[GUI WARNING] Display unavailable ({e}); continuing in headless mode.")
                    show_preview = False

    finally:
        print("[SHUTDOWN] Stopping camera motors and releasing resources...")
        if inference_worker is not None:
            inference_worker.stop()
        xc_controller.close()
        stream.stop()
        if show_preview:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass


if __name__ == "__main__":
    main()