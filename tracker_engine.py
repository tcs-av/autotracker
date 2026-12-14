"""Headless Canon PTZ Auto-Tracker Engine (CPU ONNX/OpenVINO + Canon XC HTTP)."""

from __future__ import annotations

import collections
import contextlib
import copy
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

# Force TCP transport + low-latency flags for RTSP before importing/opening VideoCapture
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0")

import cv2
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from requests.auth import HTTPDigestAuth
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = BASE_DIR / "config.json"

DEFAULT_CONFIG: dict[str, Any] = {
    "tracking_enabled": False,
    "camera_ip": "",
    "rtsp_url": "",
    "xc_port": 80,
    "xc_username": "",
    "xc_password": "",
    "encoder_poll_hz": 30.0,
    "model_path": "",
    "inference_imgsz": 640,
    "confidence_threshold": 0.5,
    "target_class_priority": ["action"],
    "enable_model_inference": True,
    "deadband_enter_x": 120,
    "deadband_exit_x": 80,
    "deadband_enter_y": 100,
    "deadband_exit_y": 65,
    "min_pan_speed": 500,
    "max_pan_speed": 4500,
    "min_tilt_speed": 500,
    "max_tilt_speed": 1500,
    "pan_kd": 0.15,
    "tilt_kd": 0.10,
    "target_lost_debounce_seconds": 2.5,
    "scan_duration_seconds": 2.0,
    "scan_speed_multiplier": 0.8,
    "center_encoder": -38,
    "left_endstop": -3819,
    "right_endstop": 3819,
    "safe_limit_steps": 3819,
    "steps_per_degree": 22.46,
    "max_decel_steps_s2": 2500.0,
    "stop_latency_sec": 0.09,
    "hard_stop_margin_steps": 35,
    "debug_encoder_tracking": True,
    # Kalman filter (motion smoothing)
    "kalman_enabled": True,
    "kalman_process_noise": 1.0,
    "kalman_measurement_noise": 0.02,
    "kalman_lead_sec": 0.10,
    "kalman_coast_sec": 0.25,
    # Look-ahead framing (velocity-based horizontal lead)
    "lookahead_enabled": True,
    "lookahead_x_gain": 0.15,
    "lookahead_max_offset": 0.12,
    "framing_offset_y": 0.0,
    # Slew-rate limiter (smooth speed transitions)
    "slew_rate_enabled": True,
    "max_pan_accel": 800.0,
    "max_tilt_accel": 400.0,
}


def select_compute_device() -> str:
    """Returns the CPU compute device for headless Ryzen 7 5700G inference."""
    return "cpu"


def _normalize_priority_list(value: Any) -> list[str]:
    if isinstance(value, str):
        items = [part.strip().lower() for part in value.split(",") if part.strip()]
        return items or ["action"]
    if isinstance(value, (list, tuple)):
        items = [str(part).strip().lower() for part in value if str(part).strip()]
        return items or ["action"]
    return ["action"]


def _coerce_config(raw: dict[str, Any]) -> dict[str, Any]:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg.update(raw or {})

    cfg["tracking_enabled"] = bool(cfg["tracking_enabled"])
    cfg["camera_ip"] = str(cfg.get("camera_ip") or "").strip()
    cfg["rtsp_url"] = str(cfg.get("rtsp_url") or "").strip()
    cfg["xc_port"] = int(cfg.get("xc_port", 80))
    cfg["xc_username"] = str(cfg.get("xc_username") or "")
    cfg["xc_password"] = str(cfg.get("xc_password") or "")
    cfg["encoder_poll_hz"] = max(1.0, float(cfg.get("encoder_poll_hz", 30.0)))
    cfg["model_path"] = str(cfg.get("model_path") or "").strip()
    cfg["inference_imgsz"] = max(160, int(cfg.get("inference_imgsz", 640)))
    cfg["confidence_threshold"] = min(1.0, max(0.01, float(cfg.get("confidence_threshold", 0.5))))
    cfg["target_class_priority"] = _normalize_priority_list(cfg.get("target_class_priority"))
    cfg["enable_model_inference"] = bool(cfg.get("enable_model_inference", True))

    cfg["deadband_enter_x"] = max(0, int(cfg.get("deadband_enter_x", 120)))
    cfg["deadband_exit_x"] = max(0, min(cfg["deadband_enter_x"], int(cfg.get("deadband_exit_x", 80))))
    cfg["deadband_enter_y"] = max(0, int(cfg.get("deadband_enter_y", 100)))
    cfg["deadband_exit_y"] = max(0, min(cfg["deadband_enter_y"], int(cfg.get("deadband_exit_y", 65))))

    cfg["min_pan_speed"] = max(10, min(10000, int(cfg.get("min_pan_speed", 500))))
    cfg["max_pan_speed"] = max(cfg["min_pan_speed"], min(10000, int(cfg.get("max_pan_speed", 4500))))
    cfg["min_tilt_speed"] = max(10, min(10000, int(cfg.get("min_tilt_speed", 500))))
    cfg["max_tilt_speed"] = max(cfg["min_tilt_speed"], min(10000, int(cfg.get("max_tilt_speed", 1500))))
    cfg["pan_kd"] = float(cfg.get("pan_kd", 0.15))
    cfg["tilt_kd"] = float(cfg.get("tilt_kd", 0.10))

    cfg["target_lost_debounce_seconds"] = max(0.0, float(cfg.get("target_lost_debounce_seconds", 2.5)))
    cfg["scan_duration_seconds"] = max(0.1, float(cfg.get("scan_duration_seconds", 2.0)))
    cfg["scan_speed_multiplier"] = max(0.05, min(1.0, float(cfg.get("scan_speed_multiplier", 0.8))))

    cfg["center_encoder"] = int(cfg.get("center_encoder", -38))
    cfg["left_endstop"] = int(cfg.get("left_endstop", -3819))
    cfg["right_endstop"] = int(cfg.get("right_endstop", 3819))
    cfg["safe_limit_steps"] = max(1, int(cfg.get("safe_limit_steps", 3819)))
    cfg["steps_per_degree"] = max(0.1, float(cfg.get("steps_per_degree", 22.46)))
    cfg["max_decel_steps_s2"] = max(10.0, float(cfg.get("max_decel_steps_s2", 2500.0)))
    cfg["stop_latency_sec"] = max(0.0, float(cfg.get("stop_latency_sec", 0.09)))
    cfg["hard_stop_margin_steps"] = max(0, int(cfg.get("hard_stop_margin_steps", 35)))
    cfg["debug_encoder_tracking"] = bool(cfg.get("debug_encoder_tracking", True))

    # Kalman filter parameters
    cfg["kalman_enabled"] = bool(cfg.get("kalman_enabled", True))
    cfg["kalman_process_noise"] = float(cfg.get("kalman_process_noise", 1.0))
    cfg["kalman_measurement_noise"] = float(cfg.get("kalman_measurement_noise", 0.02))
    cfg["kalman_lead_sec"] = float(cfg.get("kalman_lead_sec", 0.10))
    cfg["kalman_coast_sec"] = float(cfg.get("kalman_coast_sec", 0.25))

    # Look-ahead framing parameters
    cfg["lookahead_enabled"] = bool(cfg.get("lookahead_enabled", True))
    cfg["lookahead_x_gain"] = float(cfg.get("lookahead_x_gain", 0.15))
    cfg["lookahead_max_offset"] = float(cfg.get("lookahead_max_offset", 0.12))
    cfg["framing_offset_y"] = float(cfg.get("framing_offset_y", 0.0))

    # Slew-rate limiter parameters
    cfg["slew_rate_enabled"] = bool(cfg.get("slew_rate_enabled", True))
    cfg["max_pan_accel"] = float(cfg.get("max_pan_accel", 800.0))
    cfg["max_tilt_accel"] = float(cfg.get("max_tilt_accel", 400.0))

    return cfg


class CanonXCController:
    """Thread-safe HTTP Controller for Canon PTZ cameras using the Canon XC Protocol."""

    def __init__(
        self,
        camera_ip: str,
        port: int = 80,
        username: str = "",
        password: str = "",
        poll_hz: float = 30.0,
        default_center: int = -38,
    ):
        self.camera_ip = camera_ip.strip()
        self.port = port
        self.username = username
        self.password = password
        self.enabled = bool(self.camera_ip)
        self.base_url = f"http://{self.camera_ip}:{port}/-wvhttp-01-" if self.enabled else ""

        self._cmd_session = self._build_session()
        self._poll_session = self._build_session()

        self._cmd_queue: collections.deque[dict[str, Any]] = collections.deque(maxlen=1)
        self._cmd_event = threading.Event()
        self._last_sent_cmd = None
        self._cmd_lock = threading.Lock()

        self._pos_lock = threading.Lock()
        self._cached_position = {"pan": default_center, "tilt": 0, "zoom": 0}
        self._connected = False
        self._last_err_log = 0.0
        self._stopped = False

        self._min_cmd_interval = 0.04  # ~25 Hz minimum interval between non-stop commands
        self._last_cmd_time = 0.0

        self._poll_interval = 1.0 / poll_hz if poll_hz > 0 else 0.033

        self._cmd_thread = threading.Thread(target=self._command_worker, name="xc-cmd", daemon=True)
        self._poll_thread = threading.Thread(target=self._poll_encoder_loop, name="xc-poll", daemon=True)
        if self.enabled:
            self._cmd_thread.start()
            self._poll_thread.start()

    def _build_session(self) -> requests.Session:
        session = requests.Session()
        session.headers.update({"User-Agent": "Python-XC-Client", "Connection": "keep-alive"})
        if self.username and self.password:
            session.auth = HTTPDigestAuth(self.username, self.password)
        # Mount HTTPAdapter with connection pooling for both http and https
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=0)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        return session

    @property
    def connected(self) -> bool:
        with self._pos_lock:
            return self._connected

    def _log_error_throttled(self, msg: str) -> None:
        now = time.monotonic()
        if now - self._last_err_log >= 10.0:
            self._last_err_log = now
            print(msg)

    def _command_worker(self) -> None:
        while not self._stopped:
            self._cmd_event.wait(timeout=0.1)
            self._cmd_event.clear()

            if not self._cmd_queue or not self.enabled:
                continue

            params = self._cmd_queue.popleft()
            cmd_tuple = tuple(sorted(params.items()))

            with self._cmd_lock:
                if cmd_tuple == self._last_sent_cmd:
                    continue

            now = time.monotonic()
            # Safety bypass for stop commands: send immediately without rate limit
            is_stop_only = params.get("c.1.pan") == "stop" and params.get("c.1.tilt") == "stop"
            
            if not is_stop_only and (now - self._last_cmd_time) < self._min_cmd_interval:
                # Rate-limited: put command back in queue for later
                self._cmd_queue.appendleft(params)
                continue

            try:
                resp = self._cmd_session.get(
                    f"{self.base_url}/control.cgi",
                    params=params,
                    timeout=0.4,
                )
                if resp.ok:
                    with self._cmd_lock:
                        self._last_sent_cmd = cmd_tuple
                self._last_cmd_time = now
            except requests.RequestException as exc:
                self._log_error_throttled(f"[XC ERROR] Control request failed: {exc}")
                # Stale socket recovery: close and rebuild session on error
                self._cmd_session.close()
                self._cmd_session = self._build_session()

    def _poll_encoder_loop(self) -> None:
        while not self._stopped:
            if not self.enabled:
                time.sleep(0.5)
                continue
            try:
                pos = self._fetch_encoder_position(self._poll_session)
                with self._pos_lock:
                    self._cached_position = pos
                    self._connected = True
                time.sleep(self._poll_interval)
            except Exception:
                with self._pos_lock:
                    self._connected = False
                time.sleep(0.5)

    def _fetch_encoder_position(self, session: requests.Session) -> dict[str, int]:
        resp = session.get(f"{self.base_url}/info.cgi", timeout=0.6)
        resp.raise_for_status()
        data: dict[str, str] = {}
        for line in resp.text.splitlines():
            if "=" in line:
                k, v = line.replace(":=", "=").split("=", 1)
                data[k.strip()] = v.strip()
        return {
            "pan": int(data.get("c.1.pan", self._cached_position["pan"])),
            "tilt": int(data.get("c.1.tilt", 0)),
            "zoom": int(data.get("c.1.zoom", 0)),
        }

    def get_cached_position(self) -> dict[str, int]:
        with self._pos_lock:
            return self._cached_position.copy()

    def _enqueue_command(self, params: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self._cmd_queue.append(params)
        self._cmd_event.set()

    def move(self, pan_direction: int, tilt_direction: int, pan_speed: int, tilt_speed: int) -> None:
        params: dict[str, Any] = {}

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

    def stop(self) -> None:
        self._enqueue_command({"c.1.pan": "stop", "c.1.tilt": "stop"})

    def force_pan_stop(self) -> None:
        with self._cmd_lock:
            self._last_sent_cmd = None
        self._cmd_queue.clear()
        self._enqueue_command({"c.1.pan": "stop", "c.1.tilt": "stop"})

    def close(self) -> None:
        self._stopped = True
        self._cmd_event.set()
        if self.enabled:
            try:
                self._cmd_session.get(
                    f"{self.base_url}/control.cgi",
                    params={"c.1.pan": "stop", "c.1.tilt": "stop"},
                    timeout=0.5,
                )
            except Exception:
                pass
        if self._cmd_thread.is_alive():
            self._cmd_thread.join(timeout=1.0)
        if self._poll_thread.is_alive():
            self._poll_thread.join(timeout=1.0)
        self._cmd_session.close()
        self._poll_session.close()


class ThreadedRTSPStream:
    """Background thread for continuous TCP RTSP frame capture with auto-reconnect."""

    def __init__(self, url: str):
        self.url = url.strip()
        self.cap: Optional[cv2.VideoCapture] = None
        self.status = False
        self.frame: Optional[np.ndarray] = None
        self.last_frame_time = 0.0
        self.stopped = False
        self.lock = threading.Lock()
        self._frame_ready = threading.Event()
        self.thread = threading.Thread(target=self.update, name="rtsp-stream", daemon=True)
        self.thread.start()

    def _is_placeholder_url(self) -> bool:
        if not self.url:
            return True
        if "USERNAME:PASSWORD@" in self.url:
            return True
        return False

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        if self._is_placeholder_url():
            return None
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def update(self) -> None:
        while not self.stopped:
            if self._is_placeholder_url():
                with self.lock:
                    self.status = False
                    self.frame = None
                time.sleep(1.0)
                continue

            if self.cap is None or not self.cap.isOpened():
                if self.cap is not None:
                    self.cap.release()
                self.cap = self._open_capture()
                if self.cap is None:
                    with self.lock:
                        self.status = False
                    time.sleep(2.0)
                    continue

            status, frame = self.cap.read()
            if status and frame is not None:
                with self.lock:
                    self.frame = frame
                    self.status = True
                    self.last_frame_time = time.monotonic()
                self._frame_ready.set()
            else:
                with self.lock:
                    self.status = False
                self._frame_ready.clear()
                if self.cap is not None:
                    self.cap.release()
                    self.cap = None
                time.sleep(1.0)

    @property
    def connected(self) -> bool:
        with self.lock:
            if not self.status or self.frame is None:
                return False
            return (time.monotonic() - self.last_frame_time) < 3.0

    def read(self, wait: bool = False) -> tuple[bool, Optional[np.ndarray]]:
        if wait and self._frame_ready.wait(timeout=0.1):
            self._frame_ready.clear()
            with self.lock:
                if self.frame is not None and self.status:
                    return True, self.frame.copy()
                return False, None
        return self.read_no_wait()

    def read_no_wait(self) -> tuple[bool, Optional[np.ndarray]]:
        with self.lock:
            if self.frame is not None and self.status:
                return True, self.frame.copy()
            return False, None

    def stop(self) -> None:
        self.stopped = True
        self._frame_ready.set()
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class LatestFrameRTSPReader:
    """
    Low-latency RTSP frame reader with frozen-frame watchdog.
    
    Uses TCP transport and runs a background thread that continuously grabs
    frames, storing only the single newest frame. Automatically reconnects
    if the stream appears frozen for > 2.5 seconds.
    """

    def __init__(self, url: str):
        self.url = url.strip()
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._timestamp: float = 0.0
        self._stopped = False
        self._lock = threading.RLock()
        self._grabber_thread = threading.Thread(target=self._grabber_loop, name="rtsp-latest-frame", daemon=True)

        # Frozen-frame detection - initialize to current time so watchdog doesn't trigger on startup
        now = time.monotonic()
        self._last_new_frame_time: float = now
        self._frozen_threshold_sec = 2.5
        self._reconnect_delay_sec = 0.5
        
        # Event-driven frame retrieval
        self._frame_event = threading.Event()
        self._frame_seq = 0

        # Initialize capture
        self._init_capture()
        # Start grabber thread
        self._grabber_thread.start()

    def _is_placeholder_url(self) -> bool:
        if not self.url:
            return True
        if "USERNAME:PASSWORD@" in self.url:
            return True
        return False

    def _init_capture(self) -> None:
        """Initialize or reconnect the VideoCapture instance."""
        if self._is_placeholder_url():
            with self._lock:
                self._cap = None
                self._frame = None
                self._timestamp = 0.0
            return

        # Set low-latency FFmpeg options
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            with self._lock:
                self._cap = None
                self._frame = None
                self._timestamp = 0.0
            return

        # Set buffersize to 1 for lowest latency
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        with self._lock:
            self._cap = cap

    def _grabber_loop(self) -> None:
        """Background thread that continuously grabs the latest frame."""
        while not self._stopped:
            try:
                # Check for frozen stream
                with self._lock:
                    if self._cap is None or not self._cap.isOpened():
                        time.sleep(0.1)
                        continue

                    now = time.monotonic()
                    # If no new frame for threshold, attempt reconnect
                    if (now - self._last_new_frame_time) > self._frozen_threshold_sec:
                        print(f"[RTSP WATCHDOG] Stream frozen for {self._frozen_threshold_sec}s, reconnecting...")
                        self._cap.release()
                        self._init_capture()
                        # Update timestamp after reconnect attempt
                        with self._lock:
                            if self._cap is not None and self._cap.isOpened():
                                self._last_new_frame_time = time.monotonic()
                        continue

                # Grab frame
                status, frame = self._cap.read()

                if status and frame is not None and len(frame) > 0:
                    with self._lock:
                        self._frame = frame
                        self._timestamp = time.monotonic()
                        self._last_new_frame_time = self._timestamp
                        self._frame_seq += 1
                        self._frame_event.set()
                else:
                    # Failed to read, mark as disconnected but don't reconnect immediately
                    with self._lock:
                        if self._cap is not None:
                            self._cap.release()
                            self._cap = None

            except Exception as exc:
                print(f"[RTSP GRABBER] Error: {exc}")
                time.sleep(0.1)

    def get_latest_frame(self, last_seq: int = 0, timeout: float = 0.1) -> tuple[Optional[np.ndarray], float, int]:
        """
        Get the most recent frame without blocking.

        Args:
            last_seq: The sequence number of the last frame retrieved. If this matches _frame_seq,
                     wait for a new frame.
            timeout: Timeout in seconds to wait for a new frame when seq matches.

        Returns:
            Tuple of (frame, timestamp, current_frame_seq) if new frame available,
            or (None, timestamp, last_seq) if no new frame since last call.
        """
        with self._lock:
            # If sequence matches, wait for new frame (only while grabber is running)
            if not self._stopped and self._frame_seq == last_seq:
                self._frame_event.wait(timeout=timeout)

            if self._frame is None:
                return None, 0.0, last_seq

            # Only return if there's a genuinely new frame (seq changed)
            if self._frame_seq != last_seq:
                return self._frame.copy(), self._timestamp, self._frame_seq

        return None, self._timestamp, last_seq

    def stop(self) -> None:
        """Stop the grabber thread and release resources."""
        self._stopped = True
        self._frame_event.set()  # Unblock any waiting readers
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None

        if self._grabber_thread.is_alive():
            self._grabber_thread.join(timeout=1.0)

    @property
    def connected(self) -> bool:
        with self._lock:
            if self._frame is None:
                return False
            return (time.monotonic() - self._timestamp) < 3.0


def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamps value to range [min_val, max_val]."""
    if value < min_val:
        return min_val
    if value > max_val:
        return max_val
    return value


class SlewRateLimiter:
    """Smooths velocity commands with configurable acceleration and 2x faster deceleration toward zero."""

    def __init__(self, max_accel: float = 800.0, dt: float = 1.0 / 30.0):
        self._max_accel = max_accel
        self._dt = dt
        self._current_velocity = 0.0

    def reset(self) -> None:
        """Resets the limiter to zero velocity."""
        self._current_velocity = 0.0
        """
        Updates the smoothed velocity with slew-rate limiting.

        Args:
            signed_target_velocity: Desired signed velocity (can be positive, negative, or zero)
            dt: Time step in seconds

        Returns:
            Smoothed velocity limited by slew rate
        """
        # Clamp dt to prevent numerical instability
        dt = max(0.001, min(0.5, dt))

        diff = signed_target_velocity - self._current_velocity
        if abs(diff) < 1e-6:
            self._current_velocity = signed_target_velocity
            return self._current_velocity

        decelerating = (
            abs(signed_target_velocity) < abs(self._current_velocity)
            or (signed_target_velocity * self._current_velocity < 0)
        )
        max_step = self._max_accel * dt * (2.0 if decelerating else 1.0)
        if abs(diff) <= max_step:
            self._current_velocity = signed_target_velocity
        else:
            self._current_velocity += max_step if diff > 0 else -max_step
        return self._current_velocity

    def reset(self) -> None:
        """Resets the limiter to zero velocity."""
        self._current_velocity = 0.0
        self._sign = 0


class KalmanTracker2D:
    """
    2D Kalman filter with constant-velocity model for smooth target tracking.

    State vector: [x, y, vx, vy] in normalized screen coordinates (0.0 to 1.0)
    Uses look-ahead framing for predictive horizontal positioning based on velocity.
    """

    def __init__(self, lead_sec: float = 0.10, coast_sec: float = 0.25):
        self._lead_sec = lead_sec
        self._coast_sec = coast_sec
        self._initialized = False
        self._dt = 1.0 / 30.0

        # Initial state estimate (center of screen)
        x, y = 0.5, 0.5
        vx, vy = 0.0, 0.0

        # State covariance matrix P (4x4 for [x, y, vx, vy])
        self._P = np.eye(4) * 1.0
        # Process noise Q (motion model uncertainty)
        Q = np.diag([coast_sec**2] * 4) * 0.1

        # Initial state vector [x, y, vx, vy]
        self._state = np.array([[x], [y], [vx], [vy]], dtype=np.float64)
        self._Q = Q

    def reset(self) -> None:
        """Resets the Kalman filter to initial state."""
        x, y = 0.5, 0.5
        vx, vy = 0.0, 0.0
        self._state = np.array([[x], [y], [vx], [vy]], dtype=np.float64)
        self._P = np.eye(4) * 1.0
        self._initialized = False

    def _transition_matrix(self, dt: float) -> np.ndarray:
        """Builds the state transition matrix F for constant-velocity model."""
        # State vector order: [x, y, vx, vy]
        return np.array([
            [1.0, 0.0,  dt, 0.0],
            [0.0, 1.0,  0.0, dt],
            [0.0, 0.0,  1.0, 0.0],
            [0.0, 0.0,  0.0, 1.0],
        ], dtype=np.float64)

    def _measurement_matrix(self) -> np.ndarray:
        """Builds the measurement matrix H (only x, y are measured)."""
        return np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ], dtype=np.float64)

    def update(self, z_x: float, z_y: float, dt: float, process_noise: float = 1.0, measurement_noise: float = 0.02) -> tuple[float, float, float]:
        """
        Updates Kalman filter state with a new measurement.

        Args:
            z_x: Normalized x position (0.0 to 1.0)
            z_y: Normalized y position (0.0 to 1.0)
            dt: Time delta since last update
            process_noise: Process noise scaling factor
            measurement_noise: Measurement noise covariance diagonal value

        Returns:
            Tuple of (updated_x, updated_y, predicted_x_at_lead_time)
        """
        # Clamp dt to prevent numerical instability
        dt = max(0.005, min(0.25, dt))

        # Predict step with proper covariance propagation
        F = self._transition_matrix(dt)
        x_pred = F @ self._state
        # Proper covariance prediction: P = F * P * F^T + Q * process_noise
        self._P = F @ self._P @ F.T + self._Q * process_noise
        self._state = x_pred

        # Measurement update
        H = self._measurement_matrix()
        z = np.array([[z_x], [z_y]], dtype=np.float64)
        R = np.diag([measurement_noise, measurement_noise])  # Proper measurement noise matrix

        try:
            S = H @ self._P @ H.T + R
            K = self._P @ H.T @ np.linalg.inv(S)

            y = z - H @ self._state
            self._state = self._state + K @ y
            self._P = (np.eye(4) - K @ H) @ self._P
            self._initialized = True
        except Exception:
            # If update fails, keep predicted state
            pass

        return self._state[0, 0], self._state[1, 0], self._state[2, 0]

    def predict(self, lead_time: float) -> tuple[float, float, float]:
        """
        Predicts target position at future time.

        Args:
            lead_time: Time in seconds to look ahead

        Returns:
            Tuple of (predicted_x, predicted_y, velocity_at_prediction)
        """
        if not self._initialized:
            return 0.5, 0.5, 0.0

        F = self._transition_matrix(lead_time)
        x_pred = F @ self._state
        return x_pred[0, 0], x_pred[1, 0], self._state[2, 0]


class InferenceWorker:
    """Runs exported ONNX/OpenVINO YOLO inference on CPU using only the freshest frame."""

    def __init__(self, model: Optional[YOLO], imgsz: int = 640, conf: float = 0.5):
        self.device = select_compute_device()
        self._model = model
        self._imgsz = imgsz
        self._conf = conf
        self._model_lock = threading.Lock()
        self._queue: collections.deque[np.ndarray] = collections.deque(maxlen=1)
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._latest_result = None
        self._latest_timestamp = 0.0
        self._last_inference_ms = 0.0
        self._stopped = False

        self.thread = threading.Thread(target=self._run, name="yolo-cpu", daemon=True)
        self.thread.start()

    def set_model(self, model: Optional[YOLO]) -> None:
        with self._model_lock:
            self._model = model
        with self._lock:
            self._latest_result = None
            self._latest_timestamp = 0.0
            self._last_inference_ms = 0.0

    def update_settings(self, imgsz: int, conf: float) -> None:
        with self._lock:
            self._imgsz = imgsz
            self._conf = conf

    def submit(self, frame: np.ndarray) -> None:
        self._queue.append(frame)
        self._event.set()

    def get_latest(self) -> tuple[Any, float, float]:
        with self._lock:
            return self._latest_result, self._latest_timestamp, self._last_inference_ms

    def _run(self) -> None:
        while not self._stopped:
            self._event.wait(timeout=0.05)
            self._event.clear()

            if not self._queue:
                continue

            frame = self._queue.popleft()
            with self._model_lock:
                model = self._model
            if model is None:
                continue

            with self._lock:
                imgsz = self._imgsz
                conf = self._conf

            try:
                t0 = time.perf_counter()
                results = model(
                    frame,
                    device=self.device,
                    imgsz=imgsz,
                    conf=conf,
                    verbose=False,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    self._latest_result = results[0]
                    self._latest_timestamp = time.time()
                    self._last_inference_ms = elapsed_ms
            except Exception as exc:
                print(f"[INFERENCE ERROR] {exc}")

    def stop(self) -> None:
        self._stopped = True
        self._event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)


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
    """Computes PD speed scaled from min_speed outside deadband to max_speed at edge."""
    half_span = max(1.0, float(half_span_px))
    norm_error = error_px / half_span
    deadband_norm = deadband_px / half_span

    excess_ratio = min(1.0, max(0.0, (abs(norm_error) - deadband_norm) / max(1e-6, 1.0 - deadband_norm)))
    base_speed = min_speed + excess_ratio * (max_speed - min_speed)

    d_adjust = 0.0
    if is_new_detection and prev_norm_error is not None and 0.01 <= dt <= 0.5:
        norm_vel = (norm_error - prev_norm_error) / dt
        signed_d = kd * norm_vel
        if error_px > 0:
            d_adjust = signed_d * (max_speed - min_speed)
        else:
            d_adjust = -signed_d * (max_speed - min_speed)

    final_speed = int(max(min_speed, min(max_speed, base_speed + d_adjust)))
    return final_speed, norm_error


def apply_hard_endstop(
    move_sign: int,
    desired_speed: int,
    current_encoder: int,
    cfg: dict[str, Any],
) -> tuple[int, bool]:
    """Clamps pan speed to brake safely before hitting physical encoder endstops."""
    if desired_speed <= 0 or move_sign == 0:
        return 0, False

    left_endstop = cfg["left_endstop"]
    right_endstop = cfg["right_endstop"]
    hard_stop_margin = cfg["hard_stop_margin_steps"]

    remaining = (right_endstop - current_encoder) if move_sign > 0 else (current_encoder - left_endstop)
    usable_steps = remaining - hard_stop_margin

    if usable_steps <= 0:
        return 0, True

    t = cfg["stop_latency_sec"]
    a = cfg["max_decel_steps_s2"]
    max_safe_steps_per_sec = a * (-t + ((t * t) + (2.0 * usable_steps / a)) ** 0.5)
    max_safe_xc_speed = int((max_safe_steps_per_sec / cfg["steps_per_degree"]) * 100.0)

    if max_safe_xc_speed < 80:
        return 0, True

    return min(desired_speed, max_safe_xc_speed), False


class AutoTrackerEngine:
    """Thread-safe headless auto-tracking engine managed by the FastAPI appliance."""

    def __init__(self, config_path: Path | str = DEFAULT_CONFIG_PATH):
        self.config_path = Path(config_path)
        self._config_lock = threading.Lock()
        self._config = self._load_config_from_disk()

        self._xc_controller: Optional[CanonXCController] = None
        self._rtsp_reader: Optional[LatestFrameRTSPReader] = None
        self._inference_worker: Optional[InferenceWorker] = None
        self._model: Optional[YOLO] = None
        self._model_error: Optional[str] = None

        self._stream_clients_lock = threading.Lock()
        self._stream_clients = 0

        self._jpeg_lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._jpeg_seq = 0
        self._jpeg_cond = threading.Condition(self._jpeg_lock)

        self._status_lock = threading.Lock()
        self._fps = 0.0
        self._target_detected = False
        self._in_scan_mode = False
        self._active_target_class: Optional[str] = None

        self._running = False
        self._stop_event = threading.Event()
        self._main_thread: Optional[threading.Thread] = None

        # Tracking loop state reset flag (used when pausing/unpausing)
        self._reset_tracking_state_flag = False

        # Kalman filter and slew-rate limiter state
        self._kalman_tracker: Optional[KalmanTracker2D] = None
        self._kalman_valid_detection = False
        self._pan_slew: Optional[SlewRateLimiter] = None
        self._tilt_slew: Optional[SlewRateLimiter] = None

    def _load_config_from_disk(self) -> dict[str, Any]:
        if self.config_path.exists():
            try:
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                return _coerce_config(raw)
            except Exception as exc:
                print(f"[CONFIG WARNING] Failed to read {self.config_path}: {exc}")
        cfg = _coerce_config({})
        self._save_config_to_disk(cfg)
        return cfg

    def _save_config_to_disk(self, cfg: dict[str, Any]) -> None:
        tmp_path = self.config_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(self.config_path)

    def _resolve_model_path(self, model_path_str: str) -> Optional[Path]:
        if not model_path_str:
            return None
        candidate = Path(model_path_str)
        if not candidate.is_absolute():
            candidate = self.config_path.resolve().parent / candidate
        return candidate

    def _load_model_for_config(self, cfg: dict[str, Any]) -> Optional[YOLO]:
        if not cfg["enable_model_inference"]:
            self._model_error = None
            return None
        resolved = self._resolve_model_path(cfg["model_path"])
        if resolved is None or not resolved.exists():
            self._model_error = f"Model not found: {resolved}"
            print(f"[MODEL WARNING] {self._model_error}")
            return None
        try:
            model = YOLO(str(resolved), task="detect")
            self._model_error = None
            print(f"[MODEL] Loaded {resolved} on {select_compute_device()}")
            return model
        except Exception as exc:
            self._model_error = str(exc)
            print(f"[MODEL ERROR] Failed to load {resolved}: {exc}")
            return None

    def _create_xc_controller(self, cfg: dict[str, Any]) -> CanonXCController:
        return CanonXCController(
            camera_ip=cfg["camera_ip"],
            port=cfg["xc_port"],
            username=cfg["xc_username"],
            password=cfg["xc_password"],
            poll_hz=cfg["encoder_poll_hz"],
            default_center=cfg["center_encoder"],
        )

    def start(self) -> None:
        if self._running:
            return
        with self._config_lock:
            cfg = copy.deepcopy(self._config)

        self._stop_event.clear()
        self._model = self._load_model_for_config(cfg)
        self._inference_worker = InferenceWorker(
            self._model,
            imgsz=cfg["inference_imgsz"],
            conf=cfg["confidence_threshold"],
        )
        self._xc_controller = self._create_xc_controller(cfg)
        self._rtsp_reader = LatestFrameRTSPReader(cfg["rtsp_url"])

        self._running = True
        self._main_thread = threading.Thread(target=self._run_loop, name="tracker-main", daemon=True)
        self._main_thread.start()
        print("[ENGINE] AutoTrackerEngine started")

    def stop(self) -> None:
        if not self._running:
            return
        print("[ENGINE] Stopping AutoTrackerEngine...")
        self._running = False
        self._stop_event.set()

        if self._xc_controller is not None:
            self._xc_controller.force_pan_stop()

        if self._main_thread is not None and self._main_thread.is_alive():
            self._main_thread.join(timeout=3.0)

        if self._inference_worker is not None:
            self._inference_worker.stop()
            self._inference_worker = None

        if self._xc_controller is not None:
            self._xc_controller.close()
            self._xc_controller = None

        if self._rtsp_reader is not None:
            self._rtsp_reader.stop()
            self._rtsp_reader = None

        with self._jpeg_cond:
            self._jpeg_cond.notify_all()
        print("[ENGINE] AutoTrackerEngine stopped")

    def set_tracking_enabled(self, enabled: bool) -> dict[str, Any]:
        enabled_bool = bool(enabled)
        with self._config_lock:
            self._config["tracking_enabled"] = enabled_bool
            self._save_config_to_disk(self._config)
            cfg = copy.deepcopy(self._config)

        if not enabled_bool:
            self._reset_tracking_state_flag = True
            if self._xc_controller is not None:
                self._xc_controller.force_pan_stop()
            # Reset Kalman and limiters when tracking disabled
            if cfg.get("kalman_enabled", True) and self._kalman_tracker is not None:
                self._kalman_tracker.reset()
            if cfg.get("slew_rate_enabled", True):
                self._pan_slew = None
                self._tilt_slew = None
        return cfg

    def get_config(self) -> dict[str, Any]:
        with self._config_lock:
            return copy.deepcopy(self._config)

    def update_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        with self._config_lock:
            prev_cfg = copy.deepcopy(self._config)
            merged = copy.deepcopy(self._config)
            merged.update(updates or {})
            new_cfg = _coerce_config(merged)
            self._config = new_cfg
            self._save_config_to_disk(new_cfg)

        if not new_cfg["tracking_enabled"] and prev_cfg["tracking_enabled"]:
            self._reset_tracking_state_flag = True
            if self._xc_controller is not None:
                self._xc_controller.force_pan_stop()
            # Reset Kalman and limiters when tracking disabled
            if new_cfg.get("kalman_enabled", True) and self._kalman_tracker is not None:
                self._kalman_tracker.reset()
            if new_cfg.get("slew_rate_enabled", True):
                self._pan_slew = None
                self._tilt_slew = None

        xc_keys = ("camera_ip", "xc_port", "xc_username", "xc_password", "encoder_poll_hz")
        if any(new_cfg[k] != prev_cfg[k] for k in xc_keys):
            old_xc = self._xc_controller
            if old_xc is not None:
                old_xc.close()
            self._xc_controller = self._create_xc_controller(new_cfg)

        if new_cfg["rtsp_url"] != prev_cfg["rtsp_url"]:
            old_reader = self._rtsp_reader
            if old_reader is not None:
                old_reader.stop()
            self._rtsp_reader = LatestFrameRTSPReader(new_cfg["rtsp_url"])

        model_changed = (
            new_cfg["model_path"] != prev_cfg["model_path"]
            or new_cfg["enable_model_inference"] != prev_cfg["enable_model_inference"]
        )
        if model_changed and self._inference_worker is not None:
            new_model = self._load_model_for_config(new_cfg)
            self._model = new_model
            self._inference_worker.set_model(new_model)

        if self._inference_worker is not None:
            self._inference_worker.update_settings(
                imgsz=new_cfg["inference_imgsz"],
                conf=new_cfg["confidence_threshold"],
            )

        return copy.deepcopy(new_cfg)

    def register_stream_client(self) -> None:
        with self._stream_clients_lock:
            self._stream_clients += 1

    def unregister_stream_client(self) -> None:
        with self._stream_clients_lock:
            self._stream_clients = max(0, self._stream_clients - 1)

    @property
    def stream_clients(self) -> int:
        with self._stream_clients_lock:
            return self._stream_clients

    @contextlib.contextmanager
    def stream_client(self):
        self.register_stream_client()
        try:
            yield
        finally:
            self.unregister_stream_client()

    def get_latest_jpeg(self, last_seq: int = 0, timeout: float = 0.5) -> tuple[Optional[bytes], int]:
        with self._jpeg_cond:
            if self._jpeg_seq == last_seq and self._running:
                self._jpeg_cond.wait(timeout=timeout)
            return self._latest_jpeg, self._jpeg_seq

    def get_status(self) -> dict[str, Any]:
        with self._config_lock:
            cfg = copy.deepcopy(self._config)

        rtsp_reader = self._rtsp_reader
        xc = self._xc_controller
        worker = self._inference_worker

        rtsp_connected = bool(rtsp_reader is not None and rtsp_reader.connected)
        xc_connected = bool(xc is not None and xc.connected)
        enc = xc.get_cached_position() if xc is not None else {"pan": cfg["center_encoder"], "tilt": 0, "zoom": 0}
        _, _, inf_ms = worker.get_latest() if worker is not None else (None, 0.0, 0.0)

        if not rtsp_connected:
            state = "Camera Disconnected"
        elif cfg["tracking_enabled"]:
            state = "Active"
        else:
            state = "Paused"

        with self._status_lock:
            fps = self._fps
            target_detected = self._target_detected
            in_scan_mode = self._in_scan_mode
            active_target_class = self._active_target_class

        return {
            "state": state,
            "tracking_enabled": cfg["tracking_enabled"],
            "rtsp_connected": rtsp_connected,
            "xc_connected": xc_connected,
            "fps": round(fps if rtsp_connected else 0.0, 1),
            "inference_ms": round(inf_ms, 1),
            "stream_clients": self.stream_clients,
            "encoder_pan": enc["pan"],
            "encoder_tilt": enc["tilt"],
            "target_detected": target_detected,
            "active_target_class": active_target_class,
            "in_scan_mode": in_scan_mode,
            "model_path": cfg["model_path"],
            "model_error": self._model_error,
        }

    def _publish_jpeg(self, frame: np.ndarray) -> None:
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            data = encoded.tobytes()
            with self._jpeg_cond:
                self._latest_jpeg = data
                self._jpeg_seq += 1
                self._jpeg_cond.notify_all()

    def _build_disconnected_frame(self, cfg: dict[str, Any]) -> np.ndarray:
        canvas = np.zeros((360, 640, 3), dtype=np.uint8)
        canvas[:] = (24, 28, 36)
        cv2.putText(canvas, "CAMERA DISCONNECTED", (150, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (90, 120, 255), 2)
        status_msg = "Configure RTSP URL in Settings" if not cfg["rtsp_url"] or "USERNAME:PASSWORD@" in cfg["rtsp_url"] else "Waiting for RTSP stream..."
        cv2.putText(canvas, status_msg, (140, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 205, 215), 1)
        return canvas

    def _select_target(
        self,
        latest_result: Any,
        model: Optional[YOLO],
        priority_classes: list[str],
        last_x: int,
        last_y: int,
    ) -> tuple[Optional[tuple[int, int]], Optional[str]]:
        if latest_result is None or model is None or latest_result.boxes is None:
            return None, None

        candidates_by_class: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
        names = getattr(latest_result, "names", None) or getattr(model, "names", {})

        for box in latest_result.boxes:
            class_id = int(box.cls[0])
            class_name = str(names.get(class_id, class_id)).lower()
            if class_name not in priority_classes:
                continue
            coords = box.xyxy[0]
            cx = int((coords[0] + coords[2]) * 0.5)
            cy = int((coords[1] + coords[3]) * 0.5)
            candidates_by_class[class_name].append((cx, cy))

        for target_cls in priority_classes:
            pts = candidates_by_class.get(target_cls)
            if not pts:
                continue
            best_pt = min(pts, key=lambda p: (p[0] - last_x) ** 2 + (p[1] - last_y) ** 2)
            return best_pt, target_cls

        return None, None

    def _draw_overlays(
        self,
        frame: np.ndarray,
        cfg: dict[str, Any],
        latest_result: Any,
        best_target: Optional[tuple[int, int]],
        current_encoder: int,
        latched_endstop_dir: int,
        in_scan_mode: bool,
        scan_start_time: float,
        target_lost_since: Optional[float],
        now: float,
        debug_raw_target_x: Optional[int] = None,
        debug_raw_target_y: Optional[int] = None,
        debug_kalman_target_x: Optional[int] = None,
        debug_kalman_target_y: Optional[int] = None,
    ) -> np.ndarray:
        height, width = frame.shape[:2]
        screen_center_x = width // 2
        screen_center_y = height // 2

        if latest_result is not None:
            annotated = latest_result.plot(img=frame.copy())
        else:
            annotated = frame.copy()

        if best_target is not None:
            tx, ty = best_target
            cv2.circle(annotated, (tx, ty), 8, (0, 0, 255), -1)
            cv2.line(annotated, (screen_center_x, screen_center_y), (tx, ty), (0, 255, 255), 2)

        # Draw debug overlay points when stream viewers exist
        if debug_raw_target_x is not None:
            # Green dot for raw detection center
            cv2.circle(annotated, (debug_raw_target_x, debug_raw_target_y), 4, (0, 255, 0), -1)
        
        if debug_kalman_target_x is not None and debug_kalman_target_y is not None:
            # Cyan dot for Kalman predicted position
            cv2.circle(annotated, (debug_kalman_target_x, debug_kalman_target_y), 5, (0, 255, 255), -1)
        cv2.rectangle(
            annotated,
            (screen_center_x - cfg["deadband_enter_x"], screen_center_y - cfg["deadband_enter_y"]),
            (screen_center_x + cfg["deadband_enter_x"], screen_center_y + cfg["deadband_enter_y"]),
            (255, 255, 0),
            1,
        )
        cv2.drawMarker(
            annotated,
            (screen_center_x, screen_center_y),
            (255, 0, 0),
            cv2.MARKER_CROSS,
            20,
            2,
        )

        if not cfg["tracking_enabled"]:
            cv2.putText(annotated, "TRACKING PAUSED", (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
        elif in_scan_mode:
            time_remaining = max(0.0, cfg["scan_duration_seconds"] - (now - scan_start_time))
            cv2.putText(annotated, f"SCAN MODE: {time_remaining:.1f}s", (10, height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        elif target_lost_since is not None:
            debounce_left = max(0.0, cfg["target_lost_debounce_seconds"] - (now - target_lost_since))
            cv2.putText(annotated, f"TARGET LOST HOLD: {debounce_left:.2f}s", (10, height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

        if cfg["debug_encoder_tracking"]:
            encoder_delta = current_encoder - cfg["center_encoder"]
            warning_steps = int(cfg["safe_limit_steps"] * 0.95)
            cv2.putText(annotated, f"ENC: {current_encoder:+d}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(annotated, f"DELTA: {encoder_delta:+d} steps", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.putText(annotated, f"LIM: {cfg['left_endstop']} to {cfg['right_endstop']}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            if latched_endstop_dir != 0:
                side_label = "RIGHT" if latched_endstop_dir > 0 else "LEFT"
                cv2.putText(annotated, f"ENDSTOP HARD-STOP ({side_label})", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            if abs(encoder_delta) > warning_steps:
                remaining_pct = max(0, int(100 - (abs(encoder_delta) / cfg["safe_limit_steps"] * 100)))
                cv2.putText(annotated, f"WARNING: {remaining_pct}% margin left", (10, height - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        return annotated

    def _run_loop(self) -> None:
        frame_count = 0
        fps_window_start = time.monotonic()
        fps_frame_count = 0

        target_last_x: Optional[int] = None
        target_last_y: Optional[int] = None
        target_lost_side = 0
        pan_active = False
        tilt_active = False
        latched_endstop_dir = 0

        # Debug overlay tracking: store raw target and Kalman-predicted target separately
        debug_raw_target_x: Optional[int] = None
        debug_raw_target_y: Optional[int] = None
        debug_kalman_target_x: Optional[int] = None
        debug_kalman_target_y: Optional[int] = None

        prev_norm_error_x: Optional[float] = None
        prev_norm_error_y: Optional[float] = None
        last_processed_det_ts = 0.0
        last_frame_mono = 0.0

        target_lost_since: Optional[float] = None
        last_detection_time: float = 0.0
        in_scan_mode = False
        scan_start_time = 0.0
        last_disconnected_frame_ts = 0.0

        while self._running and not self._stop_event.is_set():
            with self._config_lock:
                cfg = copy.deepcopy(self._config)

            rtsp_reader = self._rtsp_reader
            xc = self._xc_controller
            worker = self._inference_worker
            model = self._model

            # Track last frame sequence for event-driven retrieval
            last_frame_seq = 0

            if self._reset_tracking_state_flag:
                self._reset_tracking_state_flag = False
                pan_active = False
                tilt_active = False
                prev_norm_error_x = None
                prev_norm_error_y = None
                target_lost_since = None
                last_detection_time = 0.0
                in_scan_mode = False
                target_lost_side = 0
                # Reset debug overlay tracking variables
                debug_raw_target_x = None
                debug_kalman_target_x = None

            if rtsp_reader is not None:
                frame, frame_ts, last_frame_seq = rtsp_reader.get_latest_frame(last_seq=last_frame_seq, timeout=0.1)
                ret = frame is not None
            else:
                ret, frame = False, None
            if not ret or frame is None:
                with self._status_lock:
                    self._fps = 0.0
                    self._target_detected = False
                    self._in_scan_mode = False
                    self._active_target_class = None

                if self.stream_clients > 0:
                    now_mono = time.monotonic()
                    if now_mono - last_disconnected_frame_ts >= 0.5:
                        last_disconnected_frame_ts = now_mono
                        self._publish_jpeg(self._build_disconnected_frame(cfg))
                time.sleep(0.1)
                continue

            frame_count += 1
            fps_frame_count += 1
            now_mono = time.monotonic()
            if now_mono - fps_window_start >= 1.0:
                measured_fps = fps_frame_count / (now_mono - fps_window_start)
                with self._status_lock:
                    self._fps = measured_fps
                fps_window_start = now_mono
                fps_frame_count = 0

            height, width = frame.shape[:2]
            screen_center_x = width // 2
            screen_center_y = height // 2
            if target_last_x is None or target_last_y is None:
                target_last_x, target_last_y = screen_center_x, screen_center_y

            now = time.time()
            has_viewers = self.stream_clients > 0
            should_infer = cfg["tracking_enabled"] or has_viewers

            if worker is not None and model is not None and should_infer and (frame_count % 2 == 0):
                worker.submit(frame)

            if worker is not None and should_infer:
                latest_result, det_ts, _ = worker.get_latest()
            else:
                latest_result, det_ts = None, 0.0

            is_new_detection = det_ts > last_processed_det_ts
            det_dt = (det_ts - last_processed_det_ts) if last_processed_det_ts > 0.0 else 0.0
            if is_new_detection:
                last_processed_det_ts = det_ts

            current_encoder = xc.get_cached_position()["pan"] if xc is not None else cfg["center_encoder"]

            # Compute loop_dt for Kalman filter and SlewRateLimiter (time since last iteration)
            now_mono = time.monotonic()
            loop_dt = now_mono - last_frame_mono
            last_frame_mono = now_mono
            loop_dt = max(0.005, min(0.25, loop_dt))  # Clamp to reasonable range

            best_target, best_class = self._select_target(
                latest_result,
                model,
                cfg["target_class_priority"],
                target_last_x,
                target_last_y,
            )

            # Track last detection time for Kalman coasting when target is lost
            if best_target is not None:
                last_detection_time = now

            if cfg["tracking_enabled"] and xc is not None:
                if best_target is not None:
                    target_x, target_y = best_target
                    target_last_x, target_last_y = target_x, target_y
                    target_lost_since = None
                    in_scan_mode = False
                    target_lost_side = 0

                    # Initialize/reset Kalman tracker on first valid detection or config change
                    kalman_enabled = cfg.get("kalman_enabled", True)
                    if kalman_enabled:
                        if self._kalman_tracker is None:
                            lead_sec = cfg.get("kalman_lead_sec", 0.10)
                            coast_sec = cfg.get("kalman_coast_sec", 0.25)
                            process_noise = cfg.get("kalman_process_noise", 1.0)
                            self._kalman_tracker = KalmanTracker2D(lead_sec=lead_sec, coast_sec=coast_sec)
                            # Set process noise attribute for use in update
                            object.__setattr__(self._kalman_tracker, "_process_noise", process_noise)
                        else:
                            # Reset Kalman if config changed to disable and re-enable
                            if not kalman_enabled:
                                self._kalman_tracker.reset()

                    # Update Kalman tracker with normalized detection position
                    kalman_target_x_norm = target_x / width if width > 0 else 0.5
                    kalman_target_y_norm = target_y / height if height > 0 else 0.5
                    
                    # Apply framing offset for vertical centering adjustment
                    framing_offset_y = cfg.get("framing_offset_y", 0.0)
                    kalman_target_y_norm = clamp(kalman_target_y_norm + framing_offset_y, 0.01, 0.99)
                    
                    debug_kalman_target_y: Optional[int] = None

                    if kalman_enabled and self._kalman_tracker is not None:
                        # Coasting mode: use predict() when target lost, update() when target present
                        kalman_coast_sec = cfg.get("kalman_coast_sec", 0.25)
                        
                        if best_target is None and kalman_enabled and self._kalman_tracker._initialized:
                            elapsed = now - last_detection_time
                            coasting_duration = max(0.0, kalman_coast_sec - elapsed)
                            
                            # Coasting: predict forward without new measurements
                            if coasting_duration > 0.0:
                                _, _, vx_state = self._kalman_tracker.predict(cfg.get("kalman_lead_sec", 0.10))
                                debug_kalman_target_x = int((self._kalman_tracker._state[0, 0] * width))
                                debug_kalman_target_y = int((self._kalman_tracker._state[1, 0] * height))
                            else:
                                # Not coasting yet, do normal update with measurement
                                kalman_pred_x, kalman_pred_y, vx_state = self._kalman_tracker.update(kalman_target_x_norm, kalman_target_y_norm)
                        else:
                            # Normal operation with target present
                            kalman_pred_x, kalman_pred_y, vx_state = self._kalman_tracker.update(kalman_target_x_norm, kalman_target_y_norm)

                        # Look-ahead framing: shift horizontal setpoint based on predicted velocity (vx)
                        lookahead_enabled = cfg.get("lookahead_enabled", True)
                        lookahead_x_gain = cfg.get("lookahead_x_gain", 0.15)
                        lookahead_max_offset = cfg.get("lookahead_max_offset", 0.12)

                        if lookahead_enabled:
                            look_offset_x = vx_state * cfg["kalman_lead_sec"] * lookahead_x_gain
                            look_offset_x = min(abs(look_offset_x), lookahead_max_offset)
                            look_offset_x = look_offset_x if vx_state >= 0 else -look_offset_x
                            kalman_target_x_norm = clamp(kalman_pred_x + look_offset_x, 0.01, 0.99)

                        # Convert normalized Kalman target to pixel coordinates (use full width/height, not screen_center)
                        kalman_target_x_px = int(kalman_target_x_norm * width)
                        kalman_target_y_px = int(kalman_target_y_norm * height)

                        # Store debug tracking variables for overlay visualization
                        debug_raw_target_x = target_x
                        debug_raw_target_y = target_y
                        debug_kalman_target_x = kalman_target_x_px
                        debug_kalman_target_y = kalman_target_y_px
                    else:
                        debug_raw_target_x = None
                        debug_kalman_target_x = None

                    # Use raw target if Kalman not enabled or no prediction available
                    error_x_px, error_y_px = (target_x - screen_center_x, target_y - screen_center_y) \
                        if not kalman_enabled or self._kalman_tracker is None else \
                        (kalman_target_x_px - screen_center_x, kalman_target_y_px - screen_center_y)

                    thresh_x = cfg["deadband_exit_x"] if pan_active else cfg["deadband_enter_x"]
                    thresh_y = cfg["deadband_exit_y"] if tilt_active else cfg["deadband_enter_y"]

                    pan_dir = 0x03
                    pan_speed = 0
                    tilt_dir = 0x03
                    tilt_speed = 0

                    if abs(error_x_px) > thresh_x:
                        move_sign = 1 if error_x_px > 0 else -1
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
                                error_px=error_x_px,
                                half_span_px=screen_center_x,
                                deadband_px=thresh_x,
                                min_speed=cfg["min_pan_speed"],
                                max_speed=cfg["max_pan_speed"],
                                kd=cfg["pan_kd"],
                                prev_norm_error=prev_norm_error_x,
                                dt=det_dt,
                                is_new_detection=is_new_detection,
                            )
                            if is_new_detection:
                                prev_norm_error_x = norm_err_x

                            # Apply SlewRateLimiter for smooth speed transitions
                            slew_enabled = cfg.get("slew_rate_enabled", True)
                            max_pan_accel = cfg.get("max_pan_accel", 800.0)
                            if slew_enabled and self._pan_slew is None:
                                self._pan_slew = SlewRateLimiter(max_accel=max_pan_accel, dt=det_dt)
                            pan_speed = self._pan_slew.update(move_sign * raw_pan_speed, det_dt) if slew_enabled else int(raw_pan_speed)

                            pan_speed, hit_limit = apply_hard_endstop(move_sign, pan_speed, current_encoder, cfg)
                            if hit_limit:
                                latched_endstop_dir = move_sign
                                pan_active = False
                                pan_dir = 0x03
                                pan_speed = 0
                                xc.force_pan_stop()
                    else:
                        pan_active = False
                        prev_norm_error_x = None

                    if abs(error_y_px) > thresh_y:
                        tilt_active = True
                        tilt_dir = 0x02 if error_y_px > 0 else 0x01
                        raw_tilt_speed, norm_err_y = compute_axis_speed(
                            error_px=error_y_px,
                            half_span_px=screen_center_y,
                            deadband_px=thresh_y,
                            min_speed=cfg["min_tilt_speed"],
                            max_speed=cfg["max_tilt_speed"],
                            kd=cfg["tilt_kd"],
                            prev_norm_error=prev_norm_error_y,
                            dt=det_dt,
                            is_new_detection=is_new_detection,
                        )
                        if is_new_detection:
                            prev_norm_error_y = norm_err_y

                        # Apply SlewRateLimiter for smooth speed transitions
                        slew_enabled = cfg.get("slew_rate_enabled", True)
                        max_tilt_accel = cfg.get("max_tilt_accel", 400.0)
                        if slew_enabled and self._tilt_slew is None:
                            self._tilt_slew = SlewRateLimiter(max_accel=max_tilt_accel, dt=det_dt)
                        tilt_speed = self._tilt_slew.update(tilt_dir * raw_tilt_speed, det_dt) if slew_enabled else int(raw_tilt_speed)

                        tilt_speed, hit_limit = apply_hard_endstop(tilt_dir, tilt_speed, current_encoder, cfg)
                        if hit_limit:
                            tilt_active = False
                            xc.stop()
                    else:
                        tilt_active = False
                        prev_norm_error_y = None

                    xc.move(pan_dir, tilt_dir, pan_speed, tilt_speed)
                else:
                    pan_active = False
                    tilt_active = False
                    prev_norm_error_x = None
                    prev_norm_error_y = None

                    if target_lost_since is None:
                        target_lost_since = now
                        xc.stop()

                    if (now - target_lost_since) >= cfg["target_lost_debounce_seconds"]:
                        if not in_scan_mode:
                            in_scan_mode = True
                            scan_start_time = now
                            if target_lost_side == 0:
                                target_lost_side = -1 if target_last_x < screen_center_x else 1

                        base_scan_speed = min(int(cfg["max_pan_speed"] * cfg["scan_speed_multiplier"]), 10000)

                        if target_lost_side < 0 and current_encoder <= (cfg["left_endstop"] + cfg["hard_stop_margin_steps"]):
                            target_lost_side = 1
                            scan_start_time = now
                            latched_endstop_dir = 0
                        elif target_lost_side > 0 and current_encoder >= (cfg["right_endstop"] - cfg["hard_stop_margin_steps"]):
                            target_lost_side = -1
                            scan_start_time = now
                            latched_endstop_dir = 0

                        scan_speed, hit_limit = apply_hard_endstop(target_lost_side, base_scan_speed, current_encoder, cfg)
                        if hit_limit:
                            xc.force_pan_stop()
                            target_lost_side *= -1
                            scan_start_time = now
                        else:
                            scan_dir = 0x01 if target_lost_side < 0 else 0x02
                            xc.move(scan_dir, 0x03, scan_speed, 0)

                        if (now - scan_start_time) >= cfg["scan_duration_seconds"]:
                            in_scan_mode = False
                            target_lost_side *= -1
                            xc.stop()

            with self._status_lock:
                self._target_detected = best_target is not None
                self._in_scan_mode = in_scan_mode and cfg["tracking_enabled"]
                self._active_target_class = best_class

            # CPU-saving stream: only annotate and JPEG-encode when Web GUI viewers exist
            if has_viewers:
                annotated = self._draw_overlays(
                    frame=frame,
                    cfg=cfg,
                    latest_result=latest_result,
                    best_target=best_target,
                    current_encoder=current_encoder,
                    latched_endstop_dir=latched_endstop_dir,
                    in_scan_mode=in_scan_mode,
                    scan_start_time=scan_start_time,
                    target_lost_since=target_lost_since,
                    now=now,
                    debug_raw_target_x=debug_raw_target_x,
                    debug_raw_target_y=debug_raw_target_y,
                    debug_kalman_target_x=debug_kalman_target_x,
                    debug_kalman_target_y=debug_kalman_target_y,
                )
                self._publish_jpeg(annotated)
