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
    "min_pan_speed": 150,
    "max_pan_speed": 4500,
    "min_tilt_speed": 150,
    "max_tilt_speed": 1500,
    "pan_kd": 0.15,
    "tilt_kd": 0.10,
    "target_lost_debounce_seconds": 0.6,
    # Deprecated: SCAN no longer bounces mid-court on a timer; kept for config compatibility.
    "scan_duration_seconds": 2.0,
    "scan_speed_multiplier": 0.40,
    # Multi-cue play gravity + recovery (CP2/CP3 keys, formalized)
    "use_bytetrack": True,
    "secondary_cluster_classes": ["person", "player"],
    "secondary_hold_seconds": 2.0,
    "neutral_tilt_encoder": 0,
    "reacquire_confirm_frames": 2,
    # Tier-3 motion cue thresholds
    "motion_diff_threshold": 24,
    "motion_min_area_ratio": 0.02,
    # Action-box adaptations (Approach 1/2 add-ons)
    "bbox_jitter_threshold": 0.20,
    "bbox_noise_scale": 8.0,
    "min_reacquire_area_ratio": 0.002,
    # Approach 3: court-zone virtual director (edge-aware framing + tilt curve + recovery)
    "safe_margin_x_pct": 0.15,
    "anchor_smoothing_alpha": 0.25,
    "use_framing_anchor": True,
    "use_court_tilt_curve": True,
    # Standard upright camera: 0x01 "up" increases c.1.tilt; inverted mounting flips it.
    "tilt_encoder_inverted": False,
    "left_hoop_pan": -2800,
    "right_hoop_pan": 2800,
    "left_hoop_tilt": 0,
    "midcourt_tilt": 0,
    "right_hoop_tilt": 0,
    "tilt_curve_deadband_steps": 25,
    "fast_break_vel_threshold": 500.0,
    "fast_break_slew_sec": 1.2,
    "hoop_hold_sec": 1.5,
    "extended_loss_reset_sec": 2.0,
    "reset_pan_speed": 1800,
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
    # Coasting: keep driving (decayed) for this long after the last detection
    "kalman_coast_sec": 0.60,
    "coast_velocity_decay": 2.5,
    # World-space tracking helpers
    "camera_hfov_deg": 55.0,
    "outlier_gate_norm": 0.35,
    # Look-ahead framing (velocity-based horizontal lead)
    "lookahead_enabled": True,
    "lookahead_x_gain": 0.15,
    "lookahead_max_offset": 0.12,
    "framing_offset_y": 0.0,
    # Nonlinear error-to-speed shaping (>1 = gentler start outside deadband)
    "speed_curve_exponent": 1.6,
    # Slew-rate limiter (smooth speed transitions)
    "slew_rate_enabled": True,
    "max_pan_accel": 3500.0,
    "max_tilt_accel": 1500.0,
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

    # Multi-cue play gravity + recovery keys (formalized in CP4)
    cfg["use_bytetrack"] = bool(cfg.get("use_bytetrack", True))
    raw_secondary = cfg.get("secondary_cluster_classes")
    if isinstance(raw_secondary, str):
        secondary_items = [p.strip().lower() for p in raw_secondary.split(",") if p.strip()]
    elif isinstance(raw_secondary, (list, tuple)):
        secondary_items = [str(p).strip().lower() for p in raw_secondary if str(p).strip()]
    else:
        secondary_items = []
    cfg["secondary_cluster_classes"] = secondary_items or ["person", "player"]
    cfg["secondary_hold_seconds"] = max(0.1, float(cfg.get("secondary_hold_seconds", 2.0)))
    cfg["neutral_tilt_encoder"] = int(cfg.get("neutral_tilt_encoder", 0))
    cfg["reacquire_confirm_frames"] = max(1, int(cfg.get("reacquire_confirm_frames", 2)))

    # Approach 3: court-zone virtual director keys (CP4)
    cfg["safe_margin_x_pct"] = min(0.49, max(0.0, float(cfg.get("safe_margin_x_pct", 0.15))))
    cfg["anchor_smoothing_alpha"] = min(1.0, max(0.01, float(cfg.get("anchor_smoothing_alpha", 0.25))))
    cfg["use_framing_anchor"] = bool(cfg.get("use_framing_anchor", True))
    cfg["use_court_tilt_curve"] = bool(cfg.get("use_court_tilt_curve", True))
    cfg["tilt_encoder_inverted"] = bool(cfg.get("tilt_encoder_inverted", False))
    cfg["left_hoop_pan"] = int(cfg.get("left_hoop_pan", -2800))
    cfg["right_hoop_pan"] = int(cfg.get("right_hoop_pan", 2800))
    cfg["left_hoop_tilt"] = int(cfg.get("left_hoop_tilt", 0))
    cfg["midcourt_tilt"] = int(cfg.get("midcourt_tilt", 0))
    cfg["right_hoop_tilt"] = int(cfg.get("right_hoop_tilt", 0))
    cfg["tilt_curve_deadband_steps"] = max(0, int(cfg.get("tilt_curve_deadband_steps", 25)))
    cfg["fast_break_vel_threshold"] = max(1.0, float(cfg.get("fast_break_vel_threshold", 500.0)))
    cfg["fast_break_slew_sec"] = min(10.0, max(0.1, float(cfg.get("fast_break_slew_sec", 1.2))))
    cfg["hoop_hold_sec"] = min(30.0, max(0.0, float(cfg.get("hoop_hold_sec", 1.5))))
    cfg["extended_loss_reset_sec"] = min(60.0, max(0.0, float(cfg.get("extended_loss_reset_sec", 2.0))))
    cfg["reset_pan_speed"] = max(1, int(cfg.get("reset_pan_speed", 1800)))
    cfg["motion_diff_threshold"] = max(1, int(cfg.get("motion_diff_threshold", 24)))
    cfg["motion_min_area_ratio"] = max(0.0, min(1.0, float(cfg.get("motion_min_area_ratio", 0.02))))

    # Action-box adaptations (Approach 1/2 add-ons)
    cfg["bbox_jitter_threshold"] = min(1.0, max(0.01, float(cfg.get("bbox_jitter_threshold", 0.20))))
    cfg["bbox_noise_scale"] = min(50.0, max(0.0, float(cfg.get("bbox_noise_scale", 8.0))))
    cfg["min_reacquire_area_ratio"] = min(0.5, max(0.0, float(cfg.get("min_reacquire_area_ratio", 0.002))))

    cfg["deadband_enter_x"] = max(0, int(cfg.get("deadband_enter_x", 120)))
    cfg["deadband_exit_x"] = max(0, min(cfg["deadband_enter_x"], int(cfg.get("deadband_exit_x", 80))))
    cfg["deadband_enter_y"] = max(0, int(cfg.get("deadband_enter_y", 100)))
    cfg["deadband_exit_y"] = max(0, min(cfg["deadband_enter_y"], int(cfg.get("deadband_exit_y", 65))))

    cfg["min_pan_speed"] = max(10, min(10000, int(cfg.get("min_pan_speed", 150))))
    cfg["max_pan_speed"] = max(cfg["min_pan_speed"], min(10000, int(cfg.get("max_pan_speed", 4500))))
    cfg["min_tilt_speed"] = max(10, min(10000, int(cfg.get("min_tilt_speed", 150))))
    cfg["max_tilt_speed"] = max(cfg["min_tilt_speed"], min(10000, int(cfg.get("max_tilt_speed", 1500))))
    cfg["pan_kd"] = float(cfg.get("pan_kd", 0.15))
    cfg["tilt_kd"] = float(cfg.get("tilt_kd", 0.10))

    cfg["target_lost_debounce_seconds"] = max(0.0, float(cfg.get("target_lost_debounce_seconds", 0.6)))
    cfg["scan_duration_seconds"] = max(0.1, float(cfg.get("scan_duration_seconds", 2.0)))
    cfg["scan_speed_multiplier"] = max(0.05, min(1.0, float(cfg.get("scan_speed_multiplier", 0.40))))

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
    cfg["kalman_coast_sec"] = min(5.0, max(0.0, float(cfg.get("kalman_coast_sec", 0.60))))
    cfg["coast_velocity_decay"] = max(0.0, float(cfg.get("coast_velocity_decay", 2.5)))

    # World-space tracking helpers
    cfg["camera_hfov_deg"] = min(170.0, max(10.0, float(cfg.get("camera_hfov_deg", 55.0))))
    cfg["outlier_gate_norm"] = min(1.0, max(0.05, float(cfg.get("outlier_gate_norm", 0.35))))

    # Look-ahead framing parameters
    cfg["lookahead_enabled"] = bool(cfg.get("lookahead_enabled", True))
    cfg["lookahead_x_gain"] = float(cfg.get("lookahead_x_gain", 0.15))
    cfg["lookahead_max_offset"] = float(cfg.get("lookahead_max_offset", 0.12))
    cfg["framing_offset_y"] = float(cfg.get("framing_offset_y", 0.0))

    # Nonlinear error-to-speed shaping
    cfg["speed_curve_exponent"] = min(4.0, max(1.0, float(cfg.get("speed_curve_exponent", 1.6))))

    # Slew-rate limiter parameters
    cfg["slew_rate_enabled"] = bool(cfg.get("slew_rate_enabled", True))
    cfg["max_pan_accel"] = float(cfg.get("max_pan_accel", 3500.0))
    cfg["max_tilt_accel"] = float(cfg.get("max_tilt_accel", 1500.0))

    return cfg


def _pan_stop_bypass(params: dict[str, Any], last_sent_pan: Optional[str]) -> bool:
    """True when `params` halts pan motion and must bypass the command rate limiter.

    Pure stops (pan+tilt "stop") always qualify, as does any mixed command that transitions
    into a pan-stop while the previously sent command was panning — an endstop-driven halt
    must never queue behind the ~25 Hz motion rate limit.
    """
    if params.get("c.1.pan") != "stop":
        return False
    return params.get("c.1.tilt") == "stop" or last_sent_pan != "stop"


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
        self._last_sent_pan: Optional[str] = None  # last sent c.1.pan value; drives stop bypass
        self._cmd_lock = threading.Lock()

        self._pos_lock = threading.Lock()
        self._cached_position = {"pan": default_center, "tilt": 0, "zoom": 0}
        self._pos_history: collections.deque[tuple[float, float, float, float]] = collections.deque(maxlen=120)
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
                stop_bypass = _pan_stop_bypass(params, self._last_sent_pan)

            # Safety bypass for stop commands: send immediately without rate limit.
            while not stop_bypass and not self._stopped:
                remaining = self._min_cmd_interval - (time.monotonic() - self._last_cmd_time)
                if remaining <= 0:
                    break
                # Sleep only the rate-limit window; a stop command or newer move wakes us.
                # Poll in short slices so _stopped and newly queued commands are noticed promptly.
                self._cmd_event.wait(timeout=min(remaining, 0.05))
                self._cmd_event.clear()
                with self._cmd_lock:
                    queued = self._cmd_queue[-1] if self._cmd_queue else None
                if queued is not None:
                    # A newer command arrived during the wait and replaces this stale motion.
                    params = self._cmd_queue.popleft()
                    cmd_tuple = tuple(sorted(params.items()))
                    with self._cmd_lock:
                        dup = cmd_tuple == self._last_sent_cmd
                        stop_bypass = _pan_stop_bypass(params, self._last_sent_pan)
                    if dup:
                        params = None  # duplicate of the last sent command; drop it
                        break
                    if stop_bypass:
                        break  # newer stop supersedes this motion command; send it immediately

            if self._stopped or params is None:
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
                        self._last_sent_pan = params.get("c.1.pan")
            except requests.RequestException as exc:
                self._log_error_throttled(f"[XC ERROR] Control request failed: {exc}")
                # Stale socket recovery: close and rebuild session on error
                self._cmd_session.close()
                self._cmd_session = self._build_session()
            # Rate-limit timestamp is recorded AFTER the HTTP call so spacing between sends
            # reflects real command cadence, not queue time.
            self._last_cmd_time = time.monotonic()

    def _poll_encoder_loop(self) -> None:
        while not self._stopped:
            if not self.enabled:
                time.sleep(0.5)
                continue
            try:
                pos = self._fetch_encoder_position(self._poll_session)
                ts = time.monotonic()
                with self._pos_lock:
                    self._cached_position = pos
                    self._pos_history.append((ts, float(pos["pan"]), float(pos["tilt"]), float(pos["zoom"])))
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

    def get_position_at(self, ts: float) -> dict[str, float]:
        """Encoder position at monotonic timestamp `ts`.

        Pan is linearly interpolated between bracketing samples; tilt/zoom come from the
        nearest sample. Falls back to _cached_position when history is empty, and clamps
        to the oldest/newest sample outside the recorded range.
        """
        with self._pos_lock:
            if not self._pos_history:
                cached = self._cached_position
                return {"pan": float(cached["pan"]), "tilt": float(cached["tilt"]), "zoom": float(cached["zoom"])}
            history = list(self._pos_history)

        if ts <= history[0][0] or ts >= history[-1][0]:
            _, pan, tilt, zoom = history[0] if ts <= history[0][0] else history[-1]
            return {"pan": float(pan), "tilt": float(tilt), "zoom": float(zoom)}

        # Binary search for bracketing samples (history is time-ordered)
        lo, hi = 0, len(history) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if history[mid][0] <= ts:
                lo = mid
            else:
                hi = mid

        t_a, pan_a, tilt_a, _zoom_a = history[lo]
        t_b, pan_b, tilt_b, zoom_b = history[hi]
        span = t_b - t_a
        alpha = 0.0 if span <= 1e-9 else (ts - t_a) / span
        near = history[lo] if (ts - t_a) <= (t_b - ts) else history[hi]
        return {
            "pan": pan_a + (pan_b - pan_a) * alpha,
            "tilt": float(near[2]),
            "zoom": float(near[3]),
        }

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
            self._last_sent_pan = None  # next stop/mixed command bypasses the rate limiter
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
        self._cond = threading.Condition()
        self._grabber_thread = threading.Thread(target=self._grabber_loop, name="rtsp-latest-frame", daemon=True)

        # Frozen-frame detection - initialize to current time so watchdog doesn't trigger on startup
        now = time.monotonic()
        self._last_new_frame_time: float = now
        self._frozen_threshold_sec = 2.5
        self._reconnect_delay_sec = 0.5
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
            with self._cond:
                self._cap = None
                self._frame = None
                self._timestamp = 0.0
            return

        # Set low-latency FFmpeg options
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            with self._cond:
                self._cap = None
                self._frame = None
                self._timestamp = 0.0
            return

        # Set buffersize to 1 for lowest latency
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        with self._cond:
            self._cap = cap

    def _grabber_loop(self) -> None:
        """Background thread that continuously grabs the latest frame."""
        while not self._stopped:
            try:
                with self._cond:
                    cap = self._cap
                if cap is None or not cap.isOpened():
                    time.sleep(0.5)
                    self._init_capture()
                    with self._cond:
                        if self._cap is not None and self._cap.isOpened():
                            self._last_new_frame_time = time.monotonic()
                    continue

                now = time.monotonic()
                if (now - self._last_new_frame_time) > self._frozen_threshold_sec:
                    print(f"[RTSP WATCHDOG] Stream frozen for {self._frozen_threshold_sec}s, reconnecting...")
                    cap.release()
                    self._init_capture()
                    with self._cond:
                        if self._cap is not None and self._cap.isOpened():
                            self._last_new_frame_time = time.monotonic()
                    continue

                status, frame = cap.read()

                if status and frame is not None and len(frame) > 0:
                    with self._cond:
                        self._frame = frame
                        self._timestamp = time.monotonic()
                        self._last_new_frame_time = self._timestamp
                        self._frame_seq += 1
                        self._cond.notify_all()
                else:
                    with self._cond:
                        if self._cap is not None:
                            self._cap.release()
                            self._cap = None
                    time.sleep(0.1)

            except Exception as exc:
                print(f"[RTSP GRABBER] Error: {exc}")
                time.sleep(0.1)

    def get_latest_frame(self, last_seq: int = 0, timeout: float = 0.1) -> tuple[Optional[np.ndarray], float, int]:
        """Get the most recent frame, waiting up to timeout if sequence matches."""
        with self._cond:
            if not self._stopped and (self._frame is None or self._frame_seq == last_seq):
                self._cond.wait(timeout=timeout)

            if self._frame is None:
                return None, 0.0, last_seq

            if self._frame_seq != last_seq:
                return self._frame.copy(), self._timestamp, self._frame_seq

            return None, self._timestamp, last_seq

    def stop(self) -> None:
        """Stop the grabber thread and release resources."""
        self._stopped = True
        with self._cond:
            self._cond.notify_all()
            if self._cap is not None:
                self._cap.release()
                self._cap = None

        if self._grabber_thread.is_alive():
            self._grabber_thread.join(timeout=1.0)

    @property
    def connected(self) -> bool:
        with self._cond:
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


# Residual slew speed (XC units) at/above which we creep instead of snap-stopping.
SLEW_OUTPUT_THRESHOLD = 10.0


def _slew_vel_to_dir_speed(signed_vel: float, threshold: float = SLEW_OUTPUT_THRESHOLD) -> tuple[int, int]:
    """Convert a slewed signed velocity into (direction_sign, speed).

    Direction is derived strictly from the ACTUAL slewed velocity — never from the desired
    target sign — so a limiter decelerating through zero can never command motion in the
    reversed direction. Below threshold returns (0, 0) = no motion.
    """
    if abs(signed_vel) < threshold:
        return 0, 0
    return (1 if signed_vel > 0 else -1), abs(int(signed_vel))


def _tilt_step_vel_to_cmd(
    signed_vel: float, inverted: bool, threshold: float = SLEW_OUTPUT_THRESHOLD
) -> tuple[int, int]:
    """Convert an encoder-step-signed tilt slew velocity into (tilt_dir, tilt_speed).

    `_tilt_slew` operates strictly in encoder-step sign (+ = increasing c.1.tilt). This maps
    it back to a protocol direction honoring `tilt_encoder_inverted`: on a standard upright
    camera 0x01 ("up") increases c.1.tilt; inverted mounting flips which command achieves an
    increase. Below threshold returns (0x03, 0) = stop tilt.
    """
    if abs(signed_vel) < threshold:
        return 0x03, 0
    enc_sign = 1 if signed_vel > 0 else -1
    if inverted:
        enc_sign = -enc_sign
    return (0x01 if enc_sign > 0 else 0x02), abs(int(signed_vel))


def pixel_x_to_world_pan_deg(
    target_x: float,
    width: int,
    enc_pan_steps_at_capture: float,
    steps_per_deg: float,
    hfov_deg: float,
) -> float:
    """Converts a screen-space x pixel to an absolute world pan angle (degrees).

    The target's offset from the screen center is mapped through the camera HFOV and
    added to the encoder pan at capture time. Positive result = target right of center,
    which corresponds to increasing encoder values (right_endstop > left_endstop).
    """
    if width <= 0 or steps_per_deg <= 0 or hfov_deg <= 0:
        return enc_pan_steps_at_capture / max(steps_per_deg, 1e-9)
    offset_px = target_x - width * 0.5
    offset_deg = offset_px * (hfov_deg / width)
    return enc_pan_steps_at_capture / steps_per_deg + offset_deg


def world_pan_deg_to_error_px(
    world_pan_deg: float,
    width: int,
    current_enc_pan_steps: float,
    steps_per_deg: float,
    hfov_deg: float,
) -> float:
    """Converts a world pan angle to a screen error in pixels relative to center.

    Positive return = target is right of screen center = camera should increase encoder.
    This is the inverse mapping of pixel_x_to_world_pan_deg using the *current* encoder
    position instead of the capture-time one, so camera motion cancels out.
    """
    if width <= 0 or steps_per_deg <= 0 or hfov_deg <= 0:
        return 0.0
    delta_deg = world_pan_deg - current_enc_pan_steps / steps_per_deg
    return delta_deg * (width / hfov_deg)


class SlewRateLimiter:
    """Smooths velocity commands with configurable acceleration and 2x faster deceleration toward zero."""

    def __init__(self, max_accel: float = 800.0, dt: float = 1.0 / 30.0):
        self._max_accel = max_accel
        self._dt = dt
        self._current_velocity = 0.0

    def update(self, signed_target_velocity: float, dt: float, max_accel: Optional[float] = None) -> float:
        """
        Updates the smoothed velocity with slew-rate limiting.

        Args:
            signed_target_velocity: Desired signed velocity (can be positive, negative, or zero)
            dt: Time step in seconds
            max_accel: optional live override of the acceleration limit (config hot-update)

        Returns:
            Smoothed velocity limited by slew rate
        """
        if max_accel is not None and max_accel > 0.0:
            self._max_accel = float(max_accel)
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


class FramingAnchor:
    """Edge-aware horizontal framing anchor for variable-sized boxes (court-zone director).

    Hold zone: box fully inside [margin_left, margin_right] -> zero error; the camera holds
    still even as players enter/exit the box and its center shifts. Push zone: a margin
    breach pushes proportionally to the breach depth (x1 - margin_left / x2 - margin_right),
    keeping the whole box on-screen instead of chasing its center. Oversized box (wider than
    the safe zone): falls back to the raw center offset cx - width/2.

    The computed error is exponentially low-pass filtered (`smoothing_alpha`) before it feeds
    compute_axis_speed() / SlewRateLimiter, decoupling PTZ motion from raw box-center jitter.
    """

    def __init__(self, smoothing_alpha: float = 0.25):
        self._alpha = max(0.01, min(1.0, float(smoothing_alpha)))
        self._smoothed_error: Optional[float] = None

    @property
    def smoothing_alpha(self) -> float:
        return self._alpha

    @smoothing_alpha.setter
    def smoothing_alpha(self, value: float) -> None:
        self._alpha = max(0.01, min(1.0, float(value)))

    @property
    def smoothed_error(self) -> Optional[float]:
        """Most recent filtered error (overlay marker / debugging)."""
        return self._smoothed_error

    def reset(self) -> None:
        """Clears the low-pass state so a re-lock never inherits stale smoothing."""
        self._smoothed_error = None

    def compute(
        self, box: tuple[int, int, int, int, int, int], width: int, cfg: dict[str, Any]
    ) -> float:
        """Smoothed horizontal framing error in px (positive = target right of center)."""
        cx, _cy, x1, _y1, x2, _y2 = box
        margin_pct = max(0.0, min(0.49, float(cfg.get("safe_margin_x_pct", 0.15))))
        margin_left = margin_pct * width
        margin_right = width - margin_left

        if (x2 - x1) >= (margin_right - margin_left):
            raw_error = float(cx - width // 2)      # oversized box: track its center
        elif x1 < margin_left and x2 <= margin_right:
            raw_error = float(x1 - margin_left)     # left breach -> push left (negative)
        elif x2 > margin_right and x1 >= margin_left:
            raw_error = float(x2 - margin_right)    # right breach -> push right (positive)
        else:
            raw_error = 0.0                         # hold zone: box fully inside margins

        if self._smoothed_error is None:
            self._smoothed_error = raw_error
        else:
            a = self._alpha
            self._smoothed_error = a * raw_error + (1.0 - a) * self._smoothed_error
        return float(self._smoothed_error)


# ---- Approach 3: Court-Zone "Virtual Director" vocabulary -------------------------
DIR_DIRECTING = "DIRECTING"                # normal operation: driving on a live cue
DIR_FAST_BREAK = "FAST_BREAK_ANTICIPATE"   # lost at speed -> anticipate the hoop in motion direction
DIR_HOOP_HOLD = "HOOP_HOLD"                # lost near a hoop (scrum) -> hold position briefly
DIR_MIDCOURT_RESET = "MIDCOURT_RESET"      # center on center_encoder / midcourt_tilt and wait

# |current_pan - hoop preset| within this band counts as "near the hoop" for scrum handling.
HOOP_PROXIMITY_STEPS = 600


def target_tilt_for_pan(current_pan: float, cfg: dict[str, Any]) -> int:
    """Piecewise-linear pan->tilt court elevation curve (Approach 3 CP2).

    Knots: (left_hoop_pan, left_hoop_tilt), (center_encoder, midcourt_tilt),
    (right_hoop_pan, right_hoop_tilt) — sorted by pan so odd config orderings still work;
    coincident knots are merged and out-of-range pans clamp to the endpoint tilts. Gives a
    smooth court-elevation profile keyed purely on pan position, replacing reactive vertical
    action-box chasing while the camera stays optically zoomed out.
    """
    left_pan = float(cfg.get("left_hoop_pan", -2800))
    right_pan = float(cfg.get("right_hoop_pan", 2800))
    center_pan = float(cfg.get("center_encoder", (left_pan + right_pan) / 2.0))
    raw_pts = [
        (left_pan, float(cfg.get("left_hoop_tilt", 0))),
        (center_pan, float(cfg.get("midcourt_tilt", 0))),
        (right_pan, float(cfg.get("right_hoop_tilt", 0))),
    ]
    raw_pts.sort(key=lambda p: p[0])
    pts: list[tuple[float, float]] = []
    for px, tx in raw_pts:
        if pts and abs(px - pts[-1][0]) < 1e-6:
            pts[-1] = (px, tx)  # merge coincident x knots (keep the later tilt)
        else:
            pts.append((px, tx))

    x = float(current_pan)
    if x <= pts[0][0]:
        return int(round(pts[0][1]))
    if x >= pts[-1][0]:
        return int(round(pts[-1][1]))
    for (x0, t0), (x1, t1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            span = x1 - x0
            frac = 0.0 if span <= 1e-9 else (x - x0) / span
            return int(round(t0 + frac * (t1 - t0)))
    return int(round(pts[-1][1]))


class KalmanTracker2D:
    """
    World-space 2D Kalman filter with constant-velocity model for smooth target tracking.

    State vector: [world_pan_deg, norm_y, v_pan_deg_s, v_norm_y_s]
      - world_pan_deg: absolute pan angle (degrees) = encoder_steps / steps_per_degree
        plus the target's HFOV-mapped offset from screen center at capture time.
      - norm_y: vertical position normalized to 0.0..1.0 of frame height.

    Tracking in world-space pan means camera rotation no longer corrupts the velocity
    estimate: a stationary subject observed while the camera pans yields v_pan_deg_s ~ 0.
    """

    def __init__(self, lead_sec: float = 0.10, coast_sec: float = 0.25):
        self._lead_sec = lead_sec
        self._coast_sec = coast_sec
        self._initialized = False

        # Initial state estimate [world_pan_deg, norm_y, v_pan_deg_s, v_norm_y_s]
        self._state = np.zeros((4, 1), dtype=np.float64)
        # State covariance matrix P (4x4 for [pan_deg, norm_y, v_pan, v_norm_y])
        self._P = np.eye(4) * 1.0

    def reset(self) -> None:
        """Resets the Kalman filter to an uninitialized zero-velocity state."""
        self._state = np.zeros((4, 1), dtype=np.float64)
        self._P = np.eye(4) * 1.0
        self._initialized = False

    def reinit(self, world_pan_deg: float, norm_y: float) -> None:
        """Reseeds state at a measurement with fresh anisotropic covariance (no stale-velocity snap)."""
        self._state = np.array([[world_pan_deg], [norm_y], [0.0], [0.0]], dtype=np.float64)
        self._P = np.diag([100.0, 1.0, 100.0, 1.0])
        self._initialized = True

    def is_initialized(self) -> bool:
        return self._initialized

    def _transition_matrix(self, dt: float) -> np.ndarray:
        """Builds the state transition matrix F for constant-velocity model."""
        # State vector order: [pan_deg, norm_y, v_pan, v_norm_y]
        return np.array([
            [1.0, 0.0,  dt, 0.0],
            [0.0, 1.0,  0.0, dt],
            [0.0, 0.0,  1.0, 0.0],
            [0.0, 0.0,  0.0, 1.0],
        ], dtype=np.float64)

    def _measurement_matrix(self) -> np.ndarray:
        """Builds the measurement matrix H (only pan_deg and norm_y are measured)."""
        return np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ], dtype=np.float64)

    @staticmethod
    def _process_noise_matrix(dt: float) -> np.ndarray:
        """Discrete constant-velocity process noise Q for state [pan_deg, norm_y, v_pan, v_norm_y].

        Per-axis CV blocks place q_pos/q_cross/q_vel at (pos,pos), (pos,vel), (vel,vel); the
        two axes share no indices, so cross-axis entries stay exactly zero.
        """
        q_pos = dt ** 3 / 3.0
        q_cross = dt ** 2 / 2.0
        q_vel = dt
        return np.array([
            [q_pos,   0.0,     q_cross, 0.0],
            [0.0,     q_pos,   0.0,     q_cross],
            [q_cross, 0.0,     q_vel,   0.0],
            [0.0,     q_cross, 0.0,     q_vel],
        ], dtype=np.float64)

    def update(
        self,
        world_pan_deg: float,
        norm_y: float,
        dt: float,
        process_noise: float = 1.0,
        measurement_noise: float = 0.02,
        measurement_noise_y: Optional[float] = None,
    ) -> tuple[float, float, float]:
        """
        Updates Kalman filter state with a new world-space measurement.

        Args:
            world_pan_deg: absolute target pan angle in degrees (capture-time encoder + HFOV offset)
            norm_y: normalized vertical position (0.0 to 1.0)
            dt: time delta since last update, seconds
            process_noise: scales the dt-scaled discrete process noise Q
            measurement_noise: pan-axis measurement noise covariance (deg^2)
            measurement_noise_y: optional separate norm_y-axis measurement noise; defaults to
                `measurement_noise` for backward compatibility

        Returns:
            Tuple of (world_pan_deg_state, norm_y_state, v_pan_deg_s)
        """
        # Clamp dt to prevent numerical instability
        dt = max(0.005, min(0.25, dt))

        # Predict step with proper covariance propagation and dt-scaled Q
        F = self._transition_matrix(dt)
        self._state = F @ self._state
        Q = self._process_noise_matrix(dt) * max(0.0, float(process_noise))
        self._P = F @ self._P @ F.T + Q

        # Measurement update (pan and norm_y may carry separate noise scales)
        H = self._measurement_matrix()
        z = np.array([[world_pan_deg], [norm_y]], dtype=np.float64)
        r_y = measurement_noise if measurement_noise_y is None else measurement_noise_y
        R = np.diag([max(float(measurement_noise), 1e-9), max(float(r_y), 1e-9)])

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

        return float(self._state[0, 0]), float(self._state[1, 0]), float(self._state[2, 0])

    def predict(self, dt: float, process_noise: float = 1.0) -> tuple[float, float, float]:
        """
        Propagates the filter state forward by dt (coasting between fresh detections).
        Mutates state and covariance.

        Args:
            dt: time step in seconds
            process_noise: scales the dt-scaled discrete process noise Q

        Returns:
            Tuple of (world_pan_deg, norm_y, v_pan_deg_s) after propagation
        """
        if not self._initialized:
            return float(self._state[0, 0]), float(self._state[1, 0]), 0.0

        dt = max(0.005, min(0.25, dt))
        F = self._transition_matrix(dt)
        self._state = F @ self._state
        self._P = F @ self._P @ F.T + self._process_noise_matrix(dt) * max(0.0, float(process_noise))
        return float(self._state[0, 0]), float(self._state[1, 0]), float(self._state[2, 0])

    def peek(self, lead_sec: float = 0.0) -> tuple[float, float, float]:
        """Non-mutating look-ahead prediction of the current state."""
        lead = max(0.0, float(lead_sec))
        pan = float(self._state[0, 0] + self._state[2, 0] * lead)
        norm_y = float(self._state[1, 0] + self._state[3, 0] * lead)
        return pan, norm_y, float(self._state[2, 0])

    def decay_velocity(self, factor: float) -> None:
        """Scales both velocity components by `factor` (momentum coasting decay)."""
        f = max(0.0, min(1.0, float(factor)))
        self._state[2, 0] *= f
        self._state[3, 0] *= f


def kalman_update_dt(last_advance_mono: Optional[float], now_mono: float, det_dt: float, loop_dt: float) -> float:
    """Propagation dt for a fresh-detection Kalman update.

    Returns the wall time elapsed since the filter state was last advanced
    (stale frames already propagate it via predict()). Falls back to the raw
    detection gap only while no advance timestamp is known yet. Passing det_dt
    on top of per-frame stale predicts would double-count the inter-detection
    gap, inflating the velocity estimate and overshoot after fast pans.
    """
    if last_advance_mono is not None:
        dt = now_mono - last_advance_mono
        return dt if dt > 0.0 else loop_dt
    return det_dt if det_dt > 0.0 else loop_dt


class InferenceWorker:
    """Runs exported ONNX/OpenVINO YOLO inference on CPU using only the freshest frame."""

    def __init__(self, model: Optional[YOLO], imgsz: int = 640, conf: float = 0.5, use_bytetrack: bool = True):
        self.device = select_compute_device()
        self._model = model
        self._imgsz = imgsz
        self._conf = conf
        self._use_bytetrack = bool(use_bytetrack)
        self._track_fallback_warned = False
        self._model_lock = threading.Lock()
        self._last_frame_ts = 0.0
        self._queue: collections.deque[tuple[np.ndarray, float]] = collections.deque(maxlen=1)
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
            self._last_frame_ts = 0.0
            self._last_inference_ms = 0.0
            self._track_fallback_warned = False

    def reset_tracker(self) -> None:
        """Best-effort clear of persistent ByteTrack state so stale track IDs do not
        survive a pause/re-enable or model swap (persist=True keeps them otherwise)."""
        with self._model_lock:
            model = self._model
        if model is None:
            return
        predictor = getattr(model, "predictor", None)
        trackers = list(getattr(predictor, "trackers", None) or [])
        if not trackers:
            trackers = list(getattr(model, "trackers", None) or [])
        for trk in trackers:
            reset_fn = getattr(trk, "reset", None)
            if callable(reset_fn):
                try:
                    reset_fn()
                except Exception:
                    pass

    def update_settings(self, imgsz: int, conf: float, use_bytetrack: Optional[bool] = None) -> None:
        with self._lock:
            self._imgsz = imgsz
            self._conf = conf
            if use_bytetrack is not None:
                self._use_bytetrack = bool(use_bytetrack)

    def submit(self, frame: np.ndarray, frame_ts: float = 0.0) -> None:
        self._queue.append((frame, frame_ts))
        self._event.set()

    def get_latest(self) -> tuple[Any, float, float, float]:
        """Returns (result, completion_wallclock_ts, frame_capture_monotonic_ts, inference_ms)."""
        with self._lock:
            return self._latest_result, self._latest_timestamp, self._last_frame_ts, self._last_inference_ms

    def _run(self) -> None:
        while not self._stopped:
            self._event.wait(timeout=0.05)
            self._event.clear()

            if not self._queue:
                continue

            item = self._queue.popleft()
            frame, frame_ts = item
            with self._model_lock:
                model = self._model
            if model is None:
                continue

            with self._lock:
                imgsz = self._imgsz
                conf = self._conf
                use_bt = self._use_bytetrack

            try:
                t0 = time.perf_counter()
                results = None
                if use_bt:
                    # ByteTrack keeps persistent track IDs across frames (sticky target selection);
                    # any failure falls back cleanly to plain detect-only inference.
                    try:
                        results = model.track(
                            frame,
                            persist=True,
                            tracker="bytetrack.yaml",
                            device=self.device,
                            imgsz=imgsz,
                            conf=conf,
                            verbose=False,
                        )
                    except Exception as track_exc:
                        if not self._track_fallback_warned:
                            print(f"[INFERENCE WARNING] model.track() failed; using detect-only fallback: {track_exc}")
                            self._track_fallback_warned = True
                if results is None:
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
                    self._last_frame_ts = frame_ts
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
    curve_exponent: float = 1.0,
) -> tuple[int, float]:
    """Computes PD speed scaled from min_speed outside deadband to max_speed at edge.

    The excess-error ramp is shaped by curve_exponent (>=1.0): values above 1 make the
    speed rise gently just past the deadband and approach max_speed only near frame edges,
    which suppresses jitter on small errors while preserving full authority at large ones.
    """
    half_span = max(1.0, float(half_span_px))
    norm_error = error_px / half_span
    deadband_norm = deadband_px / half_span

    excess_ratio = min(1.0, max(0.0, (abs(norm_error) - deadband_norm) / max(1e-6, 1.0 - deadband_norm)))
    shaped_ratio = excess_ratio ** max(1.0, float(curve_exponent))
    base_speed = min_speed + shaped_ratio * (max_speed - min_speed)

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
        # Monotonic timestamp of the last moment the Kalman state was propagated forward
        # (via predict() or update()); used so detections never double-count time already
        # advanced by per-frame coasting predicts on stale frames.
        self._last_kalman_advance_mono: Optional[float] = None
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
            use_bytetrack=bool(cfg.get("use_bytetrack", True)),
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
            # Clear persistent ByteTrack IDs so a re-enable starts from a clean track state
            if self._inference_worker is not None:
                self._inference_worker.reset_tracker()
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
            # Clear persistent ByteTrack IDs so a re-enable starts from a clean track state
            if self._inference_worker is not None:
                self._inference_worker.reset_tracker()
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
            self._inference_worker.reset_tracker()

        if self._inference_worker is not None:
            self._inference_worker.update_settings(
                imgsz=new_cfg["inference_imgsz"],
                conf=new_cfg["confidence_threshold"],
                use_bytetrack=bool(new_cfg.get("use_bytetrack", True)),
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
        _, _, _, inf_ms = worker.get_latest() if worker is not None else (None, 0.0, 0.0, 0.0)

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
        h, w = frame.shape[:2]
        if w > 960:
            scale = 960.0 / w
            frame = cv2.resize(frame, (960, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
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
        last_track_id: Optional[int] = None,
    ) -> tuple[Optional[tuple[int, int, int, int, int, int]], Optional[str], Optional[int]]:
        """Selects the best target from the latest result.

        Sticky track-ID policy: when ByteTrack IDs are available and the previously locked
        `last_track_id` is still present among the highest-priority class candidates, it wins
        over nearest-neighbor so the lock never jumps to a false positive. Returns
        (best_box, class_name, track_id|None) where best_box = (cx, cy, x1, y1, x2, y2):
        the full bounding box feeds the edge-aware FramingAnchor downstream.
        """
        if latest_result is None or model is None or latest_result.boxes is None:
            return None, None, None

        candidates_by_class: dict[str, list[tuple[tuple[int, int, int, int, int, int], Optional[int]]]] = collections.defaultdict(list)
        names = getattr(latest_result, "names", None) or getattr(model, "names", {})

        for box in latest_result.boxes:
            class_id = int(box.cls[0])
            class_name = str(names.get(class_id, class_id)).lower()
            if class_name not in priority_classes:
                continue
            coords = box.xyxy[0]
            x1, y1 = int(coords[0]), int(coords[1])
            x2, y2 = int(coords[2]), int(coords[3])
            cx = int((x1 + x2) * 0.5)
            cy = int((y1 + y2) * 0.5)
            candidates_by_class[class_name].append(((cx, cy, x1, y1, x2, y2), self._box_track_id(box)))

        for target_cls in priority_classes:
            cands = candidates_by_class.get(target_cls)
            if not cands:
                continue
            # Sticky: keep the previously locked track ID while it is still visible.
            if last_track_id is not None:
                sticky = next(((pt, tid) for pt, tid in cands if tid == last_track_id), None)
                if sticky is not None:
                    return sticky[0], target_cls, sticky[1]
            best_pt, best_tid = min(
                cands, key=lambda item: (item[0][0] - last_x) ** 2 + (item[0][1] - last_y) ** 2
            )
            return best_pt, target_cls, best_tid

        return None, None, None

    @staticmethod
    def _box_track_id(box: Any) -> Optional[int]:
        """Duck-typed ByteTrack ID extraction (tensor/list/scalar); negative/absent => None."""
        try:
            raw = getattr(box, "id", None)
            if raw is None:
                return None
            val = float(raw[0] if hasattr(raw, "__getitem__") else raw)
            tid = int(val)
            return tid if tid >= 0 else None
        except Exception:
            return None

    @staticmethod
    def _cluster_centroid(
        points: list[tuple[int, int]], last_x: int, width: int
    ) -> Optional[tuple[int, int]]:
        """Median centroid of the largest spatial cluster of player points.

        Single-linkage clustering on x (players share court height; x separates them).
        When no dominant cluster exists, falls back to the median of the top-3 boxes
        closest to the last lock position ("play gravity": follow the group, not noise).
        """
        if not points:
            return None
        if len(points) == 1:
            return points[0]

        gap = max(24.0, width * 0.18)
        order = sorted(range(len(points)), key=lambda i: points[i][0])
        clusters: list[list[int]] = [[order[0]]]
        for idx in order[1:]:
            if points[idx][0] - points[clusters[-1][-1]][0] <= gap:
                clusters[-1].append(idx)
            else:
                clusters.append([idx])

        # Largest cluster wins; ties broken toward the side of the previous lock.
        best = max(
            clusters,
            key=lambda c: (len(c), -abs(sum(points[i][0] for i in c) / len(c) - last_x)),
        )
        members = [points[i] for i in best]
        if len(members) < 2 or len(best) * 3 < len(points):
            near = sorted(points, key=lambda p: (p[0] - last_x) ** 2)[:3]
            members = near

        xs = sorted(p[0] for p in members)
        ys = sorted(p[1] for p in members)
        n = len(members)
        mid = n // 2
        # True median: average the two middle values for even-sized groups.
        mx = (xs[mid - 1] + xs[mid]) / 2 if n % 2 == 0 else xs[mid]
        my = (ys[mid - 1] + ys[mid]) / 2 if n % 2 == 0 else ys[mid]
        return (int(mx), int(my))

    @staticmethod
    def _secondary_classes_available(label_names: Any, secondary_classes: list[str]) -> bool:
        """True when at least one configured secondary class exists in the model's label map.

        Duck-typed for ultralytics `model.names` / `result.names` (dict id->name or sequence).
        When labels cannot be inspected we assume availability so Tier 2 is never bypassed on a guess.
        """
        if not secondary_classes:
            return False
        try:
            if hasattr(label_names, "values"):
                available = {str(v).strip().lower() for v in label_names.values()}
            elif label_names is None:
                return True
            else:
                available = {str(v).strip().lower() for v in label_names}
        except Exception:
            return True
        return any(cls in available for cls in secondary_classes)

    def _select_secondary_target(
        self,
        latest_result: Any,
        model: Optional[YOLO],
        secondary_classes: list[str],
        last_x: int,
        width: int,
    ) -> Optional[tuple[int, int]]:
        """Tier-2 cue: player-cluster centroid from `secondary_classes` boxes."""
        if latest_result is None or model is None or latest_result.boxes is None:
            return None
        names = getattr(latest_result, "names", None) or getattr(model, "names", {})
        # Approach 2 add-on: an `action`-only detector has no person/player labels at all;
        # skip Tier 2 entirely (zero box-scanning overhead) so lock loss falls cleanly through
        # to the stationary MOTION cue / director recovery instead of probing every frame.
        if not self._secondary_classes_available(names, secondary_classes):
            return None
        points: list[tuple[int, int]] = []
        for box in latest_result.boxes:
            class_id = int(box.cls[0])
            class_name = str(names.get(class_id, class_id)).lower()
            if class_name not in secondary_classes:
                continue
            coords = box.xyxy[0]
            points.append(
                (int((coords[0] + coords[2]) * 0.5), int((coords[1] + coords[3]) * 0.5))
            )
        return self._cluster_centroid(points, last_x, width)

    @staticmethod
    def _motion_centroid(
        gray_curr: Any, gray_prev: Any, cfg: dict[str, Any]
    ) -> Optional[tuple[int, int]]:
        """Tier-3 cue: centroid of the grayscale frame-difference motion blob.

        Returns None when either baseline is missing or the changed-pixel area does
        not exceed `motion_min_area_ratio` of the frame (noise floor).
        """
        try:
            diff = np.abs(gray_curr.astype(np.int16) - gray_prev.astype(np.int16))
            mask = diff > int(cfg.get("motion_diff_threshold", 24))
            total = int(np.asarray(gray_curr).size) if hasattr(gray_curr, "size") else None
            count = int(mask.sum())
            min_area = float(cfg.get("motion_min_area_ratio", 0.02))
            if total is not None and (total <= 0 or count < min_area * total):
                return None
            ys, xs = np.nonzero(mask)
            if len(xs) == 0:
                return None
            return (int(xs.mean()), int(ys.mean()))
        except Exception:
            return None

    @staticmethod
    def _gate_target_outlier(
        best_target: tuple[int, ...],
        pending_outlier_target: Optional[tuple[int, ...]],
        kalman_tracker: "KalmanTracker2D",
        width: int,
        height: int,
        current_encoder: float,
        cfg: dict[str, Any],
    ) -> tuple[Optional[tuple[int, ...]], Optional[tuple[int, ...]]]:
        """Outlier gating (2-frame confirmation): a fresh candidate farther than outlier_gate_norm
        from the Kalman-predicted screen position is stashed and only accepted if the next fresh
        detection corroborates it. Rejects one-frame false positives / teleporting detections
        without dropping real fast motion (which stays consistent frame-to-frame).

        Returns:
            Tuple of (accepted best_target or None, new pending_outlier_target or None).
        """
        if best_target is None or width <= 0 or height <= 0 or not kalman_tracker.is_initialized():
            return best_target, pending_outlier_target

        gate_norm = cfg["outlier_gate_norm"]
        peek_pan_deg, peek_norm_y, _peek_v = kalman_tracker.peek(0.0)
        anchor_x = width // 2 + world_pan_deg_to_error_px(
            peek_pan_deg, width, current_encoder, cfg["steps_per_degree"], cfg["camera_hfov_deg"]
        )
        anchor_y = clamp(peek_norm_y, 0.01, 0.99) * height

        if pending_outlier_target is not None:
            px0, py0 = pending_outlier_target[0], pending_outlier_target[1]
            confirm_dist = math.hypot((best_target[0] - px0) / width, (best_target[1] - py0) / height)
            if confirm_dist > gate_norm:
                # Teleport not corroborated by a second fresh detection: discard both.
                return None, None
            return best_target, None

        dist_norm = math.hypot(
            (best_target[0] - anchor_x) / width, (best_target[1] - anchor_y) / height
        )
        if dist_norm > gate_norm:
            # Stash candidate; wait for one consistent fresh detection to accept.
            return None, best_target
        return best_target, pending_outlier_target

    # ---- Approach 3: Court-Zone "Virtual Director" recovery helpers ----------------

    def _director_entry_state(
        self, current_pan: float, smoothed_vel_steps_s: Optional[float], cfg: dict[str, Any]
    ) -> str:
        """Decides the director recovery phase when a primary lock is lost (once per episode).

        Fast break: |smoothed play velocity| above fast_break_vel_threshold -> anticipate the
        hoop in the direction of motion. Near-hoop scrum: low speed within HOOP_PROXIMITY_STEPS
        of either hoop preset -> hold position briefly. Otherwise MIDCOURT_RESET (the caller
        gates its centering slew behind extended_loss_reset_sec when entered from a plain loss).
        """
        vel_threshold = float(cfg.get("fast_break_vel_threshold", 500.0))
        if smoothed_vel_steps_s is not None and abs(smoothed_vel_steps_s) > vel_threshold:
            return DIR_FAST_BREAK
        left_hoop = float(cfg.get("left_hoop_pan", -2800))
        right_hoop = float(cfg.get("right_hoop_pan", 2800))
        if min(abs(current_pan - left_hoop), abs(current_pan - right_hoop)) <= HOOP_PROXIMITY_STEPS:
            return DIR_HOOP_HOLD
        return DIR_MIDCOURT_RESET

    def _director_phase_expired(
        self, state: str, phase_start: float, now: float, cfg: dict[str, Any]
    ) -> bool:
        """True when an anticipation phase's time budget has elapsed (hands off to MIDCOURT_RESET)."""
        if state == DIR_FAST_BREAK:
            return (now - phase_start) >= float(cfg.get("fast_break_slew_sec", 1.2))
        if state == DIR_HOOP_HOLD:
            return (now - phase_start) >= float(cfg.get("hoop_hold_sec", 1.5))
        return False

    def _draw_overlays(
        self,
        frame: np.ndarray,
        cfg: dict[str, Any],
        latest_result: Any,
        best_target: Optional[tuple[int, int]],
        current_encoder: int,
        latched_endstop_dir: int,
        now: float,
        debug_raw_target_x: Optional[int] = None,
        debug_raw_target_y: Optional[int] = None,
        debug_kalman_target_x: Optional[int] = None,
        debug_kalman_target_y: Optional[int] = None,
        track_state: Optional[str] = None,
        v_pan_deg_s: Optional[float] = None,
        cue_source: Optional[str] = None,
        anchor_error: Optional[float] = None,
    ) -> np.ndarray:
        height, width = frame.shape[:2]
        screen_center_x = width // 2
        screen_center_y = height // 2

        if latest_result is not None:
            annotated = latest_result.plot(img=frame.copy())
        else:
            annotated = frame.copy()

        if best_target is not None:
            tx, ty = best_target[0], best_target[1]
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

        # Court-zone safe-margin guides (Approach 3): vertical hold-zone boundaries. The whole
        # action box staying between them means zero pan error (camera holds still).
        _margin_pct = max(0.0, min(0.49, float(cfg.get("safe_margin_x_pct", 0.15))))
        _mx = int(_margin_pct * width)
        cv2.line(annotated, (_mx, 0), (_mx, height - 1), (0, 255, 255), 1)
        cv2.line(annotated, (width - _mx, 0), (width - _mx, height - 1), (0, 255, 255), 1)

        # Filtered framing-anchor marker (magenta tick): the edge-aware anchor's current
        # low-pass-filtered horizontal error relative to screen center.
        if anchor_error is not None:
            _ax = int(screen_center_x + float(anchor_error))
            cv2.line(annotated, (_ax, screen_center_y - 14), (_ax, screen_center_y + 14), (255, 0, 255), 2)

        if not cfg["tracking_enabled"]:
            cv2.putText(annotated, "TRACKING PAUSED", (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

        # Tracking state machine + world-space velocity estimate
        if track_state is not None:
            v_txt = f"{v_pan_deg_s:+.1f} deg/s" if v_pan_deg_s is not None else "n/a"
            cv2.putText(
                annotated,
                f"STATE: {track_state}  CUE: {cue_source or 'NONE'}  v_pan: {v_txt}",
                (10, height - 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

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
        pending_outlier_target: Optional[tuple[int, int]] = None
        # Approach 1 add-on: previous fresh-detection box size (adaptive Kalman noise source)
        prev_box_width_px: Optional[float] = None
        prev_box_area_px: Optional[float] = None
        # Sticky ByteTrack ID of the currently locked target (None when IDs unavailable)
        last_track_id: Optional[int] = None

        # Tiered "play gravity" fallback state (Tier 2 cluster / Tier 3 motion)
        held_secondary_pt: Optional[tuple[int, int]] = None
        secondary_last_seen: float = 0.0
        prev_motion_gray: Any = None

        target_lost_since: Optional[float] = None
        last_detection_time: float = 0.0
        # Consecutive fresh PRIMARY detections seen while a director recovery phase is active
        reacquire_hits = 0
        # Court-zone edge-aware framing anchor (pan error source for PRIMARY boxes)
        framing_anchor = FramingAnchor()
        # Set when a director recovery confirms re-acquisition: forces a clean Kalman re-init +
        # anchor reset on the next PRIMARY frame instead of inferring it from track_state.
        force_reacquire_reinit = False

        # Approach 3 court-zone director: None while DIRECTING; otherwise one of DIR_FAST_BREAK /
        # DIR_HOOP_HOLD / DIR_MIDCOURT_RESET until reacquire_confirm_frames consecutive fresh
        # primary detections return the camera to DIRECTING.
        director_state: Optional[str] = None
        director_phase_start = 0.0   # when the current anticipation phase began (for time budgets)
        director_motion_at = 0.0     # MIDCOURT_RESET centering slew may start at/after this time
        director_hoop_dir = 0        # fast-break direction: +1 right hoop preset, -1 left hoop
        smoothed_target_vel: Optional[float] = None  # EMA of play velocity, encoder steps/sec

        # Tracking state vocabulary: DIRECTING (driving on a live cue), COASTING (lost but
        # momentum-carrying within kalman_coast_sec), LOCKED_FALLBACK (cluster/motion cue),
        # plus the director recovery states FAST_BREAK_ANTICIPATE / HOOP_HOLD / MIDCOURT_RESET.
        track_state = DIR_DIRECTING
        v_pan_display: Optional[float] = None
        last_disconnected_frame_ts = 0.0
        last_frame_seq = 0
        last_preview_ts = 0.0
        last_preview_err_ts = 0.0

        while self._running and not self._stop_event.is_set():
            with self._config_lock:
                cfg = copy.deepcopy(self._config)

            rtsp_reader = self._rtsp_reader
            xc = self._xc_controller
            worker = self._inference_worker
            model = self._model

            if self._reset_tracking_state_flag:
                self._reset_tracking_state_flag = False
                pan_active = False
                tilt_active = False
                prev_norm_error_x = None
                prev_norm_error_y = None
                target_lost_since = None
                last_detection_time = 0.0
                director_state = None
                director_phase_start = 0.0
                director_motion_at = 0.0
                director_hoop_dir = 0
                smoothed_target_vel = None
                track_state = DIR_DIRECTING
                pending_outlier_target = None
                prev_box_width_px = None
                prev_box_area_px = None
                last_track_id = None
                held_secondary_pt = None
                secondary_last_seen = 0.0
                prev_motion_gray = None
                reacquire_hits = 0
                framing_anchor.reset()
                # Recovery/reset must leave a clean filter behind: no stale world velocity,
                # no outlier-gate anchor, no advance timestamp.
                if self._kalman_tracker is not None:
                    self._kalman_tracker.reset()
                self._last_kalman_advance_mono = None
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
                worker.submit(frame, frame_ts)

            if worker is not None and should_infer:
                latest_result, det_ts, det_frame_ts, _ = worker.get_latest()
            else:
                latest_result, det_ts, det_frame_ts = None, 0.0, 0.0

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

            # Coast the world-space Kalman state on frames without a fresh detection
            # (stale pixels must never feed measurements; they only propagate state).
            kalman_advanced_this_tick = False
            if cfg.get("kalman_enabled", True) and self._kalman_tracker is not None and not is_new_detection:
                self._kalman_tracker.predict(loop_dt, process_noise=cfg["kalman_process_noise"])
                self._last_kalman_advance_mono = now_mono
                kalman_advanced_this_tick = True

            best_target, best_class, selected_track_id = self._select_target(
                latest_result,
                model,
                cfg["target_class_priority"],
                target_last_x,
                target_last_y,
                last_track_id,
            )

            # Approach 2 add-on: while a director recovery phase ("scan") is active, tiny
            # motion-blur false positives must not count as re-acquisition hits or drive the
            # camera — ignore candidates whose normalized box area falls below the sanity
            # floor (formalized in config/UI in CP3).
            if best_target is not None and director_state is not None and width > 0 and height > 0:
                _bw = float(best_target[4] - best_target[2])
                _bh = float(best_target[5] - best_target[3])
                if (_bw * _bh) / (width * height) < cfg["min_reacquire_area_ratio"]:
                    best_target = None

            # Outlier gating (2-frame confirmation) — see _gate_target_outlier(). Skipped while a
            # director recovery phase is active: the filter may be reset/uninitialized, and gating
            # against a stale anchor could deadlock re-acquisition of the true target.
            if (
                is_new_detection
                and best_target is not None
                and director_state is None
                and cfg.get("kalman_enabled", True)
                and self._kalman_tracker is not None
            ):
                best_target, pending_outlier_target = self._gate_target_outlier(
                    best_target,
                    pending_outlier_target,
                    self._kalman_tracker,
                    width,
                    height,
                    current_encoder,
                    cfg,
                )

            # Track last detection time for Kalman coasting when target is lost
            if best_target is not None:
                last_detection_time = now
                # Lock onto the surviving selection's track ID (None clears stickiness, e.g.
                # detect-only fallback); gated-out frames keep the previous lock.
                last_track_id = selected_track_id

            # ---- Tiered "play gravity" fallback cues --------------------------------
            # Tier 1 = primary-class lock; momentum COASTING bridges short gaps first;
            # Tier 2 = held player-cluster centroid (secondary_hold_seconds window);
            # Tier 3 = motion-blob centroid when the camera is not actively moving.
            cue_source = "PRIMARY" if best_target is not None else "NONE"
            fallback_target: Optional[tuple[int, int]] = None

            gray_now: Any = None
            try:
                _arr = np.asarray(frame)
                if getattr(_arr, "ndim", 0) == 3 and _arr.shape[2] >= 3:
                    gray_now = _arr[:, :, :3].mean(axis=2).astype(np.uint8)
            except Exception:
                gray_now = None

            if best_target is not None:
                held_secondary_pt = None
                secondary_last_seen = 0.0
            elif cfg["tracking_enabled"]:
                secondary_classes = [
                    str(c).lower() for c in cfg.get("secondary_cluster_classes", ["person", "player"])
                ]
                cluster_pt = (
                    self._select_secondary_target(
                        latest_result, model, secondary_classes, target_last_x, width
                    )
                    if is_new_detection and latest_result is not None
                    else None
                )
                hold_sec = float(cfg.get("secondary_hold_seconds", 2.0))
                if cluster_pt is not None:
                    held_secondary_pt = cluster_pt
                    secondary_last_seen = now
                elif held_secondary_pt is not None and (now - secondary_last_seen) > hold_sec:
                    held_secondary_pt = None  # Tier-2 hold window expired

            if best_target is None and cfg["tracking_enabled"]:
                since_probe = now - last_detection_time if last_detection_time > 0.0 else math.inf
                kalman_coast_ok = (
                    cfg.get("kalman_enabled", True)
                    and self._kalman_tracker is not None
                    and self._kalman_tracker.is_initialized()
                    and since_probe <= cfg.get("kalman_coast_sec", 0.60)
                )
                if not kalman_coast_ok:  # momentum coasting outranks fallback cues
                    if held_secondary_pt is not None:
                        fallback_target = held_secondary_pt
                        cue_source = "CLUSTER"
                    elif (
                        gray_now is not None
                        and prev_motion_gray is not None
                        and not (pan_active or tilt_active)
                    ):
                        motion_pt = self._motion_centroid(gray_now, prev_motion_gray, cfg)
                        if motion_pt is not None:
                            fallback_target = motion_pt
                            cue_source = "MOTION"

            # Keep the grayscale baseline current for the next frame's Tier-3 diff
            if gray_now is not None:
                prev_motion_gray = gray_now

            # Smoothed horizontal play velocity (encoder steps/sec) while DIRECTING — the
            # fast-break anticipation source when the lock is lost. Kalman world velocity
            # converted through steps_per_degree; None (no fast-break info) when the filter is
            # off/uninitialized. Updated only on fresh primary-locked frames, so the value at
            # loss time reflects the play's motion, not stale history.
            if director_state is None and best_target is not None:
                if cfg.get("kalman_enabled", True) and self._kalman_tracker is not None and self._kalman_tracker.is_initialized():
                    v_deg_s = self._kalman_tracker.peek(0.0)[2]
                    v_steps_s = float(v_deg_s) * float(cfg["steps_per_degree"])
                    a_vel = min(1.0, loop_dt / 0.25)
                    smoothed_target_vel = (
                        v_steps_s
                        if smoothed_target_vel is None
                        else smoothed_target_vel + a_vel * (v_steps_s - smoothed_target_vel)
                    )

            # Re-acquisition confirmation: while a director recovery phase is active, a primary
            # lock must be seen on `reacquire_confirm_frames` consecutive fresh detections before
            # the camera returns to DIRECTING. Fallback cues neither count nor drive mid-recovery.
            confirm_needed = max(1, int(cfg.get("reacquire_confirm_frames", 2)))
            if director_state is not None and is_new_detection:
                reacquire_hits = reacquire_hits + 1 if best_target is not None else 0
            if director_state is not None and reacquire_hits >= confirm_needed:
                # Confirmed lock again -> back to DIRECTING (stale velocity must not seed the
                # next fast-break anticipation). The filter was reset on recovery entry, so the
                # confirming PRIMARY frame must re-seed cleanly instead of inheriting track_state.
                director_state = None
                director_hoop_dir = 0
                smoothed_target_vel = None
                target_lost_since = None
                track_state = DIR_DIRECTING
                reacquire_hits = 0
                force_reacquire_reinit = True
            director_pending = director_state is not None and reacquire_hits < confirm_needed

            if cfg["tracking_enabled"] and xc is not None:
                try:
                    # Per-iteration pan force-stop latch: once a hard endstop fires this frame no
                    # further motion command may be queued — a later xc.move() would evict the
                    # dedicated stop from the maxlen=1 queue. Next iteration re-evaluates fresh.
                    pan_force_stopped = False
                    if not director_pending and (best_target is not None or fallback_target is not None):
                        # PRIMARY carries the full box (cx, cy, x1, y1, x2, y2); fallback cues
                        # are plain centroids. Normalize to center + optional box for framing.
                        target_box: Optional[tuple[int, int, int, int, int, int]] = None
                        if best_target is not None:
                            target_box = best_target
                            target_x, target_y = target_box[0], target_box[1]
                        else:
                            target_x, target_y = fallback_target
                            # No primary box on fallback cues: stale dims must not seed the
                            # next primary re-lock's size-jump comparison.
                            prev_box_width_px = None
                            prev_box_area_px = None
                        target_last_x, target_last_y = target_x, target_y
                        target_lost_since = None
                        if cue_source == "PRIMARY":
                            # Clean reseed when returning from COASTING / LOCKED_FALLBACK / any
                            # director recovery phase *or* whenever the filter is uninitialized.
                            # force_reacquire_reinit (set when recovery confirms) wins over the
                            # track_state inference and is consumed by this PRIMARY frame only.
                            reacquire_pending = track_state != DIR_DIRECTING or force_reacquire_reinit
                            force_reacquire_reinit = False
                            track_state = DIR_DIRECTING
                        else:
                            # CLUSTER/MOTION cues steer the camera but never feed or reseed
                            # the Kalman filter; primary re-acquisition still gets a clean reinit.
                            reacquire_pending = False
                            track_state = "LOCKED_FALLBACK"
                            v_pan_display = None  # no trustworthy velocity while on fallback cue

                        # Fallback cues are less trustworthy than a locked detection: cap
                        # drive authority at ~70% so noisy centroids can't slam the pan axis.
                        cue_speed_scale = 1.0 if cue_source == "PRIMARY" else 0.7
                        max_pan_speed_eff = int(cfg["max_pan_speed"] * cue_speed_scale)
                        max_tilt_speed_eff = int(cfg["max_tilt_speed"] * cue_speed_scale)

                        # Initialize Kalman tracker on first valid detection or config change
                        kalman_enabled = cfg.get("kalman_enabled", True)
                        if kalman_enabled and self._kalman_tracker is None:
                            lead_sec = cfg.get("kalman_lead_sec", 0.10)
                            coast_sec = cfg.get("kalman_coast_sec", 0.60)
                            self._kalman_tracker = KalmanTracker2D(lead_sec=lead_sec, coast_sec=coast_sec)

                        steps_per_deg = cfg["steps_per_degree"]
                        hfov_deg = cfg["camera_hfov_deg"]

                        # Framing offset is applied once at the setpoint stage (below), not on the measurement
                        framing_offset_y = cfg.get("framing_offset_y", 0.0)

                        kalman_state: Optional[tuple[float, float, float]] = None
                        if (
                            kalman_enabled
                            and self._kalman_tracker is not None
                            and cue_source == "PRIMARY"
                        ):
                            if is_new_detection:
                                # World-space measurement: encoder pan interpolated at the frame's
                                # capture time + HFOV-mapped screen offset. Only fresh detections
                                # feed measurements; stale frames only coast via predict().
                                det_enc_pan = (
                                    xc.get_position_at(det_frame_ts)["pan"]
                                    if (xc is not None and det_frame_ts > 0.0)
                                    else float(current_encoder)
                                )
                                world_pan_deg = pixel_x_to_world_pan_deg(
                                    target_x, width, det_enc_pan, steps_per_deg, hfov_deg
                                )
                                # Approach 1 add-on: adaptive measurement noise (R inflation). The
                                # `action` class is a variable-sized player cluster; sudden box
                                # width/area jumps create phantom center-point velocity spikes. On
                                # a large size jump the filter trusts its prediction more (larger R)
                                # until the box stabilizes (thresholds formalized in CP3).
                                effective_meas_noise = cfg["kalman_measurement_noise"]
                                if target_box is not None:
                                    bw_px = float(target_box[4] - target_box[2])
                                    bh_px = float(target_box[5] - target_box[3])
                                    area_px = bw_px * bh_px
                                    if prev_box_width_px is not None and prev_box_area_px is not None:
                                        width_delta = abs(bw_px - prev_box_width_px) / max(prev_box_width_px, 1.0)
                                        area_delta = abs(area_px - prev_box_area_px) / max(prev_box_area_px, 1.0)
                                        size_jump = max(width_delta, area_delta * 0.5)
                                        if size_jump > cfg["bbox_jitter_threshold"]:
                                            effective_meas_noise = cfg["kalman_measurement_noise"] * (
                                                1.0 + cfg["bbox_noise_scale"] * size_jump
                                            )
                                    prev_box_width_px = bw_px
                                    prev_box_area_px = area_px
                                # Clean reseed when returning from COASTING/HOLD/SCAN *or* whenever the
                                # filter is uninitialized (fresh start / post-reset): no stale-covariance
                                # snap through update(), which would otherwise kick the velocity estimate.
                                if reacquire_pending or not self._kalman_tracker.is_initialized():
                                    self._kalman_tracker.reinit(
                                        world_pan_deg,
                                        (target_y / height) if height > 0 else 0.5,
                                    )
                                    framing_anchor.reset()  # clean-slate smoothing on re-lock
                                    self._last_kalman_advance_mono = now_mono
                                    kalman_advanced_this_tick = True
                                    kalman_state = self._kalman_tracker.peek(0.0)
                                else:
                                    # Propagate exactly the wall time since the state was last advanced;
                                    # stale frames already did via predict(loop_dt) — never double-count.
                                    dt_adv = kalman_update_dt(
                                        self._last_kalman_advance_mono, now_mono, det_dt, loop_dt
                                    )
                                    kalman_state = self._kalman_tracker.update(
                                        world_pan_deg,
                                        (target_y / height) if height > 0 else 0.5,
                                        dt=dt_adv if dt_adv > 0.0 else loop_dt,
                                        process_noise=cfg["kalman_process_noise"],
                                        measurement_noise=effective_meas_noise,
                                        # norm_y noise matched to pixel variance: the pan noise is in
                                        # deg^2; dividing by (hfov*height/width)^2 puts R on the same
                                        # normalized-vertical scale as the measurement.
                                        measurement_noise_y=max(
                                            1e-6,
                                            effective_meas_noise / max((hfov_deg * height / max(width, 1)) ** 2, 1.0),
                                        ),
                                    )
                                    self._last_kalman_advance_mono = now_mono
                                    kalman_advanced_this_tick = True
                            else:
                                # Intermediate frame: state already coasted via predict(loop_dt) above.
                                # Fall back to raw target until the filter has a first measurement.
                                kalman_state = (
                                    self._kalman_tracker.peek(0.0)
                                    if self._kalman_tracker.is_initialized()
                                    else None
                                )

                        if kalman_state is not None:
                            kalman_pan_deg, kalman_norm_y, v_pan_deg_s = kalman_state
                            v_pan_display = v_pan_deg_s

                            # Look-ahead framing in world space (degrees) based on v_pan_deg_s
                            lookahead_enabled = cfg.get("lookahead_enabled", True)
                            lookahead_x_gain = cfg.get("lookahead_x_gain", 0.15)
                            lookahead_max_offset = cfg.get("lookahead_max_offset", 0.12)

                            kalman_pan_setpoint = kalman_pan_deg
                            if lookahead_enabled:
                                max_look_offset_deg = abs(lookahead_max_offset) * hfov_deg
                                look_offset_deg = v_pan_deg_s * cfg.get("kalman_lead_sec", 0.10) * lookahead_x_gain
                                kalman_pan_setpoint += clamp(look_offset_deg, -max_look_offset_deg, max_look_offset_deg)

                            # Convert world-space setpoint back to screen error via the CURRENT encoder,
                            # so camera rotation cancels out of the horizontal error signal
                            kalman_target_x_px = int(
                                screen_center_x
                                + world_pan_deg_to_error_px(
                                    kalman_pan_setpoint, width, current_encoder, steps_per_deg, hfov_deg
                                )
                            )
                            kalman_target_y_px = int(clamp(kalman_norm_y + framing_offset_y, 0.01, 0.99) * height)

                            debug_raw_target_x = target_x
                            debug_raw_target_y = target_y
                            debug_kalman_target_x = kalman_target_x_px
                            debug_kalman_target_y = kalman_target_y_px
                        else:
                            kalman_target_x_px = target_x
                            kalman_target_y_px = target_y
                            debug_raw_target_x = None
                            debug_kalman_target_x = None
                            debug_kalman_target_y = None

                        error_x_px, error_y_px = (
                            (target_x - screen_center_x, target_y - screen_center_y)
                            if not kalman_enabled or self._kalman_tracker is None
                            else (kalman_target_x_px - screen_center_x, kalman_target_y_px - screen_center_y)
                        )

                        # Court-zone edge-aware anchor: PRIMARY boxes steer on safe-margin breach
                        # (hold zone + proportional push + low-pass), decoupling pan from the raw
                        # box-center jitter of variable-sized detections. Fallback cues keep the
                        # center-offset path above (no full box available). The EMA is recomputed
                        # ONLY on fresh detections — stale frames reuse the last smoothed error so
                        # repeated identical pixels never double-smooth toward zero.
                        use_framing_anchor = (
                            bool(cfg.get("use_framing_anchor", True))
                            and cue_source == "PRIMARY"
                            and target_box is not None
                        )
                        anchor_is_oversized = False
                        if use_framing_anchor:
                            framing_anchor.smoothing_alpha = float(cfg.get("anchor_smoothing_alpha", 0.25))
                            if is_new_detection:
                                error_x_px = framing_anchor.compute(target_box, width, cfg)
                            else:
                                error_x_px = framing_anchor.smoothed_error or 0.0
                            anchor_is_oversized = (target_box[4] - target_box[2]) >= width * (
                                1.0 - 2.0 * float(cfg.get("safe_margin_x_pct", 0.15))
                            )

                        thresh_x = cfg["deadband_exit_x"] if pan_active else cfg["deadband_enter_x"]
                        if use_framing_anchor:
                            # Single small entry/stop threshold replaces deadband_enter_x/exit_x:
                            # the anchor EMA already smooths, and a second pixel deadband would
                            # stall the tail (double deadband) after a breach resolves.
                            thresh_x = 2.0
                        thresh_y = cfg["deadband_exit_y"] if tilt_active else cfg["deadband_enter_y"]

                        slew_enabled = cfg.get("slew_rate_enabled", True)
                        max_pan_accel = cfg.get("max_pan_accel", 3500.0)
                        max_tilt_accel = cfg.get("max_tilt_accel", 1500.0)

                        # When the world-space Kalman setpoint already carries velocity look-ahead,
                        # attenuate the raw-error D term so motion isn't double-counted; keep it clean
                        # (zeroed) on fresh detections and gently scaled otherwise.
                        ff_active = kalman_state is not None and cfg.get("lookahead_enabled", True)
                        pan_kd_eff = 0.0 if ff_active else cfg["pan_kd"]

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
                                # Step slew toward zero but never command motion into the latch
                                if slew_enabled and self._pan_slew is not None:
                                    self._pan_slew.update(0.0, loop_dt, max_accel=max_pan_accel)
                            else:
                                pan_active = True
                                raw_pan_speed, norm_err_x = compute_axis_speed(
                                    error_px=error_x_px,
                                    # Anchor mode: normalize by the safe half-width (screen center
                                    # when oversized) with no inner deadband — the 2 px gate above
                                    # is the only entry/stop threshold. Kalman path keeps the
                                    # classic full-half-span + pixel-deadband shaping.
                                    half_span_px=(
                                        screen_center_x
                                        if not use_framing_anchor or anchor_is_oversized
                                        else max(1.0, width * float(cfg.get("safe_margin_x_pct", 0.15)))
                                    ),
                                    deadband_px=0.0 if use_framing_anchor else thresh_x,
                                    min_speed=cfg["min_pan_speed"],
                                    max_speed=max_pan_speed_eff,
                                    kd=pan_kd_eff,
                                    prev_norm_error=prev_norm_error_x,
                                    dt=det_dt,
                                    is_new_detection=is_new_detection,
                                    curve_exponent=cfg["speed_curve_exponent"],
                                )
                                if is_new_detection:
                                    prev_norm_error_x = norm_err_x

                                if slew_enabled and self._pan_slew is None:
                                    self._pan_slew = SlewRateLimiter(max_accel=max_pan_accel, dt=loop_dt)
                                signed_vel = (
                                    self._pan_slew.update(move_sign * raw_pan_speed, loop_dt, max_accel=max_pan_accel)
                                    if slew_enabled and self._pan_slew is not None
                                    else move_sign * raw_pan_speed
                                )
                                # Direction/speed derive strictly from the slewed velocity — a limiter
                                # decelerating through zero must never command reversed motion.
                                actual_sign, pan_speed = _slew_vel_to_dir_speed(signed_vel)
                                if actual_sign != 0 and latched_endstop_dir == actual_sign:
                                    actual_sign, pan_speed = 0, 0  # never drive into the latch

                                pan_speed, hit_limit = apply_hard_endstop(actual_sign, pan_speed, current_encoder, cfg)
                                if hit_limit:
                                    latched_endstop_dir = move_sign
                                    pan_active = False
                                    pan_dir = 0x03
                                    pan_speed = 0
                                    if self._pan_slew is not None:
                                        self._pan_slew.reset()
                                    xc.force_pan_stop()
                                    pan_force_stopped = True
                                else:
                                    pan_dir = 0x02 if actual_sign > 0 else (0x01 if actual_sign < 0 else 0x03)
                        else:
                            # In deadband (or holding): decay slew smoothly and creep at the residual
                            # speed until it drops below threshold, instead of a snap-stop.
                            pan_active = False
                            prev_norm_error_x = None
                            if slew_enabled and self._pan_slew is not None:
                                decayed = self._pan_slew.update(0.0, loop_dt, max_accel=max_pan_accel)
                                if abs(decayed) >= SLEW_OUTPUT_THRESHOLD and latched_endstop_dir == 0:
                                    # Creep direction derives from the slewed residual velocity.
                                    sign, creep_speed = _slew_vel_to_dir_speed(decayed)
                                    creep_speed, hit_limit = apply_hard_endstop(sign, creep_speed, current_encoder, cfg)
                                    if hit_limit:
                                        latched_endstop_dir = sign
                                        pan_dir = 0x03
                                        pan_speed = 0
                                        self._pan_slew.reset()
                                        xc.force_pan_stop()
                                        pan_force_stopped = True
                                    else:
                                        pan_dir = 0x02 if sign > 0 else 0x01
                                        pan_speed = creep_speed
                                else:
                                    pan_dir = 0x03
                                    pan_speed = 0

                        # Court elevation curve (Approach 3 CP2): when enabled, tilt is driven by
                        # a pan-keyed piecewise-linear profile instead of reactive vertical box
                        # chasing — action-box height fluctuations are ignored entirely. The
                        # pixel-based tilt path below remains the fallback when disabled.
                        if cfg.get("use_court_tilt_curve", True):
                            cur_tilt_d = xc.get_cached_position().get("tilt", 0)
                            curve_target_tilt = target_tilt_for_pan(current_encoder, cfg)
                            tilt_err_steps = float(curve_target_tilt) - float(cur_tilt_d)
                            deadband_steps = float(cfg.get("tilt_curve_deadband_steps", 25))
                            if abs(tilt_err_steps) > deadband_steps:
                                tilt_active = True
                                prev_norm_error_y = None
                                # _tilt_slew stays strictly in encoder-step sign (+ = increasing c.1.tilt);
                                # tilt_err_steps is already an encoder-space error, so its sign feeds it directly.
                                tilt_sign = 1 if tilt_err_steps > 0 else -1
                                # Proportional ramp (~full authority by ~300 steps of curve error),
                                # capped at the axis max and smoothed through the tilt slew limiter.
                                raw_tilt_speed = min(
                                    max_tilt_speed_eff,
                                    max(cfg["min_tilt_speed"], int(abs(tilt_err_steps) * 5.0)),
                                )
                                if slew_enabled and self._tilt_slew is None:
                                    self._tilt_slew = SlewRateLimiter(max_accel=max_tilt_accel, dt=loop_dt)
                                tilt_step_vel = (
                                    self._tilt_slew.update(tilt_sign * raw_tilt_speed, loop_dt, max_accel=max_tilt_accel)
                                    if slew_enabled and self._tilt_slew is not None
                                    else tilt_sign * raw_tilt_speed
                                )
                                # Encoder-step velocity -> protocol direction (inversion-aware).
                                tilt_dir, tilt_speed = _tilt_step_vel_to_cmd(
                                    tilt_step_vel, cfg.get("tilt_encoder_inverted", False)
                                )
                            else:
                                # Inside the curve deadband: settle tilt smoothly (no creep command).
                                tilt_active = False
                                prev_norm_error_y = None
                                tilt_dir = 0x03
                                tilt_speed = 0
                                if slew_enabled and self._tilt_slew is not None:
                                    self._tilt_slew.update(0.0, loop_dt, max_accel=max_tilt_accel)
                        elif abs(error_y_px) > thresh_y:
                            tilt_active = True
                            # Desired image-space motion (target below center -> "down") converted to
                            # encoder-step sign so _tilt_slew stays in c.1.tilt-increasing space;
                            # inverted mounting flips which sign belongs to each protocol direction.
                            tilt_inverted = cfg.get("tilt_encoder_inverted", False)
                            want_down = error_y_px > 0
                            tilt_sign = (-1 if not tilt_inverted else 1) if want_down else (1 if not tilt_inverted else -1)
                            raw_tilt_speed, norm_err_y = compute_axis_speed(
                                error_px=error_y_px,
                                half_span_px=screen_center_y,
                                deadband_px=thresh_y,
                                min_speed=cfg["min_tilt_speed"],
                                max_speed=max_tilt_speed_eff,
                                kd=cfg["tilt_kd"],
                                prev_norm_error=prev_norm_error_y,
                                dt=det_dt,
                                is_new_detection=is_new_detection,
                                curve_exponent=cfg["speed_curve_exponent"],
                            )
                            if is_new_detection:
                                prev_norm_error_y = norm_err_y

                            if slew_enabled and self._tilt_slew is None:
                                self._tilt_slew = SlewRateLimiter(max_accel=max_tilt_accel, dt=loop_dt)
                            tilt_step_vel = (
                                self._tilt_slew.update(tilt_sign * raw_tilt_speed, loop_dt, max_accel=max_tilt_accel)
                                if slew_enabled and self._tilt_slew is not None
                                else tilt_sign * raw_tilt_speed
                            )
                            tilt_dir, tilt_speed = _tilt_step_vel_to_cmd(tilt_step_vel, tilt_inverted)
                        else:
                            # Decay tilt slew smoothly; creep at residual speed instead of snapping to stop
                            tilt_active = False
                            prev_norm_error_y = None
                            if slew_enabled and self._tilt_slew is not None:
                                decayed_tilt = self._tilt_slew.update(0.0, loop_dt, max_accel=max_tilt_accel)
                                # Residual encoder-step velocity -> protocol direction (inversion-aware):
                                # creep continues in the same encoder direction it was already moving.
                                tilt_dir, tilt_speed = _tilt_step_vel_to_cmd(decayed_tilt, cfg.get("tilt_encoder_inverted", False))

                        if not pan_force_stopped:
                            xc.move(pan_dir, tilt_dir, pan_speed, tilt_speed)
                    else:
                        # No fresh target this frame. Momentum coasting: while within
                        # kalman_coast_sec of the last detection, keep driving through the
                        # same speed controller with exponentially decayed velocity instead
                        # of a snap-stop; once that window expires the court-zone director
                        # recovery machine takes over (see below).
                        pan_active = False
                        tilt_active = False
                        prev_norm_error_x = None
                        prev_norm_error_y = None
                        v_pan_display = None  # COASTING re-sets it below; director states show "n/a"
                        # Leaving a primary lock: box-size history must not survive the gap
                        prev_box_width_px = None
                        prev_box_area_px = None

                        since_detection = now - last_detection_time if last_detection_time > 0.0 else math.inf
                        coast_sec = cfg.get("kalman_coast_sec", 0.60)
                        kalman_enabled_now = cfg.get("kalman_enabled", True)
                        can_coast = (
                            kalman_enabled_now
                            and self._kalman_tracker is not None
                            and self._kalman_tracker.is_initialized()
                            and since_detection <= coast_sec
                            and director_state is None  # director recovery takes priority over momentum
                        )

                        if can_coast:
                            track_state = "COASTING"

                            # Decay world-space velocity exponentially; keep the filter state
                            # propagating so the setpoint tracks momentum smoothly.
                            decay = math.exp(-cfg.get("coast_velocity_decay", 2.5) * loop_dt)
                            self._kalman_tracker.decay_velocity(decay)
                            coast_pan_deg, coast_norm_y, v_coast = self._kalman_tracker.peek(0.0)
                            v_pan_display = v_coast

                            # Coast setpoint: velocity-only lead (no fresh-error lookahead),
                            # converted through the CURRENT encoder like the LOCKED path.
                            steps_per_deg_c = cfg["steps_per_degree"]
                            hfov_deg_c = cfg["camera_hfov_deg"]
                            slew_enabled_c = cfg.get("slew_rate_enabled", True)
                            max_pan_accel_c = cfg.get("max_pan_accel", 3500.0)

                            coast_setpoint_x_px = int(
                                screen_center_x
                                + world_pan_deg_to_error_px(
                                    coast_pan_deg, width, current_encoder, steps_per_deg_c, hfov_deg_c
                                )
                            )
                            coast_err_x = coast_setpoint_x_px - screen_center_x

                            # Defaults: no motion this frame unless a drive branch fires below
                            pan_dir = 0x03
                            pan_speed = 0
                            tilt_dir = 0x03
                            tilt_speed = 0

                            if abs(coast_err_x) > cfg["deadband_exit_x"]:
                                move_sign = 1 if coast_err_x > 0 else -1
                                if latched_endstop_dir == move_sign:
                                    pan_speed = 0
                                    if slew_enabled_c and self._pan_slew is not None:
                                        self._pan_slew.update(0.0, loop_dt, max_accel=max_pan_accel_c)
                                else:
                                    # Drive toward the coast setpoint at a speed proportional to the
                                    # remaining momentum. v_coast is deg/s; Canon XC pan/tilt speeds
                                    # are 0.01 deg/s, hence the x100 conversion (frame-width independent).
                                    raw_speed = min(
                                        cfg["max_pan_speed"],
                                        int(abs(v_coast) * 100.0),
                                    )
                                    if slew_enabled_c and self._pan_slew is None:
                                        self._pan_slew = SlewRateLimiter(max_accel=max_pan_accel_c, dt=loop_dt)
                                    signed_vel = (
                                        self._pan_slew.update(
                                            move_sign * raw_speed, loop_dt, max_accel=max_pan_accel_c
                                        )
                                        if slew_enabled_c and self._pan_slew is not None
                                        else move_sign * raw_speed
                                    )
                                    # Direction/speed derive strictly from the slewed velocity; a
                                    # reversal into the latched endstop direction is clamped out.
                                    actual_sign, pan_speed = _slew_vel_to_dir_speed(signed_vel)
                                    if actual_sign != 0 and latched_endstop_dir == actual_sign:
                                        actual_sign, pan_speed = 0, 0

                                    pan_speed, hit_limit = apply_hard_endstop(actual_sign, pan_speed, current_encoder, cfg)
                                    if hit_limit:
                                        latched_endstop_dir = move_sign
                                        pan_dir = 0x03
                                        pan_speed = 0
                                        if self._pan_slew is not None:
                                            self._pan_slew.reset()
                                        xc.force_pan_stop()
                                        pan_force_stopped = True
                                    else:
                                        pan_dir = 0x02 if actual_sign > 0 else (0x01 if actual_sign < 0 else 0x03)

                            else:
                                # Coast setpoint inside the deadband: bleed residual slew toward zero
                                # (no creep command) so a mid-coast relock never inherits stale momentum.
                                if slew_enabled_c and self._pan_slew is not None:
                                    self._pan_slew.update(0.0, loop_dt, max_accel=max_pan_accel_c)

                            # Tilt: decay residual slew, no new motion commands
                            max_tilt_accel_c = cfg.get("max_tilt_accel", 1500.0)
                            if slew_enabled_c and self._tilt_slew is not None:
                                decayed_tilt_c = self._tilt_slew.update(0.0, loop_dt, max_accel=max_tilt_accel_c)
                                tilt_dir, tilt_speed = _tilt_step_vel_to_cmd(decayed_tilt_c, cfg.get("tilt_encoder_inverted", False))

                            if not pan_force_stopped:
                                xc.move(pan_dir, tilt_dir, pan_speed, tilt_speed)
                        else:
                            # ---- Approach 3: Court-Zone director recovery -------------------------
                            # Momentum window expired (or never applicable): run the basketball-aware
                            # anticipation machine. FAST_BREAK_ANTICIPATE / HOOP_HOLD are time-boxed and
                            # hand off to MIDCOURT_RESET, which centers on center_encoder / midcourt_tilt
                            # at reset_pan_speed and waits there for re-acquisition. Every preset slew
                            # passes through SlewRateLimiter + apply_hard_endstop(); the latch and the
                            # force-stop bypass are never weakened. Return to DIRECTING requires
                            # reacquire_confirm_frames consecutive fresh primary detections (handled
                            # upstream, which also suppresses fallback cues while recovery is active).
                            slew_enabled_r = cfg.get("slew_rate_enabled", True)
                            max_pan_accel_r = cfg.get("max_pan_accel", 3500.0)
                            max_tilt_accel_r = cfg.get("max_tilt_accel", 1500.0)
                            reset_speed = int(cfg.get("reset_pan_speed", 1800))

                            if director_state is None:
                                # First lost frame after the momentum window: decide the phase once and
                                # halt immediately (queued stop + limiter reset clears stale momentum).
                                director_state = self._director_entry_state(current_encoder, smoothed_target_vel, cfg)
                                director_phase_start = now
                                reacquire_hits = 0
                                target_lost_since = now
                                # Recovery starts from a clean filter: a stale world-velocity state
                                # would seed wrong anticipation, and outlier gating keyed to it could
                                # deadlock re-acquisition. The confirming PRIMARY frame forces a
                                # fresh Kalman re-init + anchor reset (force_reacquire_reinit).
                                if self._kalman_tracker is not None:
                                    self._kalman_tracker.reset()
                                self._last_kalman_advance_mono = None
                                pending_outlier_target = None
                                if director_state == DIR_FAST_BREAK:
                                    # Direction of motion: +1 -> right hoop preset, -1 -> left hoop.
                                    director_hoop_dir = 1 if (smoothed_target_vel or 0.0) > 0 else -1
                                # MIDCOURT_RESET entered directly from a plain loss waits out
                                # extended_loss_reset_sec before its centering slew begins; phases
                                # handed off below start moving immediately.
                                director_motion_at = (
                                    now + float(cfg.get("extended_loss_reset_sec", 2.0))
                                    if director_state == DIR_MIDCOURT_RESET
                                    else now
                                )
                                track_state = director_state
                                xc.stop()
                                # Clear stale slew velocity so no momentum survives the stop
                                for limiter in (self._pan_slew, self._tilt_slew):
                                    if limiter is not None:
                                        limiter.reset()
                            elif self._director_phase_expired(director_state, director_phase_start, now, cfg):
                                # Anticipation budget exhausted -> the centering reset takes over.
                                director_state = DIR_MIDCOURT_RESET
                                director_phase_start = now
                                director_motion_at = now
                                track_state = director_state

                            pan_dir = 0x03
                            tilt_dir = 0x03
                            pan_speed = 0
                            tilt_speed = 0

                            if director_state == DIR_HOOP_HOLD:
                                # Near-hoop scrum: hold position for hoop_hold_sec. Settle residual
                                # slew toward zero without commanding creep motion.
                                if slew_enabled_r and self._pan_slew is not None:
                                    self._pan_slew.update(0.0, loop_dt, max_accel=max_pan_accel_r)
                                if slew_enabled_r and self._tilt_slew is not None:
                                    self._tilt_slew.update(0.0, loop_dt, max_accel=max_tilt_accel_r)
                            else:
                                # FAST_BREAK_ANTICIPATE (slew toward the anticipated hoop) or
                                # MIDCOURT_RESET (center on center_encoder), both at reset_pan_speed
                                # through the slew limiter + hard-endstop enforcement.
                                if director_state == DIR_FAST_BREAK:
                                    target_pan_r = float(
                                        cfg["right_hoop_pan"] if director_hoop_dir > 0 else cfg["left_hoop_pan"]
                                    )
                                else:
                                    target_pan_r = float(cfg.get("center_encoder", 0))
                                err_pan_r = target_pan_r - float(current_encoder)

                                arrival_band_steps = 40  # encoder-step band counted as "arrived"
                                if abs(err_pan_r) <= arrival_band_steps or now < director_motion_at:
                                    # Waiting out the extended-loss timer, or already at the preset:
                                    # settle residual slew without commanding creep motion.
                                    if slew_enabled_r and self._pan_slew is not None:
                                        self._pan_slew.update(0.0, loop_dt, max_accel=max_pan_accel_r)
                                else:
                                    move_sign_r = 1 if err_pan_r > 0 else -1
                                    if latched_endstop_dir != 0 and move_sign_r != latched_endstop_dir:
                                        latched_endstop_dir = 0
                                    if latched_endstop_dir == move_sign_r:
                                        # Latch blocks this direction: hold until re-acquisition.
                                        if slew_enabled_r and self._pan_slew is not None:
                                            self._pan_slew.update(0.0, loop_dt, max_accel=max_pan_accel_r)
                                    else:
                                        if slew_enabled_r and self._pan_slew is None:
                                            self._pan_slew = SlewRateLimiter(max_accel=max_pan_accel_r, dt=loop_dt)
                                        signed_vel_r = (
                                            self._pan_slew.update(move_sign_r * reset_speed, loop_dt, max_accel=max_pan_accel_r)
                                            if slew_enabled_r and self._pan_slew is not None
                                            else move_sign_r * reset_speed
                                        )
                                        # Direction/speed derive strictly from the slewed velocity.
                                        actual_sign_r, pan_speed = _slew_vel_to_dir_speed(signed_vel_r)
                                        if actual_sign_r != 0 and latched_endstop_dir == actual_sign_r:
                                            actual_sign_r, pan_speed = 0, 0

                                        pan_speed, hit_limit_r = apply_hard_endstop(actual_sign_r, pan_speed, current_encoder, cfg)
                                        if hit_limit_r:
                                            latched_endstop_dir = move_sign_r
                                            pan_dir = 0x03
                                            pan_speed = 0
                                            if self._pan_slew is not None:
                                                self._pan_slew.reset()
                                            xc.force_pan_stop()
                                            pan_force_stopped = True
                                        else:
                                            pan_dir = 0x02 if actual_sign_r > 0 else (0x01 if actual_sign_r < 0 else 0x03)

                                # Tilt (MIDCOURT_RESET only): ease toward midcourt_tilt through the
                                # tilt slew limiter, capped at the axis max. Fast break keeps elevation.
                                if director_state == DIR_MIDCOURT_RESET and now >= director_motion_at:
                                    err_tilt_r = float(cfg.get("midcourt_tilt", 0)) - float(xc.get_cached_position().get("tilt", 0))
                                    tilt_deadband_steps = float(cfg.get("tilt_curve_deadband_steps", 25))
                                    if abs(err_tilt_r) > tilt_deadband_steps:
                                        # err_tilt_r is already encoder-step space (+ = increase c.1.tilt).
                                        tilt_sign_r = 1 if err_tilt_r > 0 else -1
                                        raw_tilt_speed_r = min(
                                            int(cfg["max_tilt_speed"]),
                                            max(int(cfg["min_tilt_speed"]), int(abs(err_tilt_r) * 5.0)),
                                        )
                                        if slew_enabled_r and self._tilt_slew is None:
                                            self._tilt_slew = SlewRateLimiter(max_accel=max_tilt_accel_r, dt=loop_dt)
                                        tilt_step_vel_r = (
                                            self._tilt_slew.update(tilt_sign_r * raw_tilt_speed_r, loop_dt, max_accel=max_tilt_accel_r)
                                            if slew_enabled_r and self._tilt_slew is not None
                                            else tilt_sign_r * raw_tilt_speed_r
                                        )
                                        tilt_dir, tilt_speed = _tilt_step_vel_to_cmd(
                                            tilt_step_vel_r, cfg.get("tilt_encoder_inverted", False)
                                        )

                            if not pan_force_stopped:
                                xc.move(pan_dir, tilt_dir, pan_speed, tilt_speed)
                except Exception as exc:
                    import traceback
                    print(f"[TRACKING LOOP ERROR] {exc}")
                    traceback.print_exc()

            # Fresh frames that never reached update()/reinit() — empty detection, outlier-rejected
            # candidate, or fallback cue — still propagate the filter so v_pan_deg_s stays current
            # for COASTING / FAST_BREAK_ANTICIPATE. kalman_advanced_this_tick guarantees predict()
            # runs at most once per tick (stale frames and measurement updates set it above).
            if (
                cfg.get("kalman_enabled", True)
                and self._kalman_tracker is not None
                and is_new_detection
                and not kalman_advanced_this_tick
                and director_state is None
                and self._kalman_tracker.is_initialized()
            ):
                self._kalman_tracker.predict(loop_dt, process_noise=cfg["kalman_process_noise"])
                self._last_kalman_advance_mono = now_mono

            with self._status_lock:
                self._target_detected = best_target is not None
                # Status compat key: True while a director recovery phase is active.
                self._in_scan_mode = director_state is not None and cfg["tracking_enabled"]
                self._active_target_class = best_class

            # CPU-saving stream: only annotate and JPEG-encode when Web GUI viewers exist (~10-12 FPS)
            if has_viewers and (now_mono - last_preview_ts) >= 0.085:
                last_preview_ts = now_mono
                try:
                    annotated = self._draw_overlays(
                        frame=frame,
                        cfg=cfg,
                        latest_result=latest_result,
                        best_target=best_target,
                        current_encoder=current_encoder,
                        latched_endstop_dir=latched_endstop_dir,
                        now=now,
                        debug_raw_target_x=debug_raw_target_x,
                        debug_raw_target_y=debug_raw_target_y,
                        debug_kalman_target_x=debug_kalman_target_x,
                        debug_kalman_target_y=debug_kalman_target_y,
                        track_state=track_state if cfg["tracking_enabled"] else None,
                        v_pan_deg_s=v_pan_display,
                        cue_source=cue_source if cfg["tracking_enabled"] else None,
                        anchor_error=framing_anchor.smoothed_error,
                    )
                    self._publish_jpeg(annotated)
                except Exception as exc:
                    # Overlay/publish failures must never kill the tracking thread: a dead loop
                    # would strand the camera on its last command (e.g. an unbroken SCAN sweep).
                    # Throttled logging; camera control keeps running regardless.
                    if now_mono - last_preview_err_ts >= 10.0:
                        last_preview_err_ts = now_mono
                        import traceback

                        print(f"[PREVIEW ERROR] {exc}")
                        traceback.print_exc()
