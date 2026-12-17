const statusBadge = document.getElementById("statusBadge");
const trackingToggleBtn = document.getElementById("trackingToggleBtn");
const trackingBtnLabel = document.getElementById("trackingBtnLabel");
const trackingHint = document.getElementById("trackingHint");

const metricFps = document.getElementById("metricFps");
const metricInf = document.getElementById("metricInf");
const metricEnc = document.getElementById("metricEnc");
const metricTarget = document.getElementById("metricTarget");
const metricXc = document.getElementById("metricXc");
const metricViewers = document.getElementById("metricViewers");
const modelBanner = document.getElementById("modelBanner");

const previewToggleBtn = document.getElementById("previewToggleBtn");
const previewContainer = document.getElementById("previewContainer");
const videoFeed = document.getElementById("videoFeed");

const settingsForm = document.getElementById("settingsForm");
const reloadConfigBtn = document.getElementById("reloadConfigBtn");
const saveStatus = document.getElementById("saveStatus");

let trackingEnabled = false;
let previewOpen = false;

const INT_FIELDS = new Set([
  "xc_port",
  "inference_imgsz",
  "deadband_enter_x",
  "deadband_exit_x",
  "deadband_enter_y",
  "deadband_exit_y",
  "min_pan_speed",
  "max_pan_speed",
  "min_tilt_speed",
  "max_tilt_speed",
  "center_encoder",
  "left_endstop",
  "right_endstop",
  "hard_stop_margin_steps",
  // Multi-cue recovery (CP4)
  "neutral_tilt_encoder",
  "reacquire_confirm_frames",
  // Court-zone director (Approach 3)
  "left_hoop_pan",
  "right_hoop_pan",
  "left_hoop_tilt",
  "midcourt_tilt",
  "right_hoop_tilt",
  "tilt_curve_deadband_steps",
  "reset_pan_speed",
]);

const FLOAT_FIELDS = new Set([
  "encoder_poll_hz",
  "confidence_threshold",
  "pan_kd",
  "tilt_kd",
  "target_lost_debounce_seconds",
  "scan_duration_seconds",
  "scan_speed_multiplier",
  // Kalman filter parameters
  "kalman_process_noise",
  "kalman_measurement_noise",
  "kalman_lead_sec",
  "kalman_coast_sec",
  "coast_velocity_decay",
  // World-space tracking helpers
  "camera_hfov_deg",
  "outlier_gate_norm",
  "speed_curve_exponent",
  // Lookahead framing parameters
  "lookahead_x_gain",
  "lookahead_max_offset",
  // Slew-rate limiter parameters
  "max_pan_accel",
  "max_tilt_accel",
  // Multi-cue recovery (CP4)
  "secondary_hold_seconds",
  "motion_diff_threshold",
  "motion_min_area_ratio",
  // Court-zone director (Approach 3)
  "safe_margin_x_pct",
  "anchor_smoothing_alpha",
  "fast_break_vel_threshold",
  "fast_break_slew_sec",
  "hoop_hold_sec",
  "extended_loss_reset_sec",
  // Action-box adaptations (Approach 1/2 add-ons)
  "bbox_jitter_threshold",
  "bbox_noise_scale",
  "min_reacquire_area_ratio",
]);

const BOOL_FIELDS = new Set([
  "enable_model_inference",
  "debug_encoder_tracking",
  // Kalman filter, lookahead, and slew rate toggles
  "kalman_enabled",
  "lookahead_enabled",
  "slew_rate_enabled",
  // Multi-cue tracking (CP4)
  "use_bytetrack",
  // Court-zone director (Approach 3)
  "use_court_tilt_curve",
  "use_framing_anchor",
  "tilt_encoder_inverted",
]);

function renderTrackingToggle(enabled) {
  trackingEnabled = Boolean(enabled);
  trackingToggleBtn.classList.toggle("on", trackingEnabled);
  trackingToggleBtn.classList.toggle("off", !trackingEnabled);
  trackingToggleBtn.setAttribute("aria-pressed", String(trackingEnabled));
  trackingBtnLabel.textContent = trackingEnabled ? "TRACKING ON" : "TRACKING OFF";
  trackingHint.textContent = trackingEnabled
    ? "Auto-tracking active. Click to immediately stop PTZ movement."
    : "Motors stopped safely. Toggle ON to begin PTZ tracking.";
}

function renderStatus(status) {
  renderTrackingToggle(status.tracking_enabled);

  statusBadge.textContent = status.state;
  statusBadge.classList.remove("badge-active", "badge-paused", "badge-disconnected");
  if (status.state === "Active") {
    statusBadge.classList.add("badge-active");
  } else if (status.state === "Paused") {
    statusBadge.classList.add("badge-paused");
  } else {
    statusBadge.classList.add("badge-disconnected");
  }

  metricFps.textContent = `${Number(status.fps || 0).toFixed(1)}`;
  metricInf.textContent = `${Number(status.inference_ms || 0).toFixed(1)} ms`;
  metricEnc.textContent = `${status.encoder_pan ?? 0} / ${status.encoder_tilt ?? 0}`;
  metricTarget.textContent = status.target_detected
    ? (status.active_target_class || "Locked").toUpperCase()
    : (status.in_scan_mode ? "Scanning" : "None");
  metricXc.textContent = status.xc_connected ? "Online" : "Offline";
  metricViewers.textContent = String(status.stream_clients ?? 0);

  if (status.model_error) {
    modelBanner.textContent = `Model warning: ${status.model_error}`;
    modelBanner.classList.remove("hidden");
  } else {
    modelBanner.classList.add("hidden");
  }
}

async function pollStatus() {
  try {
    const res = await fetch("/api/status");
    if (res.ok) {
      renderStatus(await res.json());
    }
  } catch (err) {
    console.error("Status poll failed:", err);
  }
}

async function loadConfig() {
  try {
    const res = await fetch("/api/config");
    if (!res.ok) return;
    const cfg = await res.json();

    for (const el of settingsForm.elements) {
      if (!el.name || !(el.name in cfg)) continue;
      if (el.type === "checkbox") {
        el.checked = Boolean(cfg[el.name]);
      } else if (
        (el.name === "target_class_priority" || el.name === "secondary_cluster_classes") &&
        Array.isArray(cfg[el.name])
      ) {
        el.value = cfg[el.name].join(", ");
      } else {
        el.value = cfg[el.name] ?? "";
      }
    }
  } catch (err) {
    console.error("Config load failed:", err);
  }
}

trackingToggleBtn.addEventListener("click", async () => {
  const next = !trackingEnabled;
  trackingToggleBtn.disabled = true;
  try {
    const res = await fetch("/api/tracking", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled: next }),
    });
    if (res.ok) {
      const data = await res.json();
      renderTrackingToggle(data.tracking_enabled);
      await pollStatus();
    }
  } finally {
    trackingToggleBtn.disabled = false;
  }
});

previewToggleBtn.addEventListener("click", () => {
  previewOpen = !previewOpen;
  if (previewOpen) {
    previewContainer.classList.remove("hidden");
    previewToggleBtn.textContent = "Hide Preview";
    videoFeed.src = `/video_feed?t=${Date.now()}`;
  } else {
    previewContainer.classList.add("hidden");
    previewToggleBtn.textContent = "Show Preview";
    videoFeed.removeAttribute("src");
  }
});

reloadConfigBtn.addEventListener("click", async () => {
  await loadConfig();
  saveStatus.textContent = "Reloaded from server";
  setTimeout(() => { saveStatus.textContent = ""; }, 2500);
});

settingsForm.addEventListener("submit", async (evt) => {
  evt.preventDefault();
  const payload = {};

  for (const el of settingsForm.elements) {
    if (!el.name) continue;
    if (BOOL_FIELDS.has(el.name)) {
      payload[el.name] = el.checked;
    } else if (INT_FIELDS.has(el.name)) {
      payload[el.name] = parseInt(el.value, 10);
    } else if (FLOAT_FIELDS.has(el.name)) {
      payload[el.name] = parseFloat(el.value);
    } else if (el.name === "target_class_priority" || el.name === "secondary_cluster_classes") {
      payload[el.name] = el.value
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
    } else {
      payload[el.name] = el.value;
    }
  }

  saveStatus.textContent = "Saving...";
  try {
    const res = await fetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      saveStatus.textContent = "Saved & applied live";
      await loadConfig();
      await pollStatus();
    } else {
      saveStatus.textContent = "Save failed";
    }
  } catch (err) {
    saveStatus.textContent = "Network error";
    console.error(err);
  }
  setTimeout(() => { saveStatus.textContent = ""; }, 3000);
});

loadConfig();
pollStatus();
setInterval(pollStatus, 1000);
