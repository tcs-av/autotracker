"""Export the custom YOLO .pt model to ONNX and OpenVINO and benchmark both on CPU."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# Match systemd Ryzen 7 5700G CPU thread pinning before loading inference runtimes
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import weighted_model  # noqa: E402, F401 - required for unpickling WeightedDetectionModel
from ultralytics import YOLO  # noqa: E402

PT_MODEL_NAME = "Setv9_v5_E300_ActionBallUpWeightP55.pt"
CONFIG_PATH = BASE_DIR / "config.json"


def register_safe_globals() -> None:
    """Allow PyTorch to unpickle the custom WeightedDetectionModel class."""
    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([weighted_model.WeightedDetectionModel])
    # Also expose on __main__ in case checkpoint references __main__.WeightedDetectionModel
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and not hasattr(main_mod, "WeightedDetectionModel"):
        setattr(main_mod, "WeightedDetectionModel", weighted_model.WeightedDetectionModel)


def benchmark_model(model_path: Path, label: str, warmup: int = 5, runs: int = 30) -> float:
    """Run CPU inference latency benchmark on dummy 640x640 RGB frames."""
    model = YOLO(str(model_path), task="detect")
    rng = np.random.default_rng(42)
    dummy_frame = rng.integers(0, 256, size=(640, 640, 3), dtype=np.uint8)

    for _ in range(warmup):
        model(dummy_frame, device="cpu", imgsz=640, verbose=False)

    start = time.perf_counter()
    for _ in range(runs):
        model(dummy_frame, device="cpu", imgsz=640, verbose=False)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    avg_ms = elapsed_ms / runs
    print(f"[BENCHMARK] {label}: {avg_ms:.2f} ms/frame ({1000.0 / avg_ms:.1f} FPS) over {runs} runs")
    return avg_ms


def update_config_model_path(model_rel_path: str) -> None:
    """Create or update config.json with the fastest exported model_path."""
    config = {}
    if CONFIG_PATH.exists():
        try:
            config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            config = {}

    config["model_path"] = model_rel_path
    CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"[CONFIG] Updated {CONFIG_PATH} model_path -> {model_rel_path}")


def main() -> None:
    register_safe_globals()

    pt_path = BASE_DIR / PT_MODEL_NAME
    if not pt_path.exists():
        raise FileNotFoundError(f"Source model not found: {pt_path}")

    print(f"[EXPORT] Loading {pt_path} ...")
    model = YOLO(str(pt_path))

    print("[EXPORT] Exporting to ONNX (imgsz=640, simplify=True)...")
    onnx_exported = Path(model.export(format="onnx", imgsz=640, simplify=True))

    print("[EXPORT] Exporting to OpenVINO (imgsz=640)...")
    openvino_exported = Path(model.export(format="openvino", imgsz=640))

    print("\n[BENCHMARK] Running CPU latency comparison (640x640 dummy frames)...")
    onnx_ms = benchmark_model(onnx_exported, "ONNX Runtime")
    openvino_ms = benchmark_model(openvino_exported, "OpenVINO")

    if openvino_ms <= onnx_ms:
        winner_path = openvino_exported
        winner_label = "OpenVINO"
    else:
        winner_path = onnx_exported
        winner_label = "ONNX Runtime"

    try:
        rel_winner = str(winner_path.resolve().relative_to(BASE_DIR.resolve()))
    except ValueError:
        rel_winner = str(winner_path.resolve())

    print(f"\n[RESULT] Faster format: {winner_label} ({rel_winner})")
    print(f"  ONNX Runtime : {onnx_ms:.2f} ms/frame")
    print(f"  OpenVINO     : {openvino_ms:.2f} ms/frame")
    update_config_model_path(rel_winner)


if __name__ == "__main__":
    main()
