"""Export the custom YOLO .pt model to ONNX and OpenVINO and benchmark both on CPU."""

from __future__ import annotations

import argparse
import json
import os
import shutil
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


def benchmark_model(model_path: Path, label: str, imgsz: int, warmup: int = 5, runs: int = 30) -> float:
    """Run CPU inference latency benchmark on realistic 720x1280x3 dummy frames."""
    # Reload model to avoid stale export state
    model = YOLO(str(model_path), task="detect")
    
    # Generate realistic 720x1280x3 (uint8) dummy frame for real-world RTSP resize/letterbox overhead
    rng = np.random.default_rng(42)
    dummy_frame = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)

    # Warmup runs
    for _ in range(warmup):
        model(dummy_frame, device="cpu", imgsz=imgsz, verbose=False)

    # Timed runs
    start = time.perf_counter()
    for _ in range(runs):
        model(dummy_frame, device="cpu", imgsz=imgsz, verbose=False)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    avg_ms = elapsed_ms / runs
    print(f"[BENCHMARK] {label} @ {imgsz}x{imgsz}: {avg_ms:.2f} ms/frame ({1000.0 / avg_ms:.1f} FPS) over {runs} runs")
    return avg_ms


def export_openvino_variant(pt_path: Path, imgsz: int, int8: bool = False, data: str | None = None) -> Path:
    """
    Export a PyTorch model to OpenVINO with specified size and optional INT8.
    
    Args:
        pt_path: Path to the PyTorch .pt model file
        imgsz: Input image size (square) for export
        int8: Whether to export INT8 quantized model
        data: Optional path to YOLO dataset .yaml calibration file for INT8
        
    Returns:
        Path to the exported model directory with unique naming
    """
    # Reload model before each export to avoid stale export state
    model = YOLO(str(pt_path))
    
    # Build export kwargs
    export_kwargs = {"format": "openvino", "imgsz": imgsz, "int8": int8}
    if int8 and data is not None:
        export_kwargs["data"] = data
    
    # Perform export
    exported_dir = Path(model.export(**export_kwargs))
    
    # Rename to unique sibling directory
    target_name = f"{pt_path.stem}_openvino_{'int8' if int8 else 'fp32'}_{imgsz}"
    target_dir = BASE_DIR / f"{target_name}.ov"
    
    # If target exists and differs from exported, remove it before moving
    if target_dir.exists() and str(exported_dir) != str(target_dir):
        shutil.rmtree(target_dir)
    
    # Move to target location
    shutil.move(str(exported_dir), str(target_dir))
    
    return target_dir


def update_config_model_path(model_rel_path: str, imgsz: int) -> None:
    """Create or update config.json with the fastest exported model_path and imgsz."""
    config = {}
    if CONFIG_PATH.exists():
        try:
            config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            config = {}

    config["model_path"] = model_rel_path
    config["inference_imgsz"] = imgsz
    CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"[CONFIG] Updated {CONFIG_PATH}: model_path -> {model_rel_path}, inference_imgsz -> {imgsz}")


def main() -> None:
    register_safe_globals()
    
    # CLI argument parsing
    parser = argparse.ArgumentParser(
        description="Export YOLO model to ONNX/OpenVINO and benchmark on CPU"
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[640, 512, 480],
        help="List of input sizes to export and benchmark (default: 640 512 480)"
    )
    parser.add_argument(
        "--int8",
        action="store_true",
        default=False,
        help="Also export and benchmark OpenVINO INT8 quantization"
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to YOLO dataset .yaml file for INT8 calibration (required with --int8)"
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=30,
        help="Number of timed inference runs per model (default: 30)"
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Number of warmup runs per model (default: 5)"
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        default=False,
        help="Update config.json with the fastest model (prevents accidental overwrite during tests)"
    )
    
    args = parser.parse_args()
    
    pt_path = BASE_DIR / PT_MODEL_NAME
    if not pt_path.exists():
        raise FileNotFoundError(f"Source model not found: {pt_path}")
    
    print(f"[EXPORT] Loading {pt_path} ...")
    
    # Collect benchmark results
    results = []
    
    for imgsz in sorted(args.sizes):
        # FP32 export and benchmark
        onnx_path = export_openvino_variant(pt_path, imgsz, int8=False)
        
        print(f"\n[BENCHMARK] Testing ONNX Runtime @ {imgsz}x{imgsz} ...")
        onnx_ms = benchmark_model(onnx_path, "ONNX Runtime", imgsz=imgsz, warmup=args.warmup, runs=args.runs)
        
        openvino_path = export_openvino_variant(pt_path, imgsz, int8=False)
        print(f"[BENCHMARK] Testing OpenVINO FP32 @ {imgsz}x{imgsz} ...")
        openvino_ms = benchmark_model(openvino_path, "OpenVINO FP32", imgsz=imgsz, warmup=args.warmup, runs=args.runs)
        
        # Determine winner for this size (lower is better)
        if onnx_ms <= openvino_ms:
            winner_label = f"ONNX ({imgsz}x{imgsz})"
            winner_path = onnx_path
            results.append((winner_label, imgsz, "FP32", onnx_ms, 1000.0 / onnx_ms, str(onnx_path.resolve().relative_to(BASE_DIR.resolve()) if onnx_path.parent == BASE_DIR else str(onnx_path.resolve()))))
        else:
            winner_label = f"OpenVINO ({imgsz}x{imgsz})"
            winner_path = openvino_path
            results.append((winner_label, imgsz, "FP32", openvino_ms, 1000.0 / openvino_ms, str(openvino_path.resolve().relative_to(BASE_DIR.resolve()) if openvino_path.parent == BASE_DIR else str(openvino_path.resolve()))))
    
    # INT8 export and benchmark (if requested)
    if args.int8:
        if args.data is None:
            print(f"\n[WARNING] --int8 specified but no --data provided. Skipping INT8 quantization.")
        else:
            for imgsz in sorted(args.sizes):
                try:
                    print(f"\n[BENCHMARK] Testing OpenVINO INT8 @ {imgsz}x{imgsz} ...")
                    openvino_int8_path = export_openvino_variant(pt_path, imgsz, int8=True, data=args.data)
                    
                    # Reload model for clean INT8 benchmark
                    model_int8 = YOLO(str(openvino_int8_path), task="detect")
                    rng = np.random.default_rng(42)
                    dummy_frame = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
                    
                    # Warmup
                    for _ in range(args.warmup):
                        model_int8(dummy_frame, device="cpu", imgsz=imgsz, verbose=False)
                    
                    # Timed runs
                    start = time.perf_counter()
                    for _ in range(args.runs):
                        model_int8(dummy_frame, device="cpu", imgsz=imgsz, verbose=False)
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    avg_ms = elapsed_ms / args.runs
                    
                    results.append((f"OpenVINO INT8 ({imgsz}x{imgsz})", imgsz, "INT8", avg_ms, 1000.0 / avg_ms, str(openvino_int8_path.resolve().relative_to(BASE_DIR.resolve()) if openvino_int8_path.parent == BASE_DIR else str(openvino_int8_path.resolve()))))
                    print(f"[BENCHMARK] OpenVINO INT8 @ {imgsz}x{imgsz}: {avg_ms:.2f} ms/frame ({1000.0 / avg_ms:.1f} FPS)")
                except Exception as exc:
                    print(f"\n[WARNING] Failed to export/benchmark INT8 quantization: {exc}")
    
    # Sort results by avg_ms ascending (fastest first)
    results.sort(key=lambda x: x[3])
    
    # Print sorted summary table if there are results
    if results:
        print("\n" + "=" * 100)
        print(f"{'Variant':<25} {'imgsz':>8} {'Precision':>10} {'ms/frame':>12} {'FPS':>8} {'Path'}")
        print("=" * 100)
        for variant, imgsz, precision, avg_ms, fps, path in results:
            print(f"{variant:<25} {imgsz:>8} {precision:>10} {avg_ms:>12.2f} {fps:>8.1f} {path}")
        print("=" * 100)
    
    # Apply config update only if --apply flag is passed
    if args.apply and results:
        winner = results[0]
        variant, imgsz, precision, _, _, path = winner
        update_config_model_path(path, imgsz)
        print(f"\n[FASTEST] Recommended: {variant} ({precision}) at {imgsz}x{imgsz}")


if __name__ == "__main__":
    main()
