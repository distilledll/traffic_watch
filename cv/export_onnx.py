import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from ultralytics import YOLO


def export(weights: str, int8: bool) -> str:
    """Export YOLOv8 weights to ONNX (FP32 or INT8).

    Returns path to the exported .onnx file.
    """
    model = YOLO(weights)
    export_path = model.export(
        format="onnx",
        imgsz=640,
        dynamic=False,
        int8=int8,
        simplify=True,
    )
    return str(export_path)


def benchmark(onnx_path: str, runs: int = 50) -> float:
    """Run inference benchmark and return mean latency in ms."""
    sess = ort.InferenceSession(
        onnx_path,
        providers=["CPUExecutionProvider"],
    )
    input_name = sess.get_inputs()[0].name
    dummy = {input_name: np.random.rand(1, 3, 640, 640).astype(np.float32)}

    for _ in range(5):
        sess.run(None, dummy)

    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, dummy)
    elapsed = time.perf_counter() - t0

    return elapsed / runs * 1000


def print_model_info(onnx_path: str, latency_ms: float, runs: int) -> None:
    size_mb = Path(onnx_path).stat().st_size / (1024 ** 2)
    print(f"\n{'─' * 50}")
    print(f"  Model   : {onnx_path}")
    print(f"  Size    : {size_mb:.1f} MB")
    print(f"  Latency : {latency_ms:.1f} ms/frame (mean over {runs} runs)")
    print(f"{'─' * 50}\n")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Export YOLOv8n to ONNX (FP32 or INT8) and benchmark."
    )
    ap.add_argument(
        "--weights",
        default="yolov8n.pt",
        help="Path to YOLOv8 .pt weights (default: yolov8n.pt)",
    )
    ap.add_argument(
        "--int8",
        action="store_true",
        help="Quantize to INT8 (default: FP32)",
    )
    ap.add_argument(
        "--runs",
        type=int,
        default=50,
        help="Number of benchmark inference runs (default: 50)",
    )
    ap.add_argument(
        "--output-dir",
        default="models",
        help="Directory to place the exported model (default: models/)",
    )
    args = ap.parse_args()

    print(f"Exporting {args.weights} → ONNX {'INT8' if args.int8 else 'FP32'} ...")
    onnx_path = export(args.weights, args.int8)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / Path(onnx_path).name
    if Path(onnx_path).resolve() != dest.resolve():
        Path(onnx_path).rename(dest)
        onnx_path = str(dest)

    print("Running benchmark ...")
    latency_ms = benchmark(onnx_path, runs=args.runs)
    print_model_info(onnx_path, latency_ms, args.runs)


if __name__ == "__main__":
    main()
