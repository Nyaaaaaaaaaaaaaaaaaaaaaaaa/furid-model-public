from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark ONNX model latency on CPU")
    parser.add_argument("--onnx", type=str, required=True, help="Path to ONNX model")
    parser.add_argument("--batch", type=int, default=1, help="Batch size")
    parser.add_argument("--image-size", type=int, default=224, help="Input image size")
    parser.add_argument("--runs", type=int, default=200, help="Number of timed runs")
    parser.add_argument("--warmup", type=int, default=30, help="Number of warmup runs")
    parser.add_argument("--threads", type=int, default=1, help="intra_op_num_threads")
    parser.add_argument(
        "--opt-level",
        type=str,
        default="all",
        choices=["disable", "basic", "extended", "all"],
        help="ONNX Runtime graph optimization level",
    )
    return parser.parse_args()


def pick_opt_level(name: str):
    if name == "disable":
        return ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if name == "basic":
        return ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    if name == "extended":
        return ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    return ort.GraphOptimizationLevel.ORT_ENABLE_ALL


def main() -> None:
    args = parse_args()
    onnx_path = Path(args.onnx).expanduser().resolve()
    if not onnx_path.exists():
        raise FileNotFoundError(f"onnx file not found: {onnx_path}")
    if args.batch <= 0:
        raise ValueError("--batch must be > 0")
    if args.image_size <= 0:
        raise ValueError("--image-size must be > 0")
    if args.runs <= 0:
        raise ValueError("--runs must be > 0")
    if args.warmup < 0:
        raise ValueError("--warmup must be >= 0")
    if args.threads <= 0:
        raise ValueError("--threads must be > 0")

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = pick_opt_level(args.opt_level)

    sess = ort.InferenceSession(
        str(onnx_path),
        sess_options=so,
        providers=["CPUExecutionProvider"],
    )
    input_name = sess.get_inputs()[0].name
    x = np.random.randn(args.batch, 3, args.image_size, args.image_size).astype(np.float32)

    for _ in range(args.warmup):
        sess.run(None, {input_name: x})

    times_ms = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        sess.run(None, {input_name: x})
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times_ms, dtype=np.float64)
    print(f"onnx={onnx_path}")
    print(f"batch={args.batch} image_size={args.image_size} threads={args.threads}")
    print(f"runs={args.runs} warmup={args.warmup} opt_level={args.opt_level}")
    print(f"mean_ms={arr.mean():.4f}")
    print(f"p50_ms={np.percentile(arr, 50):.4f}")
    print(f"p95_ms={np.percentile(arr, 95):.4f}")
    print(f"p99_ms={np.percentile(arr, 99):.4f}")
    print(f"throughput_img_per_s={1000.0 * args.batch / arr.mean():.2f}")


if __name__ == "__main__":
    main()
