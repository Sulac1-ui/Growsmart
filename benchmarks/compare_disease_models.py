"""Benchmark Base Custom CNN vs MobileNetV3 (TensorFlow CPU vs ONNX Runtime CPU).

Each model is benchmarked in an isolated child process so Peak RAM (RSS) and
cold-start load time are measured cleanly without shared runtime memory.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import psutil

BASE_DIR = Path(__file__).resolve().parent.parent


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def run_worker(backend: str, model_path: Path, height: int, width: int, warmup: int, runs: int) -> dict:
    rng = np.random.default_rng(42)
    sample = rng.random((1, height, width, 3), dtype=np.float32)

    tracemalloc.start()
    rss_before = _rss_mb()
    t_load0 = time.perf_counter()

    if backend == "tf":
        import tensorflow as tf

        tf.config.set_visible_devices([], "GPU")
        model = tf.keras.models.load_model(model_path, compile=False)

        def infer(x: np.ndarray) -> np.ndarray:
            return model(x, training=False).numpy()

    elif backend == "onnx":
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name

        def infer(x: np.ndarray) -> np.ndarray:
            return sess.run(None, {input_name: x})[0]

    else:
        raise ValueError(f"Unsupported backend: {backend}")

    load_ms = (time.perf_counter() - t_load0) * 1000.0
    rss_after_load = _rss_mb()

    # Warmup
    out = None
    for _ in range(warmup):
        out = infer(sample)

    # Timed runs + track peak RSS
    latencies = []
    peak_rss = max(rss_after_load, _rss_mb())
    for _ in range(runs):
        t0 = time.perf_counter()
        out = infer(sample)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        cur_rss = _rss_mb()
        if cur_rss > peak_rss:
            peak_rss = cur_rss

    _, tracemalloc_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    arr = np.array(latencies, dtype=np.float64)
    return {
        "backend": backend,
        "model_path": str(model_path),
        "disk_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
        "load_ms": round(load_ms, 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "rss_before_mb": round(rss_before, 2),
        "rss_after_load_mb": round(rss_after_load, 2),
        "peak_rss_mb": round(peak_rss, 2),
        "rss_delta_mb": round(peak_rss - rss_before, 2),
        "py_heap_peak_mb": round(tracemalloc_peak / (1024 * 1024), 2),
        "sample_output_top1": int(np.argmax(out[0])),
        "sample_output_checksum": round(float(np.sum(out[0])), 6),
    }


def benchmark_in_subprocess(
    label: str, backend: str, model_path: Path, height: int, width: int, warmup: int, runs: int
) -> dict:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--backend",
        backend,
        "--model",
        str(model_path),
        "--height",
        str(height),
        "--width",
        str(width),
        "--warmup",
        str(warmup),
        "--runs",
        str(runs),
    ]
    env = os.environ.copy()
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
    # Last line of stdout is JSON payload
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    payload["label"] = label
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Base CNN vs MobileNetV3 (TF vs ONNX) latency & RAM.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--backend", choices=["tf", "onnx"], help=argparse.SUPPRESS)
    parser.add_argument("--model", type=Path, help=argparse.SUPPRESS)

    parser.add_argument("--base-tf", type=Path, default=BASE_DIR / "saved_model" / "detect_using_cnn.h5")
    parser.add_argument("--base-onnx", type=Path, default=BASE_DIR / "saved_model" / "detect_using_cnn.onnx")
    parser.add_argument(
        "--mobilenet-tf",
        type=Path,
        default=BASE_DIR / "saved_model" / "mobilenetv3_disease.keras",
    )
    parser.add_argument(
        "--mobilenet-onnx",
        type=Path,
        default=BASE_DIR / "saved_model" / "mobilenetv3_disease.onnx",
    )
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--out", type=Path, default=BASE_DIR / "saved_model" / "disease_benchmark.json")
    args = parser.parse_args()

    if args.worker:
        res = run_worker(args.backend, args.model, args.height, args.width, args.warmup, args.runs)
        print(json.dumps(res))
        return

    candidates = [
        ("Base Custom CNN (TF .h5)", "tf", args.base_tf),
        ("Base Custom CNN (ONNX)", "onnx", args.base_onnx),
        ("MobileNetV3-Small (TF .keras)", "tf", args.mobilenet_tf),
        ("MobileNetV3-Small (ONNX)", "onnx", args.mobilenet_onnx),
    ]

    results = []
    for label, backend, path in candidates:
        if not path.exists():
            print(f"[SKIP] {label}: not found at {path}")
            continue
        print(f"Benchmarking {label} ({path.name})...")
        results.append(
            benchmark_in_subprocess(label, backend, path, args.height, args.width, args.warmup, args.runs)
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"warmup": args.warmup, "runs": args.runs, "results": results}, indent=2))

    print("\n=== Disease Detection CPU Benchmark (Latency, Size & RAM) ===")
    header = (
        f"{'Model':<31} {'Disk(MB)':>8} {'Load(ms)':>9} {'Mean(ms)':>9} "
        f"{'P50(ms)':>8} {'P95(ms)':>8} {'PeakRSS(MB)':>12} {'RSS+MB':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['label']:<31} "
            f"{r['disk_mb']:>8.2f} "
            f"{r['load_ms']:>9.1f} "
            f"{r['mean_ms']:>9.2f} "
            f"{r['p50_ms']:>8.2f} "
            f"{r['p95_ms']:>8.2f} "
            f"{r['peak_rss_mb']:>12.1f} "
            f"{r['rss_delta_mb']:>8.1f}"
        )
    print(f"\nSaved benchmark report to {args.out}")


if __name__ == "__main__":
    main()
