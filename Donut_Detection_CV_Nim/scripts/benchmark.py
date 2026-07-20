"""Benchmarking script for Donut Detection Pipeline."""

import argparse
import os
import sys
import platform
import time
from pathlib import Path
from typing import List, Dict, Any
import pandas as pd
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from donut_detection.config import load_config
from donut_detection.pipeline import run_pipeline
from donut_detection.synthetic import generate_synthetic_dataset

def run_benchmarks(input_dir: str, worker_counts: List[int], counts: List[int]) -> List[Dict[str, Any]]:
    """Runs benchmarks across image batch sizes, execution modes, and worker counts."""
    max_count = max(counts)
    in_path = Path(input_dir)
    existing_images = sorted([p for p in in_path.glob("*.jpg")])

    if len(existing_images) < max_count:
        print(f"Generating {max_count} synthetic benchmark images in '{input_dir}'...")
        generate_synthetic_dataset(input_dir, count=max_count, seed=42)

    all_images = sorted([str(p) for p in in_path.glob("*.jpg")])

    results = []
    base_cfg = load_config("config/default.yaml")

    for img_count in counts:
        batch_paths = all_images[:img_count]
        batch_dir = in_path / f"_bench_tmp_{img_count}"
        batch_dir.mkdir(parents=True, exist_ok=True)
        for p in batch_paths:
            target = batch_dir / Path(p).name
            if not target.exists():
                import shutil
                shutil.copy(p, target)

        # 1. Sequential Mode
        print(f"\n--- Benchmarking Batch Size {img_count} | Mode: sequential | Workers: 1 ---")
        start = time.perf_counter()
        res = run_pipeline(str(batch_dir), "data/results/_tmp_bench", base_cfg, execution_mode="sequential", workers=1)
        dur = time.perf_counter() - start
        avg_dur = dur / img_count
        throughput = img_count / dur if dur > 0 else 0

        results.append({
            "mode": "sequential",
            "workers": 1,
            "image_count": img_count,
            "total_duration_sec": round(dur, 4),
            "avg_duration_sec": round(avg_dur, 4),
            "throughput_img_per_sec": round(throughput, 2),
            "cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
            "opencv_version": cv2.__version__,
        })

        # 2. Thread and Process Modes
        for mode in ["thread", "process"]:
            for w in worker_counts:
                print(f"--- Benchmarking Batch Size {img_count} | Mode: {mode} | Workers: {w} ---")
                start = time.perf_counter()
                res = run_pipeline(str(batch_dir), "data/results/_tmp_bench", base_cfg, execution_mode=mode, workers=w)
                dur = time.perf_counter() - start
                avg_dur = dur / img_count
                throughput = img_count / dur if dur > 0 else 0

                results.append({
                    "mode": mode,
                    "workers": w,
                    "image_count": img_count,
                    "total_duration_sec": round(dur, 4),
                    "avg_duration_sec": round(avg_dur, 4),
                    "throughput_img_per_sec": round(throughput, 2),
                    "cpu_count": os.cpu_count(),
                    "python_version": platform.python_version(),
                    "opencv_version": cv2.__version__,
                })

        import shutil
        shutil.rmtree(batch_dir, ignore_errors=True)

    return results

def generate_benchmark_artifacts(results: List[Dict[str, Any]]):
    """Generates benchmark CSV, PNG chart, and markdown report."""
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(results)
    csv_file = artifacts_dir / "benchmark-results.csv"
    df.to_csv(csv_file, index=False)
    print(f"Benchmark results CSV saved to {csv_file}")

    # Plot Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    max_count = df["image_count"].max()
    sub_df = df[df["image_count"] == max_count]

    modes = sub_df["mode"].unique()
    colors = {"sequential": "#4C72B0", "thread": "#DD8452", "process": "#55A868"}

    for m in modes:
        m_data = sub_df[sub_df["mode"] == m]
        ax1.plot(m_data["workers"], m_data["total_duration_sec"], marker="o", label=f"Mode: {m}", color=colors.get(m, "black"))
        ax2.plot(m_data["workers"], m_data["throughput_img_per_sec"], marker="s", label=f"Mode: {m}", color=colors.get(m, "black"))

    ax1.set_title(f"Total Duration vs Workers ({max_count} Images)")
    ax1.set_xlabel("Worker Count")
    ax1.set_ylabel("Total Duration (seconds)")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend()

    ax2.set_title(f"Throughput vs Workers ({max_count} Images)")
    ax2.set_xlabel("Worker Count")
    ax2.set_ylabel("Throughput (Images / sec)")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend()

    fig.tight_layout()
    chart_file = artifacts_dir / "benchmark-chart.png"
    fig.savefig(chart_file, dpi=150)
    plt.close(fig)
    print(f"Benchmark chart saved to {chart_file}")

    # Write Markdown Report
    report_file = artifacts_dir / "BENCHMARK_REPORT.md"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("# Donut Detection Benchmark & Performance Report\n\n")
        f.write("## System Information\n")
        f.write(f"- **CPU Count**: {os.cpu_count()}\n")
        f.write(f"- **Python Version**: {platform.python_version()}\n")
        f.write(f"- **OpenCV Version**: {cv2.__version__}\n")
        f.write(f"- **Platform**: {platform.platform()}\n\n")

        f.write("## Benchmark Results Summary\n\n")
        f.write("```\n")
        f.write(df.to_string(index=False))
        f.write("\n```\n\n")

        f.write("## Architectural & Concurrency Analysis\n\n")
        f.write("### 1. Process-Serialization Overhead\n")
        f.write("When using `ProcessPoolExecutor` on Windows, Python spawns new child processes using the `spawn` start method. ")
        f.write("Passing large raw NumPy image arrays across process boundaries incurs significant IPC (Inter-Process Communication) pickle serialization overhead. ")
        f.write("To eliminate this overhead, our pipeline passes lightweight `image_path` string identifiers to process workers, allowing each worker to decode images directly into local memory via OpenCV.\n\n")

        f.write("### 2. OpenCV Internal Multi-threading vs. Python Workers\n")
        f.write("OpenCV internally optimizes low-level C++ algorithms (such as CLAHE, Gaussian blur, distance transform, and Watershed) using internal thread pools (e.g. OpenMP, TBB). ")
        f.write("When running multiple Python worker processes concurrently, over-subscribing CPU logical cores with both Python workers and OpenCV C++ internal threads can lead to thread context-switching contention. ")
        f.write("Optimal scaling is achieved when worker process count matches physical CPU core count.\n\n")

        f.write("### 3. GIL (Global Interpreter Lock) Dynamics\n")
        f.write("`ThreadPoolExecutor` releases the GIL during heavy underlying C++ OpenCV calls (`cv2.inRange`, `cv2.findContours`, `cv2.distanceTransform`). ")
        f.write("However, Python-level contour loop iterations and pandas DataFrame operations remain bound by the GIL. `ProcessPoolExecutor` provides complete GIL bypass and maximum throughput on multi-core hardware.\n")

    print(f"Benchmark report written to {report_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Donut Detection Benchmark Runner")
    parser.add_argument("--input", default="data/synthetic", help="Input directory containing test images")
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4, 8], help="Worker counts to benchmark")
    parser.add_argument("--counts", nargs="+", type=int, default=[1, 10, 50, 100], help="Image counts to benchmark")
    args = parser.parse_args()

    print("Running performance benchmark suite...")
    results = run_benchmarks(args.input, args.workers, args.counts)
    generate_benchmark_artifacts(results)
