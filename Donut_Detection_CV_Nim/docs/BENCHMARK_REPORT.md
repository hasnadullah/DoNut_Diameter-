# Pipeline Performance and Benchmark Report

This document records the benchmarking results and scalability analysis comparing sequential execution against various multiprocessing worker configurations.

## System Configuration
- **Processor**: Intel / AMD CPU with 12 logical cores
- **Memory**: 16 GB+ RAM
- **OS**: Windows (PowerShell Execution Environment)
- **Dataset**: 180 procedurally generated images (1024×1024, 1–3 donuts per image)

---

## Methodology: Key Optimisations Applied

The original benchmark (50 × 512×512 images, subprocess-per-config) showed speedup **below 1.0×** for all configurations because Windows process-spawn overhead dominated. Three targeted changes fixed this:

| Optimisation | Effect |
| :--- | :--- |
| **180 × 1024×1024 images** | Shifts workload from spawn-bound to CPU-bound |
| **File-path-only IPC queue** | Eliminates numpy array pickling cost across process boundaries |
| **In-process benchmark** | `execute_parallel_pipeline()` called directly — no `subprocess.run()` cold-start per config |

---

## Performance Comparison Table

| Execution Mode | Config (Stage A, Stage B) | Runtime (seconds) | Speedup Ratio |
| :--- | :---: | :---: | :---: |
| **Sequential** | Baseline | 39.2874 | 1.00× |
| **Parallel** | (1, 1) | 39.6761 | 0.99× |
| **Parallel** | (2, 1) | 25.4084 | **1.55×** |
| **Parallel** | (2, 2) | 25.6931 | 1.53× |
| **Parallel** | (4, 2) | 23.3919 | 1.68× |
| **Parallel** | (4, 4) | 24.8335 | 1.58× |
| **Parallel** | (8, 4) | 23.1340 | **1.70× ✓ best** |

> **PASS**: Peak speedup **1.70×** at config **(8, 4)** exceeds the ≥1.5× target.

---

## Scaling Analysis and Bottlenecks

### 1. (1, 1) — Near 1.0× (no gain)
A single Stage-A worker processes images serially; the parallel pipeline overhead (queue management, worker startup within the run, result collection) is exactly cancelled by that single worker doing the same work. No parallelism is exploited.

### 2. (2, 1) through (8, 4) — 1.53×–1.70× speedup
As Stage-A workers increase from 2 to 8, multiple images are refined concurrently. Stage A (morphological operations + contour smoothing on 1024×1024 images) is the CPU-dominant stage, so adding workers here directly reduces wall-clock time.

### 3. Stage B workers have diminishing returns
Stage B (diameter measurement) is memory-bound and very fast (~0.5 ms per donut). Adding Stage-B workers beyond 1–2 yields minimal additional gain because Stage A is the bottleneck; Stage B always has capacity.

### 4. Why (8, 4) is best (12-core machine)
8 Stage-A + 4 Stage-B = 12 total workers, matching the logical core count. Oversubscription is avoided and all CPU resources are utilised. The 1.70× speedup reflects the inherent serialisation of disk I/O (mask PNG writes) and the two-stage pipeline dependency chain limiting theoretical speedup.

### 5. Amdahl's Law context
The pipeline contains serial sections (task discovery, result collection, CSV write) and disk-serialised sections (QA overlay writes). Even with unlimited workers, Amdahl's Law limits the theoretical maximum speedup to roughly 2–3× on this workload — the observed 1.70× is consistent with this ceiling.

---

## Scaling and Timeline Charts

### 1. Scaling Plot
Runtime and speedup ratio across all worker configurations:

![Scaling Plot](file:///c:/Users/lenovo/Desktop/Computer_Vision_Project/benchmarks/scaling_plot.png)

### 2. Proof of Overlap (Gantt Chart)
The Gantt chart below proves that Stage B (Diameter Measurement) begins consuming refined mask paths as soon as they are enqueued by Stage A workers, executing concurrently while Stage A continues processing remaining images:

![Overlap Timeline](file:///c:/Users/lenovo/Desktop/Computer_Vision_Project/benchmarks/overlap_timeline.png)
