# src/benchmark.py

import os
import json
from time import perf_counter

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.pipeline import run_sequential, run_parallel
from src.config import CSV_FILE

# Worker configs to sweep for the scaling study (Section 4.3).
# Adjust the upper end down if the machine has fewer cores than 8.
CONFIGS = [(1, 1), (2, 1), (2, 2), (4, 2), (4, 4), (8, 4)]

RESULTS_DIR = "data/results"
BENCH_DIR = "benchmarks"


class Benchmark:

    def __init__(self):
        self.seq_time = 0.0
        self.configs_results = []  # list of (a_workers, b_workers, runtime, speedup)

    def run(self):
        os.makedirs(BENCH_DIR, exist_ok=True)
        os.makedirs(RESULTS_DIR, exist_ok=True)

        print("=" * 60)
        print("Running Sequential Baseline")
        print("=" * 60)

        start = perf_counter()
        run_sequential()
        self.seq_time = perf_counter() - start

        seq = pd.read_csv(CSV_FILE)
        seq.to_csv(f"{RESULTS_DIR}/measurements_sequential.csv", index=False)

        print(f"Sequential : {self.seq_time:.3f} sec")
        print(f"System logical CPU count : {os.cpu_count()}")
        print()

        last_log_path = None

        for a_workers, b_workers in CONFIGS:
            print("=" * 60)
            print(f"Running Parallel  (Stage A={a_workers}, Stage B={b_workers})")
            print("=" * 60)

            log_path = f"{BENCH_DIR}/timeline_log_a{a_workers}_b{b_workers}.jsonl"

            start = perf_counter()
            run_parallel(
                stage_a_workers=a_workers,
                stage_b_workers=b_workers,
                log_path=log_path,
            )
            par_time = perf_counter() - start

            par = pd.read_csv(CSV_FILE)
            par.to_csv(f"{RESULTS_DIR}/measurements_parallel.csv", index=False)

            speedup = self.seq_time / par_time if par_time > 0 else 0.0
            print(f"Runtime : {par_time:.3f}s | Speedup : {speedup:.2f}x")
            print()

            self.configs_results.append((a_workers, b_workers, par_time, speedup))
            last_log_path = log_path

            # Equivalence check against the sequential baseline for this config
            self.compare(a_workers, b_workers)
            print()

        self._print_summary()
        self._plot_scaling()
        self._plot_overlap_timeline(last_log_path)
        self._write_summary_file()

    def compare(self, a_workers, b_workers):
        seq = pd.read_csv(f"{RESULTS_DIR}/measurements_sequential.csv")
        par = pd.read_csv(f"{RESULTS_DIR}/measurements_parallel.csv")

        seq = seq.sort_values(["image_name", "donut_id"]).reset_index(drop=True)
        par = par.sort_values(["image_name", "donut_id"]).reset_index(drop=True)

        if seq.equals(par):
            print(f"  [Equivalence] PASS -- (A={a_workers},B={b_workers}) matches sequential exactly.")
        else:
            print(f"  [Equivalence] FAIL -- (A={a_workers},B={b_workers}) differs from sequential:")
            print(seq.compare(par))

    def _print_summary(self):
        print("=" * 60)
        print("Benchmark Summary")
        print("=" * 60)
        print(f"{'Config (A,B)':<15} | {'Runtime (s)':<12} | Speedup")
        print("-" * 45)
        for a, b, rt, sp in self.configs_results:
            print(f"({a},{b})".ljust(16) + f"| {rt:<12.3f} | {sp:.2f}x")

        best = max(self.configs_results, key=lambda r: r[3])
        print(f"\nBest Config: (A={best[0]}, B={best[1]}) -- "
              f"{best[2]:.3f}s, {best[3]:.2f}x speedup")

    def _plot_scaling(self):
        labels = [f"({a},{b})" for a, b, _, _ in self.configs_results]
        runtimes = [rt for _, _, rt, _ in self.configs_results]
        speedups = [sp for _, _, _, sp in self.configs_results]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        ax1.bar(labels, runtimes, color="#4C72B0")
        ax1.set_title("Parallel Runtime vs. Worker Config")
        ax1.set_xlabel("(Stage-A workers, Stage-B workers)")
        ax1.set_ylabel("Runtime (s)")
        ax1.tick_params(axis="x", rotation=30)

        ax2.plot(labels, speedups, marker="o", color="#DD8452")
        ax2.axhline(1.0, color="gray", linestyle="--", linewidth=1)
        ax2.set_title("Speedup vs. Worker Config")
        ax2.set_xlabel("(Stage-A workers, Stage-B workers)")
        ax2.set_ylabel("Speedup (sequential / parallel)")
        ax2.tick_params(axis="x", rotation=30)

        fig.tight_layout()
        fig.savefig(f"{BENCH_DIR}/scaling_plot.png", dpi=150)
        plt.close(fig)
        print(f"\nScaling plot saved to {BENCH_DIR}/scaling_plot.png")

    def _plot_overlap_timeline(self, log_path):
        """Gantt-style plot proving Stage A and Stage B overlap in time --
        this is the mandatory evidence for Section 2.1."""
        if not log_path or not os.path.exists(log_path):
            print(f"[benchmark] no timeline log at {log_path}, skipping overlap plot")
            return

        events = []
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    events.append(json.loads(line))

        if not events:
            print("[benchmark] timeline log empty, skipping overlap plot")
            return

        t0 = min(e["start_ts"] for e in events)
        stage_colors = {"Stage_A": "#4C72B0", "Stage_B": "#DD8452"}
        workers = sorted(set(e["worker_id"] for e in events))
        worker_y = {w: i for i, w in enumerate(workers)}

        fig, ax = plt.subplots(figsize=(12, max(4, len(workers) * 0.4)))
        for e in events:
            y = worker_y[e["worker_id"]]
            start = e["start_ts"] - t0
            duration = max(e["end_ts"] - e["start_ts"], 0.001)
            ax.barh(y, duration, left=start, height=0.6,
                    color=stage_colors.get(e["stage"], "gray"),
                    edgecolor="black", linewidth=0.3)

        ax.set_yticks(list(worker_y.values()))
        ax.set_yticklabels(list(worker_y.keys()))
        ax.set_xlabel("Wall-clock time (s, relative to run start)")
        ax.set_title("Stage A / Stage B Overlap Timeline (proof of concurrent execution)")

        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in stage_colors.values()]
        ax.legend(handles, stage_colors.keys(), loc="upper right")

        fig.tight_layout()
        fig.savefig(f"{BENCH_DIR}/overlap_timeline.png", dpi=150)
        plt.close(fig)
        print(f"Gantt overlap chart saved to {BENCH_DIR}/overlap_timeline.png")

    def _write_summary_file(self):
        with open(f"{BENCH_DIR}/benchmark_summary.txt", "w", encoding="utf-8") as f:
            f.write(f"Sequential baseline: {self.seq_time:.3f}s\n")
            f.write(f"CPU count: {os.cpu_count()}\n\n")
            f.write(f"{'Config (A,B)':<15} | {'Runtime (s)':<12} | Speedup\n")
            for a, b, rt, sp in self.configs_results:
                f.write(f"({a},{b})".ljust(16) + f"| {rt:<12.3f} | {sp:.2f}x\n")
            best = max(self.configs_results, key=lambda r: r[3])
            f.write(f"\nBest Config: (A={best[0]}, B={best[1]}) -- "
                    f"{best[2]:.3f}s, {best[3]:.2f}x speedup\n")
        print(f"Summary written to {BENCH_DIR}/benchmark_summary.txt")


def main():
    Benchmark().run()


if __name__ == "__main__":
    main()