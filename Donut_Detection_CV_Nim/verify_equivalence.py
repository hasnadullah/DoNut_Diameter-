# verify_equivalence.py

"""
Verify that sequential and parallel pipelines produce
identical measurement results.
"""

from pathlib import Path
import pandas as pd
from time import perf_counter

from src.pipeline import run_sequential, run_parallel


SEQUENTIAL_OUTPUT = Path("data/results/measurements_sequential.csv")
PARALLEL_OUTPUT = Path("data/results/measurements_parallel.csv")


def compare_results():

    if not SEQUENTIAL_OUTPUT.exists():
        raise FileNotFoundError(SEQUENTIAL_OUTPUT)

    if not PARALLEL_OUTPUT.exists():
        raise FileNotFoundError(PARALLEL_OUTPUT)

    seq = pd.read_csv(SEQUENTIAL_OUTPUT)
    par = pd.read_csv(PARALLEL_OUTPUT)

    seq = seq.sort_values(
        ["image_name", "donut_id"]
    ).reset_index(drop=True)

    par = par.sort_values(
        ["image_name", "donut_id"]
    ).reset_index(drop=True)

    if seq.equals(par):
        print("\nSUCCESS")
        print("Sequential and Parallel outputs are identical.")
        return True

    print("\nFAILED")
    print("Outputs are different.")

    diff = seq.compare(par)

    print(diff)

    return False


def benchmark():

    print("=" * 60)
    print("Running Sequential Pipeline")
    print("=" * 60)

    start = perf_counter()

    run_sequential()

    sequential_time = perf_counter() - start

    Path("data/results/measurements.csv").rename(
        SEQUENTIAL_OUTPUT
    )

    print(f"Sequential Time : {sequential_time:.3f} sec")

    print()

    print("=" * 60)
    print("Running Parallel Pipeline")
    print("=" * 60)

    start = perf_counter()

    run_parallel()

    parallel_time = perf_counter() - start

    Path("data/results/measurements.csv").rename(
        PARALLEL_OUTPUT
    )

    print(f"Parallel Time : {parallel_time:.3f} sec")

    print()

    compare_results()

    print()

    print("=" * 60)

    if parallel_time > 0:

        print(
            f"Speedup : {sequential_time / parallel_time:.2f}x"
        )

    print("=" * 60)


if __name__ == "__main__":
    benchmark()