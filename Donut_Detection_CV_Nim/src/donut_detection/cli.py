"""Command-Line Interface for Donut Detection Pipeline."""

import argparse
import sys
from time import perf_counter
from pathlib import Path

from .config import load_config
from .pipeline import run_pipeline

def main():
    parser = argparse.ArgumentParser(description="Industrial Donut Inspection & Measurement Pipeline")
    parser.add_argument("--input", default=None, help="Input directory containing images")
    parser.add_argument("--output", default=None, help="Output directory for CSV and visual overlays")
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML configuration file")
    parser.add_argument("--execution", choices=["sequential", "thread", "process"], default=None, help="Execution mode")
    parser.add_argument("--workers", type=int, default=None, help="Number of worker processes/threads")

    args = parser.parse_args()

    cfg = load_config(
        config_path=args.config,
        overrides={
            "input_dir": args.input,
            "output_dir": args.output,
            "execution_mode": args.execution,
            "workers": args.workers,
        }
    )

    in_dir = args.input or cfg.input_dir
    out_dir = args.output or cfg.output_dir
    mode = args.execution or cfg.execution.mode
    workers = args.workers or cfg.execution.workers

    print("=" * 60)
    print("DONUT DETECTION PIPELINE")
    print("=" * 60)
    print(f"Input Directory  : {in_dir}")
    print(f"Output Directory : {out_dir}")
    print(f"Execution Mode   : {mode}")
    print(f"Worker Count     : {workers}")
    print("=" * 60)

    start = perf_counter()
    results = run_pipeline(
        input_dir=in_dir,
        output_dir=out_dir,
        config=cfg,
        execution_mode=mode,
        workers=workers
    )
    elapsed = perf_counter() - start

    print()
    print("=" * 60)
    print(f"Processing Complete in {elapsed:.3f} seconds")
    print(f"Total Objects Measured : {len(results)}")
    print(f"Results CSV Saved To   : {Path(out_dir) / 'measurements.csv'}")
    print("=" * 60)

if __name__ == "__main__":
    main()
