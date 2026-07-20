# run_parallel.py
import argparse
from donut_detection.config import load_config
from donut_detection.pipeline import run_pipeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Concurrent Donut Detection Pipeline")
    parser.add_argument("--stage-a-workers", type=int, default=4, help="Worker processes count")
    parser.add_argument("--stage-b-workers", type=int, default=4, help="Worker processes count")
    parser.add_argument("--execution", choices=["thread", "process"], default="process", help="Concurrency mode")
    args = parser.parse_args()

    workers = args.stage_a_workers or args.stage_b_workers or 4
    cfg = load_config("config/default.yaml", overrides={"execution_mode": args.execution, "workers": workers})
    print("=" * 60)
    print(f"DONUT INSPECTION - PARALLEL PIPELINE ({args.execution.upper()}, Workers={workers})")
    print("=" * 60)
    results = run_pipeline(cfg.input_dir, cfg.output_dir, cfg, execution_mode=args.execution, workers=workers)
    print(f"Finished. Total objects measured: {len(results)}")