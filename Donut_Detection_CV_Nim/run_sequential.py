# run_sequential.py
from donut_detection.config import load_config
from donut_detection.pipeline import run_pipeline

if __name__ == "__main__":
    cfg = load_config("config/default.yaml", overrides={"execution_mode": "sequential"})
    print("=" * 60)
    print("DONUT INSPECTION - SEQUENTIAL PIPELINE")
    print("=" * 60)
    results = run_pipeline(cfg.input_dir, cfg.output_dir, cfg, execution_mode="sequential")
    print(f"Finished. Total objects measured: {len(results)}")