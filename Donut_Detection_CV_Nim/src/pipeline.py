# Legacy src/pipeline.py facade delegating to donut_detection package
from pathlib import Path
from donut_detection.config import load_config
from donut_detection.pipeline import run_pipeline, process_single_image

def run_sequential():
    cfg = load_config("config/default.yaml", overrides={"execution_mode": "sequential"})
    return run_pipeline(cfg.input_dir, cfg.output_dir, cfg, execution_mode="sequential")

def run_parallel(stage_a_workers=None, stage_b_workers=None, log_path=None):
    workers = stage_a_workers or 4
    cfg = load_config("config/default.yaml", overrides={"execution_mode": "process", "workers": workers})
    return run_pipeline(cfg.input_dir, cfg.output_dir, cfg, execution_mode="process", workers=workers)