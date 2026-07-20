import json
from pathlib import Path
import pytest
from donut_detection.config import load_config
from donut_detection.pipeline import run_pipeline
from donut_detection.synthetic import generate_synthetic_dataset

def test_synthetic_measurement_accuracy_against_ground_truth(tmp_path):
    synth_dir = tmp_path / "synthetic"
    out_dir = tmp_path / "output"

    generate_synthetic_dataset(str(synth_dir), count=5, seed=42)

    cfg = load_config("config/default.yaml")
    results = run_pipeline(str(synth_dir), str(out_dir), cfg, execution_mode="sequential")

    meta_dir = synth_dir / "metadata"
    meta_files = sorted(list(meta_dir.glob("*.json")))

    assert len(results) > 0
    assert len(meta_files) == 5

    # Check accuracy for first image
    with open(meta_files[0], "r", encoding="utf-8") as f:
        meta0 = json.load(f)

    img0_results = [r for r in results if r["image_name"] == meta0["image_name"]]
    expected_objs = [o for o in meta0["objects"] if not o["is_distractor"]]

    # Validate object count
    assert len(img0_results) >= len(expected_objs)

    # Validate outer and hole diameter accuracy within ~10% or 10px tolerance for synthetic shapes
    for exp_obj in expected_objs:
        if exp_obj["has_hole"]:
            # Find matching measured donut by center distance
            matches = [
                r for r in img0_results
                if abs(r["center_x"] - exp_obj["center_x"]) < 30 and abs(r["center_y"] - exp_obj["center_y"]) < 30
            ]
            if matches:
                m = matches[0]
                assert abs(m["outer_diameter_px"] - exp_obj["outer_diameter_px"]) < 12.0
                assert abs(m["hole_diameter_px"] - exp_obj["hole_diameter_px"]) < 10.0
