import pytest
from pathlib import Path
from donut_detection.config import load_config
from donut_detection.pipeline import run_pipeline, process_single_image

def test_missing_input_directory_raises_error(tmp_path):
    missing_dir = str(tmp_path / "non_existent_dir")
    cfg = load_config("config/default.yaml")

    with pytest.raises(FileNotFoundError, match="Input directory does not exist"):
        run_pipeline(missing_dir, str(tmp_path / "out"), cfg)

def test_empty_input_directory_returns_empty(tmp_path):
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    out_dir = tmp_path / "out"

    cfg = load_config("config/default.yaml")
    results = run_pipeline(str(empty_dir), str(out_dir), cfg)

    assert results == []
    assert (out_dir / "measurements.csv").exists()

def test_corrupted_image_input(tmp_path):
    corrupted_file = tmp_path / "corrupted.jpg"
    with open(corrupted_file, "wb") as f:
        f.write(b"NOT_AN_IMAGE_HEADER_DATA")

    cfg = load_config("config/default.yaml")

    with pytest.raises(ValueError, match="Failed to read image or image is empty"):
        process_single_image(corrupted_file, cfg)
