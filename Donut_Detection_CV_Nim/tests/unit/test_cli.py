import sys
import pytest
from donut_detection.cli import main
from donut_detection.synthetic import generate_synthetic_dataset

def test_cli_execution_sequential(tmp_path, monkeypatch):
    synth_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    generate_synthetic_dataset(str(synth_dir), count=2, seed=42)

    test_args = [
        "cli.py",
        "--input", str(synth_dir),
        "--output", str(out_dir),
        "--execution", "sequential",
        "--workers", "1"
    ]
    monkeypatch.setattr(sys, "argv", test_args)
    main()

    assert (out_dir / "measurements.csv").exists()
