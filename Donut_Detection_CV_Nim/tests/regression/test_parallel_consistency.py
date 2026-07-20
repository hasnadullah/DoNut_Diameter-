import os
from pathlib import Path
import pytest
import pandas as pd
from donut_detection.config import load_config
from donut_detection.pipeline import run_pipeline
from donut_detection.synthetic import generate_synthetic_dataset

@pytest.fixture(scope="module")
def synthetic_data_dir(tmp_path_factory):
    tmp_dir = tmp_path_factory.mktemp("parallel_test_data")
    generate_synthetic_dataset(str(tmp_dir), count=5, seed=123)
    return str(tmp_dir)

def test_parallel_consistency_sequential_vs_thread_vs_process(synthetic_data_dir, tmp_path):
    cfg = load_config("config/default.yaml")

    out_seq = tmp_path / "seq"
    out_thr = tmp_path / "thread"
    out_prc = tmp_path / "process"

    res_seq = run_pipeline(synthetic_data_dir, str(out_seq), cfg, execution_mode="sequential", workers=1)
    res_thr = run_pipeline(synthetic_data_dir, str(out_thr), cfg, execution_mode="thread", workers=2)
    res_prc = run_pipeline(synthetic_data_dir, str(out_prc), cfg, execution_mode="process", workers=2)

    df_seq = pd.read_csv(out_seq / "measurements.csv")
    df_thr = pd.read_csv(out_thr / "measurements.csv")
    df_prc = pd.read_csv(out_prc / "measurements.csv")

    assert len(df_seq) > 0
    assert len(df_seq) == len(df_thr) == len(df_prc)

    # Check complete equivalence across columns
    pd.testing.assert_frame_equal(df_seq, df_thr, check_exact=False, rtol=1e-3)
    pd.testing.assert_frame_equal(df_seq, df_prc, check_exact=False, rtol=1e-3)
