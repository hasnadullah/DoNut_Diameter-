import pytest
from donut_detection.config import load_config, PipelineConfig, ROIConfig, ExecutionConfig, QualityControlConfig

def test_default_config_loading():
    cfg = load_config("config/default.yaml")
    assert cfg.execution.mode in ["sequential", "thread", "process"]
    assert cfg.roi.y_min_ratio < cfg.roi.y_max_ratio
    assert cfg.preprocessing.clahe_clip_limit > 0

def test_invalid_roi_config_rejection():
    with pytest.raises(ValueError, match="Invalid Y ROI ratios"):
        cfg = PipelineConfig(roi=ROIConfig(y_min_ratio=0.9, y_max_ratio=0.1))
        cfg.validate()

def test_invalid_execution_config_rejection():
    with pytest.raises(ValueError, match="Execution mode must be one of"):
        cfg = PipelineConfig(execution=ExecutionConfig(mode="invalid_mode"))
        cfg.validate()

def test_invalid_qc_config_rejection():
    with pytest.raises(ValueError, match="min_circularity must be in"):
        cfg = PipelineConfig(quality_control=QualityControlConfig(min_circularity=1.5))
        cfg.validate()
