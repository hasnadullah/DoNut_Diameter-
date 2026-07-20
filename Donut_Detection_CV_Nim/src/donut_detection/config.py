"""Configuration loading and typed validation module."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
import yaml

@dataclass
class ROIConfig:
    y_min_ratio: float = 0.03
    y_max_ratio: float = 0.82
    x_min_ratio: float = 0.08
    x_max_ratio: float = 0.98

    def validate(self):
        if not (0.0 <= self.y_min_ratio < self.y_max_ratio <= 1.0):
            raise ValueError(f"Invalid Y ROI ratios: [{self.y_min_ratio}, {self.y_max_ratio}]")
        if not (0.0 <= self.x_min_ratio < self.x_max_ratio <= 1.0):
            raise ValueError(f"Invalid X ROI ratios: [{self.x_min_ratio}, {self.x_max_ratio}]")

@dataclass
class PreprocessingConfig:
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: List[int] = field(default_factory=lambda: [8, 8])
    hsv_lower: List[int] = field(default_factory=lambda: [10, 10, 90])
    hsv_upper: List[int] = field(default_factory=lambda: [45, 130, 255])

    def validate(self):
        if self.clahe_clip_limit <= 0:
            raise ValueError(f"clahe_clip_limit must be > 0, got {self.clahe_clip_limit}")
        if len(self.hsv_lower) != 3 or len(self.hsv_upper) != 3:
            raise ValueError("hsv_lower and hsv_upper must contain 3 elements [H, S, V]")

@dataclass
class MorphologyConfig:
    kernel_size: int = 5
    open_iterations: int = 1
    close_iterations: int = 2

    def validate(self):
        if self.kernel_size < 1 or self.kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be positive odd integer, got {self.kernel_size}")

@dataclass
class SegmentationConfig:
    min_object_area: float = 1000.0
    max_object_area: Optional[float] = None
    min_hole_area: float = 50.0
    watershed_dist_ratio: float = 0.45
    reject_border_touch: bool = False

    def validate(self):
        if self.min_object_area < 0:
            raise ValueError(f"min_object_area must be >= 0, got {self.min_object_area}")
        if self.watershed_dist_ratio <= 0.0 or self.watershed_dist_ratio >= 1.0:
            raise ValueError(f"watershed_dist_ratio must be in (0, 1), got {self.watershed_dist_ratio}")

@dataclass
class QualityControlConfig:
    min_circularity: float = 0.45
    min_solidity: float = 0.70
    aspect_ratio_min: float = 0.60
    aspect_ratio_max: float = 1.40
    require_hole: bool = False

    def validate(self):
        if not (0.0 <= self.min_circularity <= 1.0):
            raise ValueError(f"min_circularity must be in [0, 1], got {self.min_circularity}")
        if not (0.0 <= self.min_solidity <= 1.0):
            raise ValueError(f"min_solidity must be in [0, 1], got {self.min_solidity}")

@dataclass
class ExecutionConfig:
    mode: str = "sequential"
    workers: int = 4

    def validate(self):
        valid_modes = {"sequential", "thread", "process"}
        if self.mode not in valid_modes:
            raise ValueError(f"Execution mode must be one of {valid_modes}, got '{self.mode}'")
        if self.workers < 1:
            raise ValueError(f"Workers must be >= 1, got {self.workers}")

@dataclass
class PipelineConfig:
    roi: ROIConfig = field(default_factory=ROIConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    morphology: MorphologyConfig = field(default_factory=MorphologyConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    quality_control: QualityControlConfig = field(default_factory=QualityControlConfig)
    pixels_per_mm: Optional[float] = None
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    input_dir: str = "data/input"
    output_dir: str = "data/results"

    def validate(self):
        self.roi.validate()
        self.preprocessing.validate()
        self.morphology.validate()
        self.segmentation.validate()
        self.quality_control.validate()
        self.execution.validate()
        if self.pixels_per_mm is not None and self.pixels_per_mm <= 0:
            raise ValueError(f"pixels_per_mm must be > 0 if specified, got {self.pixels_per_mm}")

def load_config(config_path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> PipelineConfig:
    """Loads configuration from a YAML file with optional overrides."""
    data = {}
    if config_path and Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

    roi_data = data.get("roi", {})
    prep_data = data.get("preprocessing", {})
    morph_data = data.get("morphology", {})
    seg_data = data.get("segmentation", {})
    qc_data = data.get("quality_control", {})
    calib_data = data.get("calibration", {})
    exec_data = data.get("execution", {})
    paths_data = data.get("paths", {})

    cfg = PipelineConfig(
        roi=ROIConfig(**roi_data),
        preprocessing=PreprocessingConfig(**prep_data),
        morphology=MorphologyConfig(**morph_data),
        segmentation=SegmentationConfig(**seg_data),
        quality_control=QualityControlConfig(**qc_data),
        pixels_per_mm=calib_data.get("pixels_per_mm", None),
        execution=ExecutionConfig(**exec_data),
        input_dir=paths_data.get("input_dir", "data/input"),
        output_dir=paths_data.get("output_dir", "data/results"),
    )

    if overrides:
        if "execution_mode" in overrides and overrides["execution_mode"]:
            cfg.execution.mode = overrides["execution_mode"]
        if "workers" in overrides and overrides["workers"] is not None:
            cfg.execution.workers = overrides["workers"]
        if "input_dir" in overrides and overrides["input_dir"]:
            cfg.input_dir = overrides["input_dir"]
        if "output_dir" in overrides and overrides["output_dir"]:
            cfg.output_dir = overrides["output_dir"]

    cfg.validate()
    return cfg
