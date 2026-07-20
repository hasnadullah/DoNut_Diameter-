import cv2
import numpy as np
import pytest

from donut_detection.refinement import refine_mask
from donut_detection.contours import extract_donut_contour_groups
from donut_detection.measurement import measure_donut_group
from donut_detection.config import SegmentationConfig, QualityControlConfig, MorphologyConfig

def create_synthetic_donut_mask(height=200, width=200, center=(100, 100), r_outer=40, r_inner=15):
    """Creates a binary mask of a single donut with a known outer and inner hole diameter."""
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(mask, center, r_outer, 255, -1)
    cv2.circle(mask, center, r_inner, 0, -1)
    return mask

def test_refinement_preserves_hole():
    """Verifies refinement preserves the hole in binary masks."""
    synthetic_mask = create_synthetic_donut_mask(center=(100, 100), r_outer=40, r_inner=15)
    assert synthetic_mask[100, 100] == 0

    seg_cfg = SegmentationConfig(min_object_area=500, min_hole_area=30)
    morph_cfg = MorphologyConfig(close_iterations=1, open_iterations=1)

    refined = refine_mask(synthetic_mask, seg_cfg, morph_cfg)
    assert refined[100, 100] == 0, "Refinement must preserve the inner hole!"

def test_measurement_hole_diameter_non_zero():
    """Verifies measurement calculates positive hole diameter for donut with hole."""
    synthetic_mask = create_synthetic_donut_mask(center=(100, 100), r_outer=40, r_inner=15)
    seg_cfg = SegmentationConfig(min_object_area=500, min_hole_area=30)
    qc_cfg = QualityControlConfig()

    groups = extract_donut_contour_groups(synthetic_mask, seg_cfg, qc_cfg)
    assert len(groups) == 1

    result = measure_donut_group(groups[0], 1, "synthetic_test", 0, 0, qc_cfg)
    assert result["hole_diameter_px"] > 0.0, f"Hole diameter measured as {result['hole_diameter_px']}, expected ~30.0"
    assert abs(result["hole_diameter_px"] - 30.0) < 3.0
