import cv2
import numpy as np
import pytest
from donut_detection.config import SegmentationConfig, QualityControlConfig, MorphologyConfig
from donut_detection.refinement import refine_mask
from donut_detection.contours import extract_donut_contour_groups
from donut_detection.measurement import measure_donut_group

def create_synthetic_donut_mask(height=200, width=200, center=(100, 100), r_outer=40, r_inner=15):
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(mask, center, r_outer, 255, -1)
    cv2.circle(mask, center, r_inner, 0, -1)
    return mask

def test_hole_erasure_fix_refinement():
    synthetic_mask = create_synthetic_donut_mask(center=(100, 100), r_outer=40, r_inner=15)
    seg_cfg = SegmentationConfig(min_object_area=500, min_hole_area=30)
    morph_cfg = MorphologyConfig(close_iterations=1, open_iterations=1)

    refined = refine_mask(synthetic_mask, seg_cfg, morph_cfg)

    # Assert that inner hole is preserved in the refined binary mask
    assert refined[100, 100] == 0, "Refinement must not erase the inner hole!"

def test_hole_erasure_fix_measurement():
    synthetic_mask = create_synthetic_donut_mask(center=(100, 100), r_outer=40, r_inner=15)
    seg_cfg = SegmentationConfig(min_object_area=500, min_hole_area=30)
    qc_cfg = QualityControlConfig()

    groups = extract_donut_contour_groups(synthetic_mask, seg_cfg, qc_cfg)
    assert len(groups) == 1

    res = measure_donut_group(groups[0], 1, "test_fix", 0, 0, qc_cfg)

    # Hole diameter must be non-zero and close to 30.0 px (2 * r_inner)
    assert res["hole_diameter_px"] > 0.0, "Hole diameter must be greater than zero!"
    assert abs(res["hole_diameter_px"] - 30.0) < 3.0
