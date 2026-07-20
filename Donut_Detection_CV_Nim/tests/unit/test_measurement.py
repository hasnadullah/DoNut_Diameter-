import cv2
import numpy as np
import pytest
from donut_detection.config import QualityControlConfig
from donut_detection.contours import extract_donut_contour_groups
from donut_detection.measurement import measure_donut_group, equivalent_diameter, fit_ellipse_axes
from donut_detection.config import SegmentationConfig

def test_equivalent_diameter():
    # Circle with radius 10 -> area = pi * 10^2 = 314.159
    area = np.pi * 100.0
    eq_dia = equivalent_diameter(area)
    assert abs(eq_dia - 20.0) < 1e-4

def test_fit_ellipse_axes():
    # Generate points on an ellipse with semi-axes 30 and 15
    t = np.linspace(0, 2 * np.pi, 20)
    x = (30 * np.cos(t) + 50).astype(np.int32)
    y = (15 * np.sin(t) + 50).astype(np.int32)
    cnt = np.column_stack([x, y])[:, None, :]

    major, minor = fit_ellipse_axes(cnt)
    assert major is not None and minor is not None
    assert abs(major - 60.0) < 5.0
    assert abs(minor - 30.0) < 5.0

def test_measurement_with_calibration():
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask, (100, 100), 40, 255, -1)
    cv2.circle(mask, (100, 100), 15, 0, -1)

    seg_cfg = SegmentationConfig(min_object_area=500, min_hole_area=30)
    qc_cfg = QualityControlConfig()

    groups = extract_donut_contour_groups(mask, seg_cfg, qc_cfg)
    assert len(groups) == 1

    res = measure_donut_group(
        group=groups[0],
        donut_id=1,
        image_name="calib_test",
        orig_x_offset=0,
        orig_y_offset=0,
        qc_config=qc_cfg,
        pixels_per_mm=10.0  # 10 px = 1 mm
    )

    assert "outer_diameter_mm" in res
    assert "hole_diameter_mm" in res
    assert abs(res["outer_diameter_mm"] - (res["outer_diameter_px"] / 10.0)) < 1e-2
