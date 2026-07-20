import pytest
import numpy as np
from donut_detection.config import ROIConfig
from donut_detection.roi import extract_roi, restore_contour

@pytest.mark.parametrize("width,height", [
    (640, 480),
    (1024, 768),
    (2048, 1536)
])
def test_roi_extraction_resolutions(width, height):
    dummy_img = np.zeros((height, width, 3), dtype=np.uint8)
    config = ROIConfig(y_min_ratio=0.1, y_max_ratio=0.8, x_min_ratio=0.15, x_max_ratio=0.85)

    res = extract_roi(dummy_img, config)

    assert res.orig_width == width
    assert res.orig_height == height
    assert res.y_offset == int(0.1 * height)
    assert res.x_offset == int(0.15 * width)
    assert res.cropped_image.shape[0] == int(0.8 * height) - int(0.1 * height)
    assert res.cropped_image.shape[1] == int(0.85 * width) - int(0.15 * width)

def test_contour_coordinate_restoration():
    cnt = np.array([[[10, 20]], [[30, 40]]], dtype=np.int32)
    x_off, y_off = 50, 100
    restored = restore_contour(cnt, x_off, y_off)

    assert restored[0, 0, 0] == 60
    assert restored[0, 0, 1] == 120
    assert restored[1, 0, 0] == 80
    assert restored[1, 0, 1] == 140
