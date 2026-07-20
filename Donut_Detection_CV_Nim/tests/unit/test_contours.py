import cv2
import numpy as np
import pytest
from donut_detection.config import SegmentationConfig, QualityControlConfig
from donut_detection.contours import extract_donut_contour_groups, is_border_touching

@pytest.fixture
def configs():
    return SegmentationConfig(min_object_area=500, min_hole_area=30), QualityControlConfig()

def test_one_normal_donut(configs):
    seg_cfg, qc_cfg = configs
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask, (100, 100), 40, 255, -1)
    cv2.circle(mask, (100, 100), 15, 0, -1)

    groups = extract_donut_contour_groups(mask, seg_cfg, qc_cfg)
    assert len(groups) == 1
    assert groups[0].hole_contour is not None
    # Verify hole mask retains background
    assert groups[0].single_mask_with_hole[100, 100] == 0

def test_one_solid_circle(configs):
    seg_cfg, qc_cfg = configs
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask, (100, 100), 40, 255, -1)

    groups = extract_donut_contour_groups(mask, seg_cfg, qc_cfg)
    assert len(groups) == 1
    assert groups[0].hole_contour is None

def test_donut_with_small_and_large_hole(configs):
    seg_cfg, qc_cfg = configs

    # Small hole donut
    mask_small = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask_small, (100, 100), 40, 255, -1)
    cv2.circle(mask_small, (100, 100), 7, 0, -1)  # small hole (~153 px area)

    groups_small = extract_donut_contour_groups(mask_small, seg_cfg, qc_cfg)
    assert len(groups_small) == 1
    assert groups_small[0].hole_contour is not None

    # Large hole donut
    mask_large = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask_large, (100, 100), 40, 255, -1)
    cv2.circle(mask_large, (100, 100), 25, 0, -1)  # large hole (~1963 px area)

    groups_large = extract_donut_contour_groups(mask_large, seg_cfg, qc_cfg)
    assert len(groups_large) == 1
    assert groups_large[0].hole_contour is not None

def test_two_separated_donuts(configs):
    seg_cfg, qc_cfg = configs
    mask = np.zeros((200, 400), dtype=np.uint8)
    cv2.circle(mask, (100, 100), 35, 255, -1)
    cv2.circle(mask, (100, 100), 12, 0, -1)

    cv2.circle(mask, (300, 100), 35, 255, -1)
    cv2.circle(mask, (300, 100), 12, 0, -1)

    groups = extract_donut_contour_groups(mask, seg_cfg, qc_cfg)
    assert len(groups) == 2
    assert all(g.hole_contour is not None for g in groups)

def test_noise_inside_donut(configs):
    seg_cfg, qc_cfg = configs
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask, (100, 100), 40, 255, -1)
    cv2.circle(mask, (100, 100), 15, 0, -1)
    # Tiny noise point inside the hole (area = 1 px)
    cv2.circle(mask, (100, 100), 1, 255, -1)

    groups = extract_donut_contour_groups(mask, seg_cfg, qc_cfg)
    assert len(groups) == 1
    # Noise point ignored, primary hole still found
    assert groups[0].hole_contour is not None

def test_object_touching_border(configs):
    seg_cfg, qc_cfg = configs
    seg_cfg.reject_border_touch = True

    mask = np.zeros((200, 200), dtype=np.uint8)
    # Donut touching left boundary
    cv2.circle(mask, (10, 100), 30, 255, -1)

    groups = extract_donut_contour_groups(mask, seg_cfg, qc_cfg)
    assert len(groups) == 0  # rejected because border touching
