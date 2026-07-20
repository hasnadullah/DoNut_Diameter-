import cv2
import numpy as np
from donut_detection.refinement import remove_small_objects_preserve_holes, separate_touching_blobs

def test_remove_small_objects_preserves_inner_holes():
    # Create mask with outer circle (r=40) and inner hole (r=15)
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask, (100, 100), 40, 255, -1)
    cv2.circle(mask, (100, 100), 15, 0, -1)

    # Add a small noise blob
    cv2.circle(mask, (20, 20), 5, 255, -1)

    clean = remove_small_objects_preserve_holes(mask, min_area=500, min_hole_area=50)

    # Small noise blob removed
    assert clean[20, 20] == 0
    # Donut outer ring preserved
    assert clean[100, 130] == 255
    # Donut inner hole preserved as 0
    assert clean[100, 100] == 0

def test_separate_touching_blobs():
    mask = np.zeros((200, 300), dtype=np.uint8)
    # Two overlapping circles
    cv2.circle(mask, (100, 100), 40, 255, -1)
    cv2.circle(mask, (150, 100), 40, 255, -1)

    separated = separate_touching_blobs(mask, dist_ratio=0.4)
    assert separated is not None
    assert np.count_nonzero(separated) > 0
