# Legacy src/mask_generator.py facade
import cv2
import numpy as np
from donut_detection.refinement import remove_small_objects_preserve_holes
from donut_detection.contours import extract_donut_contour_groups
from donut_detection.config import SegmentationConfig, QualityControlConfig

def generate_mask(image):
    h, w = image.shape[:2]
    crop = image[int(0.03*h):int(0.82*h), int(0.08*w):int(0.98*w)]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lower = np.array([10, 10, 90])
    upper = np.array([45, 130, 255])
    raw_mask = cv2.inRange(hsv, lower, upper)
    return remove_small_objects_preserve_holes(raw_mask)

def extract_donuts(mask):
    groups = extract_donut_contour_groups(mask, SegmentationConfig(min_object_area=500), QualityControlConfig())
    return [g.outer_contour for g in groups]

def contour_mask(shape, contour):
    groups = extract_donut_contour_groups(contour_mask_from_cnt(shape, contour), SegmentationConfig(min_object_area=10), QualityControlConfig())
    if groups:
        return groups[0].single_mask_with_hole
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    return mask

def contour_mask_from_cnt(shape, contour):
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    return mask