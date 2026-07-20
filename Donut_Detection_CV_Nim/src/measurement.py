# Legacy src/measurement.py facade
import cv2
import numpy as np
from donut_detection.contours import extract_donut_contour_groups
from donut_detection.measurement import measure_donut_group, equivalent_diameter
from donut_detection.config import SegmentationConfig, QualityControlConfig

def contour_center(contour):
    M = cv2.moments(contour)
    if M["m00"] == 0:
        return 0, 0
    return int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])

def outer_diameter(contour):
    area = cv2.contourArea(contour)
    return round(equivalent_diameter(area), 2)

def hole_diameter(mask):
    groups = extract_donut_contour_groups(mask, SegmentationConfig(min_object_area=10, min_hole_area=10), QualityControlConfig())
    if groups and groups[0].hole_contour is not None:
        return round(equivalent_diameter(cv2.contourArea(groups[0].hole_contour)), 2)
    return 0.0

def measure_donut(single_mask, contour, donut_id, image_name):
    groups = extract_donut_contour_groups(single_mask, SegmentationConfig(min_object_area=10, min_hole_area=10), QualityControlConfig())
    qc_cfg = QualityControlConfig()
    if groups:
        return measure_donut_group(groups[0], donut_id, image_name, 0, 0, qc_cfg)
    cx, cy = contour_center(contour)
    x, y, w, h = cv2.boundingRect(contour)
    return {
        "image_name": image_name,
        "donut_id": donut_id,
        "center_x": cx,
        "center_y": cy,
        "bbox_x": x,
        "bbox_y": y,
        "bbox_width": w,
        "bbox_height": h,
        "outer_diameter_px": outer_diameter(contour),
        "hole_diameter_px": hole_diameter(single_mask)
    }

def draw_measurements(image, contour, result):
    output = image.copy()
    cv2.drawContours(output, [contour], -1, (0, 255, 0), 2)
    cx, cy = result["center_x"], result["center_y"]
    cv2.circle(output, (cx, cy), 3, (0, 0, 255), -1)
    cv2.putText(output, f'D{result["donut_id"]}', (cx + 8, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
    return output