"""Contour hierarchy extraction and hole association module."""

from dataclasses import dataclass
from typing import List, Tuple, Optional
import cv2
import numpy as np
from .config import SegmentationConfig, QualityControlConfig

@dataclass
class DonutContourGroup:
    outer_contour: np.ndarray
    hole_contour: Optional[np.ndarray]
    hole_contours: List[np.ndarray]
    single_mask_with_hole: np.ndarray

def is_border_touching(contour: np.ndarray, mask_shape: Tuple[int, int], margin: int = 2) -> bool:
    """Checks if a contour touches or is within margin of mask boundaries."""
    h, w = mask_shape[:2]
    x, y, bw, bh = cv2.boundingRect(contour)
    return x <= margin or y <= margin or (x + bw) >= (w - margin) or (y + bh) >= (h - margin)

def extract_donut_contour_groups(
    mask: np.ndarray,
    seg_config: SegmentationConfig,
    qc_config: QualityControlConfig
) -> List[DonutContourGroup]:
    """Extracts top-level outer contours and associates them with valid internal hole contours."""
    if mask is None or np.count_nonzero(mask) == 0:
        return []

    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or len(contours) == 0:
        return []

    hierarchy = hierarchy[0]
    groups: List[DonutContourGroup] = []

    # Identify external contours (parent == -1)
    for idx, h_info in enumerate(hierarchy):
        parent_idx = h_info[3]
        if parent_idx != -1:
            continue  # Skip hole contours in the outer loop

        outer_cnt = contours[idx]
        outer_area = cv2.contourArea(outer_cnt)

        if outer_area < seg_config.min_object_area:
            continue
        if seg_config.max_object_area and outer_area > seg_config.max_object_area:
            continue

        if seg_config.reject_border_touch and is_border_touching(outer_cnt, mask.shape):
            continue

        # Find direct child contours (holes inside this outer contour)
        child_holes: List[np.ndarray] = []
        child_idx = h_info[2]  # First child
        while child_idx != -1:
            child_cnt = contours[child_idx]
            child_area = cv2.contourArea(child_cnt)
            if child_area >= seg_config.min_hole_area:
                # Geometric containment check: centroid of hole must be inside outer contour
                M = cv2.moments(child_cnt)
                if M["m00"] > 0:
                    cx = float(M["m10"] / M["m00"])
                    cy = float(M["m01"] / M["m00"])
                    if cv2.pointPolygonTest(outer_cnt, (cx, cy), False) >= 0:
                        child_holes.append(child_cnt)
            child_idx = hierarchy[child_idx][0]  # Next sibling child

        # Select largest valid hole if any exist
        primary_hole = None
        if child_holes:
            primary_hole = max(child_holes, key=cv2.contourArea)

        # Generate single mask preserving hole(s)
        single_mask = np.zeros(mask.shape, dtype=np.uint8)
        cv2.drawContours(single_mask, [outer_cnt], -1, 255, -1)
        for h_cnt in child_holes:
            cv2.drawContours(single_mask, [h_cnt], -1, 0, -1)

        groups.append(DonutContourGroup(
            outer_contour=outer_cnt,
            hole_contour=primary_hole,
            hole_contours=child_holes,
            single_mask_with_hole=single_mask
        ))

    # Sort groups deterministically from top-left to bottom-right (y, then x)
    def get_sort_key(g: DonutContourGroup):
        M = cv2.moments(g.outer_contour)
        if M["m00"] > 0:
            return (M["m01"] / M["m00"], M["m10"] / M["m00"])
        x, y, w, h = cv2.boundingRect(g.outer_contour)
        return (y + h / 2.0, x + w / 2.0)

    groups.sort(key=get_sort_key)
    return groups
