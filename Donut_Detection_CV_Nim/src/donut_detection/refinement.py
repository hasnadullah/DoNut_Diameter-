"""Mask refinement module with hole preservation."""

import cv2
import numpy as np
from .config import SegmentationConfig, MorphologyConfig

def remove_small_objects_preserve_holes(mask: np.ndarray, min_area: float = 1000.0, min_hole_area: float = 50.0) -> np.ndarray:
    """Removes small noise blobs while explicitly preserving inner holes."""
    if mask is None or np.count_nonzero(mask) == 0:
        return np.zeros_like(mask) if mask is not None else np.array([])

    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or len(contours) == 0:
        return np.zeros_like(mask)

    hierarchy = hierarchy[0]
    clean = np.zeros_like(mask)

    # First pass: draw valid top-level external contours (parent = -1)
    for idx, h in enumerate(hierarchy):
        parent_idx = h[3]
        if parent_idx == -1:  # External contour
            area = cv2.contourArea(contours[idx])
            if area >= min_area:
                cv2.drawContours(clean, contours, idx, 255, -1)

    # Second pass: carve out valid internal holes (parent != -1)
    for idx, h in enumerate(hierarchy):
        parent_idx = h[3]
        if parent_idx != -1:  # Internal hole contour
            hole_area = cv2.contourArea(contours[idx])
            if hole_area >= min_hole_area:
                cv2.drawContours(clean, contours, idx, 0, -1)

    return clean

def separate_touching_blobs(mask: np.ndarray, dist_ratio: float = 0.45) -> np.ndarray:
    """Separates touching blobs using distance transform + watershed while preserving holes."""
    if mask is None or np.count_nonzero(mask) == 0:
        return mask

    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    max_dist = dist.max()
    if max_dist == 0:
        return mask

    _, sure_fg = cv2.threshold(dist, dist_ratio * max_dist, 255, 0)
    sure_fg = np.uint8(sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1

    unknown = cv2.subtract(mask, sure_fg)
    markers[unknown == 255] = 0

    color_img = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    cv2.watershed(color_img, markers)

    separated = np.zeros_like(mask)
    for label in np.unique(markers):
        if label <= 1:
            continue
        instance = np.zeros_like(mask)
        instance[markers == label] = 255
        # Intersect watershed instance with original mask to retain holes
        instance = cv2.bitwise_and(instance, mask)
        separated = cv2.bitwise_or(separated, instance)

    return separated

def refine_mask(mask: np.ndarray, seg_config: SegmentationConfig, morph_config: MorphologyConfig) -> np.ndarray:
    """Complete mask refinement pipeline that preserves donut holes."""
    clean = remove_small_objects_preserve_holes(
        mask,
        min_area=seg_config.min_object_area,
        min_hole_area=seg_config.min_hole_area
    )
    separated = separate_touching_blobs(clean, dist_ratio=seg_config.watershed_dist_ratio)
    return separated
