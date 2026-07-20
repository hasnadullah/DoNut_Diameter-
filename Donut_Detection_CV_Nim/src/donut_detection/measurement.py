"""Measurement and feature extraction module."""

from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional, Tuple, List
import cv2
import numpy as np
from .contours import DonutContourGroup, is_border_touching
from .config import QualityControlConfig

def equivalent_diameter(area: float) -> float:
    """Calculates equivalent diameter 2 * sqrt(area / pi)."""
    if area <= 0:
        return 0.0
    return float(2.0 * np.sqrt(area / np.pi))

def fit_ellipse_axes(contour: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    """Fits an ellipse to contour if >= 5 points, returning (major_axis, minor_axis)."""
    if contour is None or len(contour) < 5:
        return None, None
    try:
        (cx, cy), (d1, d2), angle = cv2.fitEllipse(contour)
        major = float(max(d1, d2))
        minor = float(min(d1, d2))
        return major, minor
    except Exception:
        return None, None

def measure_donut_group(
    group: DonutContourGroup,
    donut_id: int,
    image_name: str,
    orig_x_offset: int,
    orig_y_offset: int,
    qc_config: QualityControlConfig,
    pixels_per_mm: Optional[float] = None
) -> Dict[str, Any]:
    """Computes all geometric and quality-control measurements for a donut group."""
    outer_cnt = group.outer_contour
    hole_cnt = group.hole_contour

    # Outer contour metrics
    outer_area = float(cv2.contourArea(outer_cnt))
    outer_perimeter = float(cv2.arcLength(outer_cnt, True))
    outer_eq_dia = equivalent_diameter(outer_area)
    outer_major, outer_minor = fit_ellipse_axes(outer_cnt)

    # Hole contour metrics
    hole_area = float(cv2.contourArea(hole_cnt)) if hole_cnt is not None else 0.0
    hole_eq_dia = equivalent_diameter(hole_area) if hole_cnt is not None else 0.0
    hole_major, hole_minor = fit_ellipse_axes(hole_cnt) if hole_cnt is not None else (None, None)

    # Centroid in full original image space
    M = cv2.moments(outer_cnt)
    if M["m00"] > 0:
        local_cx = int(M["m10"] / M["m00"])
        local_cy = int(M["m01"] / M["m00"])
    else:
        bx, by, bw, bh = cv2.boundingRect(outer_cnt)
        local_cx = bx + bw // 2
        local_cy = by + bh // 2

    center_x = local_cx + orig_x_offset
    center_y = local_cy + orig_y_offset

    # Bounding box in full original image space
    bx, by, bw, bh = cv2.boundingRect(outer_cnt)
    bbox_x = bx + orig_x_offset
    bbox_y = by + orig_y_offset

    # Shape factors
    circularity = (4.0 * np.pi * outer_area) / (outer_perimeter ** 2) if outer_perimeter > 0 else 0.0
    aspect_ratio = float(bw) / float(bh) if bh > 0 else 0.0

    hull = cv2.convexHull(outer_cnt)
    hull_area = float(cv2.contourArea(hull))
    solidity = outer_area / hull_area if hull_area > 0 else 0.0

    # QC status determination
    qc_status = "PASS"
    if is_border_touching(outer_cnt, group.single_mask_with_hole.shape):
        qc_status = "REJECT_BORDER_TOUCH"
    elif qc_config.require_hole and hole_cnt is None:
        qc_status = "REJECT_NO_HOLE"
    elif circularity < qc_config.min_circularity:
        qc_status = "REJECT_LOW_CIRCULARITY"
    elif solidity < qc_config.min_solidity:
        qc_status = "REJECT_LOW_SOLIDITY"
    elif aspect_ratio < qc_config.aspect_ratio_min or aspect_ratio > qc_config.aspect_ratio_max:
        qc_status = "REJECT_ASPECT_RATIO"
    elif hole_cnt is None:
        qc_status = "SOLID_CIRCLE"

    # Confidence score (composite of circularity and solidity)
    confidence = float(np.clip(0.6 * circularity + 0.4 * solidity, 0.0, 1.0))

    result = {
        "image_name": image_name,
        "donut_id": donut_id,
        "center_x": center_x,
        "center_y": center_y,
        "bbox_x": bbox_x,
        "bbox_y": bbox_y,
        "bbox_width": bw,
        "bbox_height": bh,
        "outer_area_px": round(outer_area, 2),
        "hole_area_px": round(hole_area, 2),
        "outer_diameter_px": round(outer_eq_dia, 2),
        "hole_diameter_px": round(hole_eq_dia, 2),
        "outer_major_axis_px": round(outer_major, 2) if outer_major is not None else None,
        "outer_minor_axis_px": round(outer_minor, 2) if outer_minor is not None else None,
        "hole_major_axis_px": round(hole_major, 2) if hole_major is not None else None,
        "hole_minor_axis_px": round(hole_minor, 2) if hole_minor is not None else None,
        "circularity": round(circularity, 4),
        "solidity": round(solidity, 4),
        "aspect_ratio": round(aspect_ratio, 4),
        "confidence": round(confidence, 4),
        "qc_status": qc_status,
    }

    if pixels_per_mm and pixels_per_mm > 0:
        result["outer_diameter_mm"] = round(outer_eq_dia / pixels_per_mm, 2)
        result["hole_diameter_mm"] = round(hole_eq_dia / pixels_per_mm, 2)

    return result

def draw_overlay_visualizations(
    image: np.ndarray,
    groups: List[DonutContourGroup],
    results: List[Dict[str, Any]],
    x_offset: int,
    y_offset: int
) -> np.ndarray:
    """Draws measurement annotations and contours on full image."""
    overlay = image.copy()
    for group, res in zip(groups, results):
        cnt = group.outer_contour.copy()
        cnt[:, :, 0] += x_offset
        cnt[:, :, 1] += y_offset

        color = (0, 255, 0) if res["qc_status"] in ("PASS", "SOLID_CIRCLE") else (0, 0, 255)
        cv2.drawContours(overlay, [cnt], -1, color, 2)

        if group.hole_contour is not None:
            h_cnt = group.hole_contour.copy()
            h_cnt[:, :, 0] += x_offset
            h_cnt[:, :, 1] += y_offset
            cv2.drawContours(overlay, [h_cnt], -1, (255, 255, 0), 2)

        cx, cy = res["center_x"], res["center_y"]
        cv2.circle(overlay, (cx, cy), 3, (0, 0, 255), -1)

        tag = f"D{res['donut_id']}:{res['outer_diameter_px']}px"
        if res["hole_diameter_px"] > 0:
            tag += f"/H{res['hole_diameter_px']}px"
        cv2.putText(overlay, tag, (cx + 8, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
        cv2.putText(overlay, tag, (cx + 8, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

    return overlay
