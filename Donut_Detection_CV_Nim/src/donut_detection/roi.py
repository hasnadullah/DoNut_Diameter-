"""ROI extraction and coordinate restoration module."""

from dataclasses import dataclass
from typing import Tuple, List
import numpy as np
from .config import ROIConfig

@dataclass
class ROICropResult:
    cropped_image: np.ndarray
    x_offset: int
    y_offset: int
    orig_width: int
    orig_height: int

def extract_roi(image: np.ndarray, config: ROIConfig) -> ROICropResult:
    """Extracts region of interest using relative ratios and returns crop metadata."""
    if image is None or image.size == 0:
        raise ValueError("Cannot extract ROI from empty or None image")

    orig_height, orig_width = image.shape[:2]

    y_min = int(config.y_min_ratio * orig_height)
    y_max = int(config.y_max_ratio * orig_height)
    x_min = int(config.x_min_ratio * orig_width)
    x_max = int(config.x_max_ratio * orig_width)

    # Ensure valid bounding box
    y_min = max(0, min(y_min, orig_height - 1))
    y_max = max(y_min + 1, min(y_max, orig_height))
    x_min = max(0, min(x_min, orig_width - 1))
    x_max = max(x_min + 1, min(x_max, orig_width))

    cropped = image[y_min:y_max, x_min:x_max].copy()

    return ROICropResult(
        cropped_image=cropped,
        x_offset=x_min,
        y_offset=y_min,
        orig_width=orig_width,
        orig_height=orig_height,
    )

def restore_contour(contour: np.ndarray, x_offset: int, y_offset: int) -> np.ndarray:
    """Restores cropped ROI contour back to full image coordinate space."""
    if contour is None or len(contour) == 0:
        return contour
    restored = contour.copy()
    restored[:, :, 0] += x_offset
    restored[:, :, 1] += y_offset
    return restored
