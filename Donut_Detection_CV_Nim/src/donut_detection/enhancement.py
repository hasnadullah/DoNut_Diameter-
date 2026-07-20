"""Image enhancement and color thresholding pre-processing module."""

import cv2
import numpy as np
from .config import PreprocessingConfig, MorphologyConfig

def enhance_image(image: np.ndarray, prep_config: PreprocessingConfig) -> np.ndarray:
    """Enhances V-channel of HSV image using CLAHE."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    grid = tuple(prep_config.clahe_tile_grid)
    clahe = cv2.createCLAHE(clipLimit=prep_config.clahe_clip_limit, tileGridSize=grid)
    v_enhanced = clahe.apply(v)
    return cv2.merge([h, s, v_enhanced])

def threshold_hsv(hsv_image: np.ndarray, prep_config: PreprocessingConfig) -> np.ndarray:
    """Thresholds HSV image within lower and upper bounds."""
    lower = np.array(prep_config.hsv_lower, dtype=np.uint8)
    upper = np.array(prep_config.hsv_upper, dtype=np.uint8)
    mask = cv2.inRange(hsv_image, lower, upper)
    return mask

def apply_morphology(mask: np.ndarray, morph_config: MorphologyConfig) -> np.ndarray:
    """Applies closing then opening morphological operations to binary mask."""
    k_size = morph_config.kernel_size
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=morph_config.close_iterations)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=morph_config.open_iterations)
    return opened
