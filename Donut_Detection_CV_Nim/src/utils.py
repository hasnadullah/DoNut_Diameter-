"""
utils.py

Common helper functions used across the project.
"""

from pathlib import Path
import cv2
import os
import logging
import time
import numpy as np
import pandas as pd

from .config import (
    INPUT_DIR,
    SUPPORTED_EXTENSIONS,
)

# ----------------------------------------------------
# Logging
# ----------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)

# ----------------------------------------------------
# Timer
# ----------------------------------------------------

class Timer:

    def __init__(self):
        self.start = None

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end = time.perf_counter()
        self.elapsed = self.end - self.start

# ----------------------------------------------------
# Image Discovery
# ----------------------------------------------------

def get_image_paths():

    images = []

    for ext in SUPPORTED_EXTENSIONS:
        images.extend(INPUT_DIR.glob(f"*{ext}"))

    images = sorted(images)

    return images

# ----------------------------------------------------
# Image Read
# ----------------------------------------------------

def read_image(path):

    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(path)

    return image

# ----------------------------------------------------
# Save Image
# ----------------------------------------------------

def save_image(path, image):

    path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(path), image)

# ----------------------------------------------------
# Gray
# ----------------------------------------------------

def to_gray(image):

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# ----------------------------------------------------
# Overlay
# ----------------------------------------------------

def create_overlay(image, mask):

    overlay = image.copy()

    green = np.zeros_like(image)

    green[:, :] = (0,255,0)

    mask = mask.astype(bool)

    overlay[mask] = cv2.addWeighted(
        image[mask],
        0.4,
        green[mask],
        0.6,
        0
    )

    return overlay

# ----------------------------------------------------
# CSV Writer
# ----------------------------------------------------

def save_results(results, csv_path):

    df = pd.DataFrame(results)

    df.sort_values(
        by=["image_name", "donut_id"],
        inplace=True
    )

    df.to_csv(csv_path, index=False)

# ----------------------------------------------------
# Largest Contour
# ----------------------------------------------------

def largest_contour(binary):

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return None

    return max(contours, key=cv2.contourArea)

# ----------------------------------------------------
# Hole Contours
# ----------------------------------------------------

def hole_contours(binary):

    contours, hierarchy = cv2.findContours(
        binary,
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE
    )

    holes = []

    if hierarchy is None:
        return holes

    hierarchy = hierarchy[0]

    for i, h in enumerate(hierarchy):

        parent = h[3]

        if parent != -1:
            holes.append(contours[i])

    return holes

# ----------------------------------------------------
# Ensure Folder
# ----------------------------------------------------

def ensure_dir(folder):

    os.makedirs(folder, exist_ok=True)

# ----------------------------------------------------
# Natural Image Name
# ----------------------------------------------------

def image_name(path):

    return Path(path).stem