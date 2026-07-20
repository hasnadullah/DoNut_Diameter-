"""
config.py

Project configuration.
Change values here instead of modifying code everywhere.
"""

from pathlib import Path

# ==============================
# Project Root
# ==============================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ==============================
# Data Folders
# ==============================

INPUT_DIR = PROJECT_ROOT / "data" / "input"

MASK_DIR = PROJECT_ROOT / "data" / "masks"

REFINED_MASK_DIR = PROJECT_ROOT / "data" / "refined_masks"

OVERLAY_DIR = PROJECT_ROOT / "data" / "overlays"

RESULT_DIR = PROJECT_ROOT / "data" / "results"

# ==============================
# Output Files
# ==============================

CSV_FILE = RESULT_DIR / "measurements.csv"

# ==============================
# Image Extensions
# ==============================

SUPPORTED_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
)

# ==============================
# Mask Generation Parameters
# ==============================

BLUR_KERNEL = (5, 5)

THRESHOLD_TYPE = "otsu"

# ==============================
# Morphology
# ==============================

MORPH_KERNEL_SIZE = 5

OPEN_ITERATIONS = 1

CLOSE_ITERATIONS = 2

# ==============================
# Parallel Pipeline
# ==============================

REFINEMENT_WORKERS = 2

MEASUREMENT_WORKERS = 2

QUEUE_SIZE = 20

# ==============================
# Logging
# ==============================

LOG_LEVEL = "INFO"

# ==============================
# Create Directories
# ==============================

for folder in [
    MASK_DIR,
    REFINED_MASK_DIR,
    OVERLAY_DIR,
    RESULT_DIR,
]:
    folder.mkdir(parents=True, exist_ok=True)