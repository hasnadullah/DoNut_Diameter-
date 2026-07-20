# Summary of Changes

## 1. Package Refactoring & Modular Architecture
- Created `donut_detection` package inside `src/donut_detection/` with clean submodules:
  - `config.py`: Typed configuration loading with range validation.
  - `roi.py`: Dynamic ROI extraction returning crop metadata and offsets.
  - `enhancement.py`: LAB/HSV pre-processing, CLAHE, and morphology.
  - `segmentation.py`: Color thresholding and distance-transform watershed separation.
  - `refinement.py`: Morphological refinement preserving inner donut holes.
  - `contours.py`: Contour hierarchy (`cv2.RETR_CCOMP`) linking external contours to child holes.
  - `measurement.py`: Comprehensive feature extraction, shape metrics, ellipse fitting, and calibration.
  - `pipeline.py`: Unified single-image processing and execution engines (sequential, thread, process).
  - `synthetic.py`: Deterministic synthetic dataset generator with ground-truth labels.
  - `cli.py`: Unified Command-Line Interface.

## 2. Critical Bug Fix: Hole Erasure Defect
- **Root Cause**: Previous implementation called `cv2.drawContours(clean, [cnt], -1, 255, -1)` during refinement, solid-filling contours and erasing inner holes.
- **Fix**: Replaced solid filling with two-pass contour hierarchy drawing (`remove_small_objects_preserve_holes`), drawing outer contours as foreground (255) and carving child hole contours back out as background (0).

## 3. Concurrency Upgrade: Multiprocessing Engine
- Replaced thread-only concurrency with `ProcessPoolExecutor` support to bypass Python's GIL.
- Created picklable top-level worker functions passing lightweight image paths rather than large NumPy arrays across IPC channels.

## 4. Hardcoded Parameter Elimination
- Replaced hardcoded image sizes and spatial shifts (`0.08 * 2048`, `0.02 * 1536`) with dynamic `x_offset` and `y_offset` calculations returned from `extract_roi`.
- Moved all parameters to `config/default.yaml`.

## 5. Automated Test Suite & Benchmarking
- Configured `pytest` with unit, integration, and regression tests (achieving 89% statement coverage).
- Added `scripts/benchmark.py` for automated performance benchmarking across worker counts and batch sizes.
