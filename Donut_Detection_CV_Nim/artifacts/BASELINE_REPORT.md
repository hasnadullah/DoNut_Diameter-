# Baseline Investigation Report

## Existing Repository Structure
```
Donut_Detection_CV_Nim/
├── .gitignore
├── README.md
├── requirements.txt
├── run_sequential.py
├── run_parallel.py
├── verify_equivalence.py
├── analyze_dataset.py
├── test_clahe.py
├── test_edges.py
├── test_hough.py
├── test_segment.py
├── stage1_roi.jpg
├── stage2_clahe.jpg
├── stage3_edges.jpg
├── stage4_hough.jpg
├── stage_hough.jpg
├── stage_segment.jpg
├── all_detected.jpg
├── docs/
│   ├── ARCHITECTURE.md
│   ├── BENCHMARK_REPORT.md
│   ├── CORRECTNESS_REPORT.md
│   ├── METHODOLOGY.md
│   └── SETUP.md
└── src/
    ├── __init__.py
    ├── config.py
    ├── utils.py
    ├── mask_generator.py
    ├── refinement.py
    ├── measurement.py
    ├── pipeline.py
    └── benchmark.py
```

## Environment & Dependency Versions
- **Python Version**: Python 3.11.0 (win32)
- **OpenCV Version**: `opencv-python` 5.0.0.93
- **NumPy Version**: 1.26.4
- **Pandas Version**: 2.2.3

## Current Execution Commands
- **Sequential Execution**: `python run_sequential.py`
- **Parallel Execution**: `python run_parallel.py`
- **Equivalence Verification**: `python verify_equivalence.py`
- **Benchmark Suite**: `python -m src.benchmark`

## Current Failures & Warnings
1. **Missing Data Directory Crash**: Running `python run_sequential.py` on a fresh clone fails with `KeyError: 'image_name'` inside pandas `sort_values` because `data/input/` directory does not exist and no images are found.
2. **Hole Erasure Defect**: When images are placed in `data/input/`, processing succeeds but **every detected donut reports `hole_diameter_px` as 0.0**.
3. **No Pytest Setup**: Running `python -m pytest` fails with `No module named pytest`. There is no `pyproject.toml` or `tests/` directory.

## Current Test Status
- Automated unit/integration test suite: **None (0 tests)**.
- Ad-hoc scripts (`test_clahe.py`, `test_edges.py`, `test_hough.py`, `test_segment.py`) exist in root but are unmaintained and not integrated into any test runner.

## Current CSV Columns
The output `data/results/measurements.csv` contains the following 10 columns:
1. `image_name`
2. `donut_id`
3. `center_x`
4. `center_y`
5. `bbox_x`
6. `bbox_y`
7. `bbox_width`
8. `bbox_height`
9. `outer_diameter_px`
10. `hole_diameter_px`

## Processed Images & Execution Benchmarks
- **Number of Images Processed**: 1 image (`image1.jpg` copied into `data/input/`).
- **Sequential Execution Duration**: 1.046 seconds
- **Parallel Execution Duration**: 0.995 seconds

## Examples of Hole Diameter Erasing to Zero
From `data/results/measurements.csv` for `image1`:
| image_name | donut_id | center_x | center_y | outer_diameter_px | hole_diameter_px |
|---|---|---|---|---|---|
| image1 | 1 | 1213 | 151 | 129.75 | **0.0** |
| image1 | 2 | 828 | 155 | 125.92 | **0.0** |
| image1 | 3 | 1405 | 153 | 129.28 | **0.0** |
| image1 | 4 | 1016 | 153 | 128.10 | **0.0** |
| image1 | 5 | 421 | 161 | 128.88 | **0.0** |
| ... | ... | ... | ... | ... | **0.0** |
| image1 | 25 | 50 | 740 | 124.22 | **0.0** |

*25 out of 25 donuts report a hole diameter of `0.0`.*

## Missing Data or Configuration Requirements
- `data/input/` directory and sample images missing by default.
- Configuration is hardcoded in `src/config.py` instead of external YAML.
- Hardcoded ROI crop dimensions (`0.03*h` to `0.82*h`) and HSV ranges (`[10, 10, 90]` to `[45, 130, 255]`).
- Hardcoded spatial shifts in `restore_contour` (`0.08 * 2048`, `0.02 * 1536`).
