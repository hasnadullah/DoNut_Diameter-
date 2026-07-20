# Python Computer Vision Assessment Project

A professional concurrent computer vision pipeline to refine noisy segmentation masks and measure circular feature diameters (donuts and holes). Designed to process images using a multiprocessing producer-consumer architecture.

---

## Folder Structure

```
donut-project/
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── utils.py
│   ├── mask_generator.py
│   ├── refinement.py
│   ├── measurement.py
│   ├── pipeline.py
│   └── benchmark.py
│
├── data/
│   ├── input/
│   ├── masks/
│   ├── refined_masks/
│   ├── overlays/
│   └── results/
│
├── docs/
│   ├── ARCHITECTURE.md
│   ├── BENCHMARK_REPORT.md
│   ├── CORRECTNESS REPORT.md
│   ├── METHODOLOGY.md
│   └── SETUP.md
├── run_sequential.py
├── run_parallel.py
├── verify_equivalence.py
├── requirements.txt
└── README.md
```


# Pipeline

The complete inspection pipeline consists of the following stages.

```
Input Image

↓

ROI Extraction

↓

CLAHE Enhancement

↓

Hough Circle Detection

↓

Individual Donut Segmentation

↓

Mask Refinement

↓

Contour Extraction

↓

Measurement

↓

Overlay Generation

↓

CSV Export
```

---

# Methodology

## 1. ROI Extraction

Only the conveyor belt region is processed.

This removes unnecessary background and reduces computation.

---

## 2. Image Enhancement

The image is converted into LAB color space.

CLAHE (Contrast Limited Adaptive Histogram Equalization) is applied on the L-channel to improve local contrast while avoiding over-enhancement.

---

## 3. Donut Detection

OpenCV Hough Circle Transform is used to detect donut centers.

Duplicate detections are removed using Euclidean distance.

The detected circles are sorted from top-left to bottom-right.

---

## 4. Donut Segmentation

Each detected donut is segmented independently.

Steps include:

- Local image cropping
- HSV color conversion
- Color thresholding
- Morphological opening
- Morphological closing
- Contour extraction
- Contour filtering

---

## 5. Mask Refinement

The generated masks are refined using:

- Small object removal
- Morphological opening
- Morphological closing

This removes isolated noise while preserving donut boundaries.

---

## 6. Measurement

Each donut is measured independently.

Computed measurements include:

- Area
- Perimeter
- Centroid
- Circularity
- Bounding Box

Results are exported into CSV format.

---

## 7. Visualization

An overlay image is generated containing:

- Donut contour
- Donut ID
- Measurement information

---

# Parallel Processing

The project implements a producer-consumer pipeline.

```
Producer Threads

↓

Generate Masks

↓

Shared Queue

↓

Consumer Threads

↓

Measurements

↓

CSV
```

The implementation uses:

- ThreadPoolExecutor
- Queue
- Thread

Parallel processing reduces total execution time while maintaining identical output.

---

# Technologies Used

- Python 3
- OpenCV
- NumPy
- ThreadPoolExecutor
- Queue
- Threading

---

# Installation

Clone the repository

```bash
git clone <repository_url>
```

Create virtual environment

```bash
python -m venv venv
```

Activate environment

Windows

```bash
venv\Scripts\activate
```

Install dependencies

```bash
pip install opencv-python numpy pandas
```

---

# Running the Project

## Sequential Version

```bash
python run_sequential.py
```

---

## Parallel Version

```bash
python run_parallel.py
```

---

## Verify Outputs

```bash
python verify_equivalence.py
```

---

## Benchmark

```bash
python -m src.benchmark
```

---

## Analyze Dataset

```bash
python analyze_dataset.py
```

---

# Output Files

## Masks

Binary masks generated directly after segmentation.

```
data/masks/
```

---

## Refined Masks

Masks after morphological refinement.

```
data/refined_masks/
```

---

## Overlays

Visualization images containing:

- Donut IDs
- Contours
- Measurements

```
data/overlays/
```

---

## CSV Results

```
data/results.csv
```

Example:

| Image | Donut ID | Area | Perimeter | Circularity | Center X | Center Y |
|--------|----------|------|-----------|-------------|----------|----------|

---

# Performance Evaluation

The project compares sequential and parallel implementations.

Typical execution times obtained during testing:

| Implementation | Time |
|---------------|------|
| Sequential | ~5.2 seconds |
| Parallel | ~3.3 seconds |

Average speedup:

```
1.5x–1.7x
```

Output equivalence is verified automatically.

---

# Verification

The project ensures that:

- Sequential output equals parallel output
- Generated masks are identical
- CSV results are identical
- Overlay images are identical

---

# Applications

This system can be adapted for:

- Bakery production lines
- Biscuit inspection
- Cookie inspection
- Food quality control
- Industrial object inspection
- Circular object detection

---

# Limitations

Current implementation assumes:

- Approximately circular donuts
- Similar donut size
- Stable camera position
- Uniform conveyor orientation

Performance may decrease under:

- Extreme lighting changes
- Heavy occlusions
- Significant object overlap

---

# Future Improvements

Possible extensions include:

- Deep learning-based segmentation (U-Net, Mask R-CNN)
- GPU acceleration
- Real-time video processing
- Automatic defect classification
- Texture analysis
- Shape quality grading
- Size classification

---

# Author

Nimra Saba


---

