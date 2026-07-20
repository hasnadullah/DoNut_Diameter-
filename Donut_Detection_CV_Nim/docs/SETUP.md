# Setup and Installation Guide

Follow these instructions to set up the environment and run the computer vision pipelines.

## Prerequisites
- **Python**: Version `3.11.x` (or newer)
- **Git**: Installed and configured

---

## Installation Steps

1. **Clone the repository** (if executing from local cloned folder, navigate to workspace root):
   ```bash
   cd c:\Users\lenovo\Desktop\Computer_Vision_Project
   ```

2. **Create a virtual environment (optional but recommended)**:
   ```bash
   python -m venv venv
   # On Windows (PowerShell):
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## Run Commands

### 1. Generate Synthetic Dataset
Before running the pipelines, generate the procedural synthetic donut dataset:
```bash
python src/generate_synthetic_dataset.py
```
This generates 50 images and rough masks under `input_samples_synthetic/`.

### 2. Run Sequential Baseline
Run the sequential execution baseline:
```bash
python run_sequential.py
```
This creates `output_samples_sequential/` with refined masks/overlays and saves results to `results_sequential.csv`.

### 3. Run Parallel Pipeline
Run the parallel execution pipeline:
```bash
python run_parallel.py --stage-a-workers 4 --stage-b-workers 2 --log-level INFO
```
CLI arguments:
- `--input-dir`: Folder containing input images/masks (default: `input_samples_synthetic`).
- `--output-dir`: Folder to save output images (default: `output_samples_parallel`).
- `--stage-a-workers`: Number of Stage A worker processes (default: `4`).
- `--stage-b-workers`: Number of Stage B worker processes (default: `2`).
- `--log-level`: Logging details: `DEBUG`, `INFO`, `WARNING`, `ERROR` (default: `INFO`).

### 4. Verify Equivalence
Assert that the results of the sequential and parallel runs are completely identical:
```bash
python verify_equivalence.py
```

### 5. Run Performance Benchmarks
Run scalability analysis and timeline logging benchmarks:
```bash
 python -m src.benchmark  
```
This saves:
- `benchmarks/scaling_plot.png`: Speedup curve.
- `benchmarks/overlap_timeline.png`: Gantt chart timeline overlap proof.
- `benchmarks/benchmark_summary.txt`: Analysis report.
