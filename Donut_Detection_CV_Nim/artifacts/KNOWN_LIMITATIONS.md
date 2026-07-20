# Known Limitations

1. **Extreme Lighting & Shadow Variability**
   - The pipeline relies on HSV color space thresholding and CLAHE contrast enhancement. Under severe non-uniform shadows or extreme color temp shifts, classical color thresholding may require tuning `hsv_lower` and `hsv_upper` in `config/default.yaml`.

2. **Severe Donut Overlap / Occlusion**
   - While distance-transform watershed cleanly separates touching donuts on conveyor belts, heavily overlapped or stacked donuts where holes are physically occluded cannot have hidden inner holes reconstructed without 3D depth sensors or deep-learning segmentation models.

3. **IPC Overhead on Windows**
   - Under Windows OS, `ProcessPoolExecutor` uses `spawn` process initialization. Although passing file paths minimizes serialization overhead, spawning new Python child processes introduces a small initial startup latency (< 0.2s) compared to POSIX `fork`.
