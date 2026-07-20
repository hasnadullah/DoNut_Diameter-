# Mathematical and Algorithmic Methodology

This document details the algorithmic foundations of Stage A (Mask Refinement) and Stage B (Diameter Measurement).

---

## Stage A: Mask Refinement

Stage A takes rough binary segmentation masks and refines them using classical, deterministic computer vision techniques.

### 1. Morphological Operations
Raw masks frequently suffer from edge noise, boundary cracks, and background speckles.
- **Morphological Closing**: A closing operation ($\text{mask} \bullet K$) is applied first using a $7 \times 7$ elliptical kernel. Closing consists of dilation followed by erosion. It bridges internal cracks and closes small perimeter gaps in the donut wall without significantly altering outer dimensions.
- **Morphological Opening**: An opening operation ($\text{mask} \circ K$) is then applied using a $5 \times 5$ elliptical kernel. Opening consists of erosion followed by dilation. It removes isolated background noise blocks (false positives) and detaches fine spurs along boundaries.

### 2. Contour Extraction and Stable Sorting
The processed mask is analyzed using `cv2.findContours` with the `RETR_CCOMP` hierarchy retrieval mode. This mode separates contours into a two-level hierarchy:
1. **External Contours**: The outer boundaries of the donuts.
2. **Internal Contours (Child Contours)**: The inner hole boundaries inside those outer contours.

To assign deterministic, stable IDs to the donuts across execution environments (avoiding arbitrary OpenCV discovery order):
- The external contours are filtered to keep only those with area $> 500$ square pixels (discarding background noise).
- The remaining external contours are sorted using a multi-key sorting mechanism:
  $$\text{Key} = (y_{\text{bbox}}, x_{\text{bbox}}, -\text{area})$$
  This sorts donuts primarily by their top-left bounding box coordinates (y first, then x), and then by area descending in case of coordinate ties.

### 3. Polygon Smoothing
To reduce pixelation staircase effects, both the outer donut boundary and the inner hole boundary are smoothed using the Douglas-Peucker algorithm (`cv2.approxPolyDP`):
$$\epsilon = 0.002 \times L$$
where $L$ is the contour arc length. This parameterization ensures adaptive smoothing relative to donut scale, removing jagged artifacts while retaining geometric shape.

### 4. False Hole Filling and Hole Preservation
To fill false interior noise holes while preserving the single true center hole:
- For a chosen outer contour, its interior is filled completely to produce a solid `donut_plus_hole` mask.
- All hierarchy children (holes) inside this contour are gathered.
- The child contours are sorted by area.
- The largest child contour (if its area exceeds $50$ square pixels) is selected as the **true inner hole**.
- Any other child contours (smaller noise holes) are ignored.
- The final refined masks are computed:
  - **Refined Hole Mask**: The filled largest child contour.
  - **Refined Donut Mask**: The filled outer contour minus the refined hole mask.

---

## Stage B: Diameter Measurement

We measure the outer and hole diameters using the **equivalent-area diameter** formulation:

$$d = 2 \times \sqrt{\frac{\text{Area}}{\pi}}$$

### Rationale and Advantages
Rather than measuring diameters using minimum enclosing circles or bounding boxes, equivalent-area diameter is selected as the primary metric:
1. **Outlier Robustness**: Minimum enclosing circle (`cv2.minEnclosingCircle`) is determined by the extreme outlier points of the boundary. A single noisy pixel extending outward will skew the enclosing circle diameter. Equivalent-area integrates over the entire mask area, suppressing individual boundary point noise.
2. **Ellipticity Tolerance**: If a donut is rotated or slightly elliptical (e.g. perspective tilt on a conveyor belt), the equivalent-area diameter represents the root-mean-square diameter, giving a stable representation of scale compared to width/height metrics.
3. **Reproducibility**: The pixel count of a refined mask is a highly stable integral metric, ensuring bit-exact equivalence between sequential and parallel implementations.

---

## Dataset Strategy

### Synthetic Dataset (`input_samples_synthetic/`)

The synthetic dataset was generated procedurally using `src/generate_synthetic_dataset.py`.
It consists of **180 images at 1024×1024 resolution**, each containing 1–3 organic-shaped
donuts on a simulated conveyor-belt background, with pre-generated rough masks that include
intentional dilation/erosion distortions and blob noise.

**Primary purpose**: benchmarking and scaling studies.  The larger image size and dataset
volume provide sufficient CPU-bound work for multiprocessing speedup to manifest clearly,
exceeding 1.5× at the best worker configuration.

### Real Dataset (`input_samples_real/`)

The real dataset consists of **10 conveyor-belt donut images provided by the company**.
No rough masks were supplied with the images — generating the initial rough masks from
raw images is itself part of the assessment.

**Primary purpose**: qualitative real-world validation — proving that the Stage A + Stage B
pipeline generalises beyond synthetic data.

---

## Stage 0: Rough Mask Generation (`src/generate_rough_masks.py`)

For the real company images, rough masks are produced by `src/generate_rough_masks.py`
using classical thresholding before Stage A refinement is applied.

### Algorithm

1. **Greyscale conversion**: The image is loaded as a single-channel greyscale image.

2. **Gaussian pre-blur** ($5 \times 5$ kernel): Applied before thresholding to reduce
   sensor noise, preventing individual noisy pixels from creating spurious threshold
   crossings.

3. **Otsu's global thresholding** (`cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU`):
   Otsu's method maximises inter-class variance to automatically find the optimal global
   threshold $T^*$ separating the dark donut foreground from the lighter conveyor
   background.  `BINARY_INV` inverts the result so donuts are white (255) and
   background is black (0).

   $$T^* = \arg\max_{T} \left[ \omega_0(T)\,\omega_1(T)\,\left(\mu_0(T) - \mu_1(T)\right)^2 \right]$$

4. **Sanity check — foreground fraction**: If the Otsu result has fewer than 1% or more
   than 70% foreground pixels (which indicates a failure to find a meaningful boundary,
   e.g. a mostly-dark or mostly-bright image), the script falls back to **adaptive
   Gaussian thresholding** with a large $51 \times 51$ block size suitable for
   conveyor-belt scale objects.

5. **No morphological post-processing**: The output mask is the *raw* thresholding result.
   Roughness is intentional — Stage A's morphological closing/opening, contour fitting,
   and polygon smoothing are designed to handle exactly these kinds of noisy inputs.

### Why Otsu's Thresholding?

- **Unsupervised**: Requires no hand-tuned threshold value; adapts automatically to
  the illumination level of each image.
- **Physically motivated**: The donut body is significantly darker than the bright
  aluminium/belt background, making the intensity histogram strongly bimodal — the
  exact scenario Otsu's method is designed for.
- **Intentionally rough**: Produces masks with jagged boundaries, small satellite blobs,
  and imprecise hole boundaries, which is the correct input for Stage A.

