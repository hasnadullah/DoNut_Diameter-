"""Core single-image processing function and parallel pipeline execution engine."""

import os
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import cv2
import numpy as np
import pandas as pd

from .config import PipelineConfig, load_config
from .roi import extract_roi
from .enhancement import enhance_image, threshold_hsv, apply_morphology
from .refinement import refine_mask
from .contours import extract_donut_contour_groups
from .measurement import measure_donut_group, draw_overlay_visualizations

def process_single_image(image_path: Path, config: PipelineConfig) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Single-image processing function called by all execution modes.
    Returns (measurements_list, overlay_bgr, refined_mask).
    """
    path_obj = Path(image_path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Input image not found: {path_obj}")

    image = cv2.imread(str(path_obj))
    if image is None or image.size == 0:
        raise ValueError(f"Failed to read image or image is empty: {path_obj}")

    image_name = path_obj.stem

    # 1. ROI Extraction
    roi_result = extract_roi(image, config.roi)

    # 2. Image Preprocessing & Enhancement
    hsv_enhanced = enhance_image(roi_result.cropped_image, config.preprocessing)
    raw_mask = threshold_hsv(hsv_enhanced, config.preprocessing)
    morphed = apply_morphology(raw_mask, config.morphology)

    # 3. Mask Refinement with Hole Preservation
    refined = refine_mask(morphed, config.segmentation, config.morphology)

    # 4. Contour Extraction & Child Hole Linking
    groups = extract_donut_contour_groups(refined, config.segmentation, config.quality_control)

    # 5. Feature Measurement
    results = []
    for idx, group in enumerate(groups, start=1):
        res = measure_donut_group(
            group=group,
            donut_id=idx,
            image_name=image_name,
            orig_x_offset=roi_result.x_offset,
            orig_y_offset=roi_result.y_offset,
            qc_config=config.quality_control,
            pixels_per_mm=config.pixels_per_mm
        )
        results.append(res)

    # 6. Visualization Overlay Generation
    overlay = draw_overlay_visualizations(
        image=image,
        groups=groups,
        results=results,
        x_offset=roi_result.x_offset,
        y_offset=roi_result.y_offset
    )

    return results, overlay, refined

def _worker_process_wrapper(args_tuple: Tuple[str, Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]], Optional[str]]:
    """Picklable top-level worker function for ProcessPoolExecutor / ThreadPoolExecutor."""
    image_path_str, config_dict = args_tuple
    path_obj = Path(image_path_str)
    try:
        cfg = load_config(overrides=config_dict)
        results, overlay, refined = process_single_image(path_obj, cfg)

        out_dir = Path(cfg.output_dir)
        overlays_dir = out_dir / "overlays"
        masks_dir = out_dir / "masks"
        overlays_dir.mkdir(parents=True, exist_ok=True)
        masks_dir.mkdir(parents=True, exist_ok=True)

        if overlay is not None:
            cv2.imwrite(str(overlays_dir / f"{path_obj.stem}.png"), overlay)
        if refined is not None:
            cv2.imwrite(str(masks_dir / f"{path_obj.stem}.png"), refined)

        return image_path_str, results, None
    except Exception as exc:
        return image_path_str, [], f"Error processing {path_obj.name}: {str(exc)}"

def run_pipeline(
    input_dir: str,
    output_dir: str,
    config: PipelineConfig,
    execution_mode: Optional[str] = None,
    workers: Optional[int] = None
) -> List[Dict[str, Any]]:
    """Runs the donut detection pipeline across a directory of images."""
    mode = execution_mode or config.execution.mode
    max_workers = workers or config.execution.workers

    in_path = Path(input_dir)
    out_path = Path(output_dir)

    if not in_path.exists():
        raise FileNotFoundError(f"Input directory does not exist: {in_path}")

    # Discover images
    valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    image_paths = sorted([p for p in in_path.glob("*") if p.suffix.lower() in valid_exts])

    if not image_paths:
        print(f"Warning: No valid images found in input directory '{in_path}'")
        out_path.mkdir(parents=True, exist_ok=True)
        csv_file = out_path / "measurements.csv"
        pd.DataFrame().to_csv(csv_file, index=False)
        return []

    out_path.mkdir(parents=True, exist_ok=True)

    config_dict = {
        "execution_mode": mode,
        "workers": max_workers,
        "input_dir": str(in_path),
        "output_dir": str(out_path)
    }

    all_results: List[Dict[str, Any]] = []

    if mode == "sequential" or len(image_paths) == 1:
        for p in image_paths:
            _, results, err = _worker_process_wrapper((str(p), config_dict))
            if err:
                print(f"[Error] {err}")
            else:
                all_results.extend(results)

    elif mode == "thread":
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            tasks = [(str(p), config_dict) for p in image_paths]
            futures = {executor.submit(_worker_process_wrapper, t): t[0] for t in tasks}
            for future in as_completed(futures):
                _, results, err = future.result()
                if err:
                    print(f"[Thread Error] {err}")
                else:
                    all_results.extend(results)

    elif mode == "process":
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            tasks = [(str(p), config_dict) for p in image_paths]
            futures = {executor.submit(_worker_process_wrapper, t): t[0] for t in tasks}
            for future in as_completed(futures):
                _, results, err = future.result()
                if err:
                    print(f"[Process Error] {err}")
                else:
                    all_results.extend(results)

    else:
        raise ValueError(f"Unsupported execution mode: '{mode}'")

    # Sort results deterministically by image_name, then donut_id
    all_results.sort(key=lambda r: (r["image_name"], r["donut_id"]))

    csv_file = out_path / "measurements.csv"
    if all_results:
        df = pd.DataFrame(all_results)
        df.to_csv(csv_file, index=False)
    else:
        pd.DataFrame().to_csv(csv_file, index=False)

    return all_results
