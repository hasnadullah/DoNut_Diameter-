"""Deterministic synthetic data generator for automated testing and benchmarking."""

import json
from pathlib import Path
from typing import List, Dict, Any, Tuple
import cv2
import numpy as np

def generate_synthetic_image(
    image_id: int,
    seed: int = 42,
    width: int = 1024,
    height: int = 768,
    num_donuts: int = 3,
    touching: bool = False,
    include_solid_circle: bool = False,
    include_border_object: bool = False,
    noise_level: float = 10.0,
    uneven_lighting: bool = True
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Generates a synthetic conveyor belt image with donuts and ground-truth metadata."""
    rng = np.random.RandomState(seed + image_id)

    # Base conveyor belt background (metallic gray with subtle texture)
    bg_val = rng.randint(90, 140)
    image = np.full((height, width, 3), bg_val, dtype=np.uint8)

    # Add conveyor belt lines/texture
    for y in range(0, height, 40):
        cv2.line(image, (0, y), (width, y), (bg_val - 15, bg_val - 15, bg_val - 15), 2)

    # Metal side brackets
    cv2.rectangle(image, (0, 0), (int(width * 0.07), height), (50, 50, 50), -1)
    cv2.rectangle(image, (int(width * 0.98), 0), (width, height), (50, 50, 50), -1)

    ground_truth_objects = []

    # Position calculations
    y_min, y_max = int(height * 0.1), int(height * 0.75)
    x_min, x_max = int(width * 0.12), int(width * 0.90)

    center_points = []
    if touching and num_donuts >= 2:
        cx1 = rng.randint(x_min + 100, x_max - 200)
        cy1 = rng.randint(y_min + 100, y_max - 100)
        r_outer1 = rng.randint(35, 55)
        r_outer2 = rng.randint(35, 55)
        # Place touching centers
        cx2 = cx1 + int((r_outer1 + r_outer2) * 0.85)
        cy2 = cy1 + int(rng.choice([-1, 1]) * (r_outer1 + r_outer2) * 0.2)
        center_points.extend([(cx1, cy1, r_outer1), (cx2, cy2, r_outer2)])
        for _ in range(num_donuts - 2):
            cx = rng.randint(x_min + 50, x_max - 50)
            cy = rng.randint(y_min + 50, y_max - 50)
            r = rng.randint(35, 55)
            center_points.append((cx, cy, r))
    else:
        for _ in range(num_donuts):
            cx = rng.randint(x_min + 50, x_max - 50)
            cy = rng.randint(y_min + 50, y_max - 50)
            r = rng.randint(35, 55)
            center_points.append((cx, cy, r))

    donut_id = 1
    for cx, cy, r_outer in center_points[:num_donuts]:
        r_inner = int(r_outer * rng.uniform(0.3, 0.5))
        has_hole = True

        # Golden-brown donut color (BGR)
        color_bgr = (rng.randint(40, 80), rng.randint(120, 170), rng.randint(180, 230))

        # Draw outer circle/ellipse
        axis_major = r_outer + rng.randint(-3, 4)
        axis_minor = r_outer + rng.randint(-3, 4)
        angle = rng.randint(0, 180)

        # Cast shadow
        cv2.ellipse(image, (cx + 5, cy + 5), (axis_major, axis_minor), angle, 0, 360, (40, 40, 40), -1)
        # Draw donut body
        cv2.ellipse(image, (cx, cy), (axis_major, axis_minor), angle, 0, 360, color_bgr, -1)
        # Draw hole (inner background)
        if has_hole:
            hole_color = (bg_val, bg_val, bg_val)
            cv2.circle(image, (cx, cy), r_inner, hole_color, -1)

        gt_outer_dia = 2.0 * np.sqrt(axis_major * axis_minor)
        gt_hole_dia = 2.0 * r_inner if has_hole else 0.0

        ground_truth_objects.append({
            "donut_id": donut_id,
            "center_x": cx,
            "center_y": cy,
            "outer_diameter_px": round(float(gt_outer_dia), 2),
            "hole_diameter_px": round(float(gt_hole_dia), 2),
            "has_hole": has_hole,
            "is_distractor": False
        })
        donut_id += 1

    # Optional solid circle distractor
    if include_solid_circle:
        cx = rng.randint(x_min + 50, x_max - 50)
        cy = rng.randint(y_min + 50, y_max - 50)
        r_outer = rng.randint(30, 45)
        color_bgr = (rng.randint(40, 80), rng.randint(120, 170), rng.randint(180, 230))
        cv2.circle(image, (cx, cy), r_outer, color_bgr, -1)
        ground_truth_objects.append({
            "donut_id": donut_id,
            "center_x": cx,
            "center_y": cy,
            "outer_diameter_px": round(float(2 * r_outer), 2),
            "hole_diameter_px": 0.0,
            "has_hole": False,
            "is_distractor": True
        })
        donut_id += 1

    # Optional border-touching object
    if include_border_object:
        cx = 5  # Right on left border
        cy = rng.randint(100, height - 100)
        r_outer = 40
        cv2.circle(image, (cx, cy), r_outer, (50, 140, 200), -1)

    # Uneven lighting gradient
    if uneven_lighting:
        X, Y = np.meshgrid(np.linspace(0, 1, width), np.linspace(0, 1, height))
        vignette = 1.0 - 0.3 * ((X - 0.5)**2 + (Y - 0.5)**2)
        image = np.clip(image * vignette[:, :, None], 0, 255).astype(np.uint8)

    # Gaussian noise
    if noise_level > 0:
        noise = rng.normal(0, noise_level, image.shape)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    metadata = {
        "image_id": image_id,
        "image_name": f"synthetic_{image_id:04d}",
        "width": width,
        "height": height,
        "expected_count": len([o for o in ground_truth_objects if not o["is_distractor"]]),
        "objects": ground_truth_objects
    }

    return image, metadata

def generate_synthetic_dataset(output_dir: str, count: int = 100, seed: int = 42) -> List[str]:
    """Generates a dataset of synthetic images and ground-truth metadata JSON files."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    meta_path = out_path / "metadata"
    meta_path.mkdir(parents=True, exist_ok=True)

    generated_paths = []
    for i in range(1, count + 1):
        # Vary synthetic conditions deterministically
        touching = (i % 4 == 0)
        include_solid = (i % 5 == 0)
        include_border = (i % 7 == 0)
        num_donuts = (i % 4) + 1

        img, meta = generate_synthetic_image(
            image_id=i,
            seed=seed,
            num_donuts=num_donuts,
            touching=touching,
            include_solid_circle=include_solid,
            include_border_object=include_border
        )

        img_file = out_path / f"synthetic_{i:04d}.jpg"
        meta_file = meta_path / f"synthetic_{i:04d}.json"

        cv2.imwrite(str(img_file), img)
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        generated_paths.append(str(img_file))

    return generated_paths

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Synthetic Donut Dataset Generator")
    parser.add_argument("--output", default="data/synthetic", help="Output directory")
    parser.add_argument("--count", type=int, default=100, help="Number of images to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    print(f"Generating {args.count} synthetic images in '{args.output}' (seed={args.seed})...")
    paths = generate_synthetic_dataset(args.output, args.count, args.seed)
    print(f"Successfully generated {len(paths)} images.")
