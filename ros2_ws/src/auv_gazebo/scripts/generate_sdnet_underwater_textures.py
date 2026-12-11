#!/usr/bin/env python3
"""Create deterministic underwater variants of SDNET2018 cracked-deck patches."""

from __future__ import annotations

from pathlib import Path
import random

import cv2
import numpy as np


MODEL_ROOT = Path(__file__).resolve().parents[1] / "models"
SOURCE_ROOT = MODEL_ROOT / "concrete_cracks" / "materials"
OUTPUT_ROOT = MODEL_ROOT / "submerged_pier" / "materials"
PATCHES = (
    ("sdnet2018_bridge_deck_cracked_source.jpg", "crack_underwater_01.png", 0.12, 0.25, 0.18),
    ("sdnet2018_bridge_deck_cracked_02_source.jpg", "crack_underwater_02.png", 0.20, 0.50, 0.12),
    ("sdnet2018_bridge_deck_cracked_03_source.jpg", "crack_underwater_03.png", 0.28, 0.75, 0.07),
)


def augment_underwater(image: np.ndarray, seed: int, haze: float, blur_sigma: float, lamp_strength: float) -> np.ndarray:
    """Apply water-like color absorption, veiling light, ROV light, blur, and mild particles."""
    rng = random.Random(seed)
    height, width = image.shape[:2]
    source = image.astype(np.float32)

    # OpenCV stores BGR. Red attenuates fastest in water; blue/green remain stronger.
    source *= np.array([0.88, 0.76, 0.50], dtype=np.float32)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (xx - (width - 1) * 0.48) / width
    ny = (yy - (height - 1) * 0.42) / height
    spotlight = np.exp(-((nx / 0.48) ** 2 + (ny / 0.58) ** 2) * 1.8)
    source *= (0.80 + lamp_strength * spotlight)[..., None]

    # Backscatter adds a soft blue-green veil, varying gently across the small patch.
    veil = np.empty_like(source)
    veil[:] = (112.0, 137.0, 116.0)
    spatial_haze = haze * (0.88 + 0.12 * np.sin(xx / 41.0 + yy / 57.0))
    source = source * (1.0 - spatial_haze[..., None]) + veil * spatial_haze[..., None]

    if blur_sigma > 0:
        source = cv2.GaussianBlur(source, (3, 3), blur_sigma)

    # Sparse, low-opacity suspended particles; keep them subtle at patch scale.
    source_u8 = np.clip(source, 0, 255).astype(np.uint8)
    overlay = source_u8.copy()
    for _ in range(5):
        px = rng.randrange(width)
        py = rng.randrange(height)
        radius = 1 if rng.random() < 0.8 else 2
        cv2.circle(overlay, (px, py), radius, (158, 172, 151), -1, lineType=cv2.LINE_AA)
    particle_alpha = 0.06 + haze * 0.08
    result = cv2.addWeighted(source_u8, 1.0 - particle_alpha, overlay, particle_alpha, 0)
    return result


def generate() -> None:
    for index, (source_name, output_name, haze, blur_sigma, lamp_strength) in enumerate(PATCHES):
        source_path = SOURCE_ROOT / source_name
        image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read SDNET2018 source image: {source_path}")
        if image.shape[:2] != (256, 256):
            raise ValueError(f"Expected an SDNET2018 256x256 patch, got {image.shape[:2]} from {source_path}")
        result = augment_underwater(image, 2018 + index, haze, blur_sigma, lamp_strength)
        output_path = OUTPUT_ROOT / output_name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), result, [cv2.IMWRITE_PNG_COMPRESSION, 9]):
            raise OSError(f"Could not write underwater texture: {output_path}")


if __name__ == "__main__":
    generate()
