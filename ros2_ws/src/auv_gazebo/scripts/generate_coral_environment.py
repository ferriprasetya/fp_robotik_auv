#!/usr/bin/env python3
"""Insert a fresh, collision-free coral scatter into the generated Gazebo world."""

from __future__ import annotations

import argparse
import math
import random
import secrets
from pathlib import Path


CORAL_COUNT = 160
FLOOR_LIMIT = 14.0
GROUND_Z = -7.85
REEF_PATCHES = (
    (-10.0, -10.0), (-0.5, -10.8), (10.0, -10.0),
    (-10.8, -0.5), (-10.0, 10.0), (0.5, 10.8),
    (10.0, 10.0), (10.8, 0.5), (-7.5, 5.5), (7.5, -5.5),
)
CORAL_FAMILIES = (
    (1, 2), (3, 4), (5, 16), (6, 15), (7, 21), (8, 23),
    (9, 22), (10, 19), (11, 18), (12, 24), (13, 20), (14, 17),
)
KEEP_OUTS = (
    (3.0, 0.0, 3.2),      # pier inspection approach
    (0.95, 0.0, 2.3),     # initial vehicle position
    (5.2, 2.5, 1.8),      # steel member
)


def valid_position(x: float, y: float, placed: list[tuple[float, float]]) -> bool:
    if abs(x) > FLOOR_LIMIT or abs(y) > FLOOR_LIMIT:
        return False
    if any(math.hypot(x - ox, y - oy) < radius for ox, oy, radius in KEEP_OUTS):
        return False
    return all(math.hypot(x - px, y - py) > 0.48 for px, py in placed)


def coral_models(seed: int) -> str:
    rng = random.Random(seed)
    placed: list[tuple[float, float]] = []
    models: list[str] = []
    patch_count, remainder = divmod(CORAL_COUNT, len(REEF_PATCHES))
    counts = [patch_count] * len(REEF_PATCHES)
    for patch_index in rng.sample(range(len(counts)), remainder):
        counts[patch_index] += 1
    # Let a few patches grow larger and a few stay sparse while preserving the total.
    for _ in range(18):
        donor = rng.choice([i for i, count in enumerate(counts) if count > 6])
        receiver = rng.randrange(len(counts))
        if donor != receiver:
            counts[donor] -= 1
            counts[receiver] += 1

    for patch_index, ((anchor_x, anchor_y), count) in enumerate(zip(REEF_PATCHES, counts)):
        center_x = min(10.6, max(-10.6, anchor_x + rng.gauss(0.0, 0.9)))
        center_y = min(10.6, max(-10.6, anchor_y + rng.gauss(0.0, 0.9)))
        dominant_family, secondary_family = rng.sample(CORAL_FAMILIES, 2)
        satellite_centers = []
        for _ in range(2):
            angle = rng.uniform(-math.pi, math.pi)
            radius = rng.uniform(0.85, 1.5)
            satellite_centers.append((center_x + math.cos(angle) * radius,
                                      center_y + math.sin(angle) * radius))

        for _ in range(count):
            # A dense colony core, two smaller satellites, and a few edge colonies.
            roll = rng.random()
            if roll < 0.56:
                cx, cy, spread = center_x, center_y, 0.47
            elif roll < 0.76:
                cx, cy = satellite_centers[0]
                spread = 0.34
            elif roll < 0.94:
                cx, cy = satellite_centers[1]
                spread = 0.34
            else:
                cx, cy, spread = center_x, center_y, 1.1

            candidate = None
            for current_spread in (spread, spread * 1.5, 0.8, 1.2):
                for _ in range(120):
                    x = rng.gauss(cx, current_spread)
                    y = rng.gauss(cy, current_spread)
                    if valid_position(x, y, placed):
                        candidate = (x, y)
                        break
                if candidate is not None:
                    break
            if candidate is None:
                raise RuntimeError(f"Could not place coral in reef patch {patch_index + 1}")
            x, y = candidate

            placed.append((x, y))
            family_roll = rng.random()
            if family_roll < 0.65:
                family = dominant_family
            elif family_roll < 0.88:
                family = secondary_family
            else:
                family = rng.choice(CORAL_FAMILIES)
            asset_index = rng.choice(family)
            scale = rng.triangular(0.75, 1.8, 1.1)
            yaw = rng.uniform(-math.pi, math.pi)
            name = f"soft_coral_{len(models) + 1:03d}"
            models.append(
                f'''    <model name="{name}">
      <static>true</static>
      <pose>{x:.3f} {y:.3f} {GROUND_Z:.3f} 0 0 {yaw:.3f}</pose>
      <link name="coral">
        <visual name="coral_visual">
          <geometry><mesh><uri>model://soft_coral_set/meshes/coral_{asset_index:02d}.glb</uri><scale>{scale:.3f} {scale:.3f} {scale:.3f}</scale></mesh></geometry>
        </visual>
      </link>
    </model>'''
            )
    if len(models) != CORAL_COUNT:
        raise RuntimeError(f"Placed only {len(models)} of {CORAL_COUNT} coral models")
    return f"    <!-- Random coral build seed: {seed} -->\n" + "\n".join(models)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="Use a repeatable coral layout")
    args = parser.parse_args()

    seed = args.seed if args.seed is not None else secrets.randbits(64)
    source = args.source.read_text(encoding="utf-8")
    marker = "<!-- GENERATED_CORAL_MODELS -->"
    if source.count(marker) != 1:
        raise ValueError(f"Expected exactly one {marker!r} marker in {args.source}")
    result = source.replace(marker, coral_models(seed))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(result, encoding="utf-8", newline="\n")
    print(f"Generated {CORAL_COUNT} coral instances (seed={seed}) at {args.output}")


if __name__ == "__main__":
    main()
