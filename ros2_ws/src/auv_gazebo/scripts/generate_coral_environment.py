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


SITE_PROFILES = {
    "submerged_pier": {
        "coral_count": CORAL_COUNT,
        "floor_limit": FLOOR_LIMIT,
        "ground_z": GROUND_Z,
        "patch_clamp": 10.6,
        "patch_jitter": 0.9,
        "sat_radius": (0.85, 1.5),
        "spread_scale": 1.0,
        "min_spacing": 0.48,
        "scale_range": (0.75, 1.8, 1.1),
        "reef_patches": REEF_PATCHES,
        "keep_outs": KEEP_OUTS,
    },
    "oil_rig": {
        "coral_count": 200,
        "floor_limit": 52.0,
        "ground_z": -40.15,
        "patch_clamp": 44.0,
        "patch_jitter": 2.2,
        "sat_radius": (2.0, 4.0),
        "spread_scale": 2.5,
        "min_spacing": 1.0,
        "scale_range": (1.2, 2.8, 1.8),
        "reef_patches": (
            (-24.0, -22.0), (-24.0, -4.0), (-24.0, 14.0),
            (-8.0, -24.0), (-6.0, 0.0), (-8.0, 24.0),
            (8.0, -24.0), (6.0, -4.0), (10.0, 26.0),
            (24.0, -20.0), (24.0, 2.0), (24.0, 20.0),
        ),
        "keep_outs": (
            (-17.5, -31.5, 3.0), (-17.5, -9.0, 3.0), (-17.5, 9.0, 3.0), (-17.5, 31.5, 3.0),
            (17.5, -31.5, 3.0), (17.5, -9.0, 3.0), (17.5, 9.0, 3.0), (17.5, 31.5, 3.0),
            (6.0, 19.0, 6.0),  # conductor pipe bay
        ),
    },
}


def valid_position(
    x: float,
    y: float,
    placed: list[tuple[float, float]],
    *,
    floor_limit: float = FLOOR_LIMIT,
    keep_outs: tuple[tuple[float, float, float], ...] = KEEP_OUTS,
    min_spacing: float = 0.48,
) -> bool:
    if abs(x) > floor_limit or abs(y) > floor_limit:
        return False
    if any(math.hypot(x - ox, y - oy) < radius for ox, oy, radius in keep_outs):
        return False
    return all(math.hypot(x - px, y - py) > min_spacing for px, py in placed)


def coral_models(seed: int, site: str = "submerged_pier") -> str:
    profile = SITE_PROFILES[site]
    coral_count: int = profile["coral_count"]
    floor_limit: float = profile["floor_limit"]
    ground_z: float = profile["ground_z"]
    patch_clamp: float = profile["patch_clamp"]
    patch_jitter: float = profile["patch_jitter"]
    sat_lo, sat_hi = profile["sat_radius"]
    spread_scale: float = profile["spread_scale"]
    min_spacing: float = profile["min_spacing"]
    scale_lo, scale_hi, scale_mode = profile["scale_range"]
    reef_patches = profile["reef_patches"]
    keep_outs = profile["keep_outs"]

    rng = random.Random(seed)
    placed: list[tuple[float, float]] = []
    models: list[str] = []
    patch_count, remainder = divmod(coral_count, len(reef_patches))
    counts = [patch_count] * len(reef_patches)
    for patch_index in rng.sample(range(len(counts)), remainder):
        counts[patch_index] += 1
    # Let a few patches grow larger and a few stay sparse while preserving the total.
    for _ in range(18):
        donor = rng.choice([i for i, count in enumerate(counts) if count > 6])
        receiver = rng.randrange(len(counts))
        if donor != receiver:
            counts[donor] -= 1
            counts[receiver] += 1

    for patch_index, ((anchor_x, anchor_y), count) in enumerate(zip(reef_patches, counts)):
        center_x = min(patch_clamp, max(-patch_clamp, anchor_x + rng.gauss(0.0, patch_jitter)))
        center_y = min(patch_clamp, max(-patch_clamp, anchor_y + rng.gauss(0.0, patch_jitter)))
        dominant_family, secondary_family = rng.sample(CORAL_FAMILIES, 2)
        satellite_centers = []
        for _ in range(2):
            angle = rng.uniform(-math.pi, math.pi)
            radius = rng.uniform(sat_lo, sat_hi)
            satellite_centers.append((center_x + math.cos(angle) * radius,
                                      center_y + math.sin(angle) * radius))

        for _ in range(count):
            # A dense colony core, two smaller satellites, and a few edge colonies.
            roll = rng.random()
            if roll < 0.56:
                cx, cy, spread = center_x, center_y, 0.47 * spread_scale
            elif roll < 0.76:
                cx, cy = satellite_centers[0]
                spread = 0.34 * spread_scale
            elif roll < 0.94:
                cx, cy = satellite_centers[1]
                spread = 0.34 * spread_scale
            else:
                cx, cy, spread = center_x, center_y, 1.1 * spread_scale

            candidate = None
            for current_spread in (spread, spread * 1.5, 0.8 * spread_scale, 1.2 * spread_scale):
                for _ in range(120):
                    x = rng.gauss(cx, current_spread)
                    y = rng.gauss(cy, current_spread)
                    if valid_position(
                        x, y, placed,
                        floor_limit=floor_limit, keep_outs=keep_outs, min_spacing=min_spacing,
                    ):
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
            scale = rng.triangular(scale_lo, scale_hi, scale_mode)
            yaw = rng.uniform(-math.pi, math.pi)
            name = f"soft_coral_{len(models) + 1:03d}"
            models.append(
                f'''    <model name="{name}">
      <static>true</static>
      <pose>{x:.3f} {y:.3f} {ground_z:.3f} 0 0 {yaw:.3f}</pose>
      <link name="coral">
        <visual name="coral_visual">
          <geometry><mesh><uri>model://soft_coral_set/meshes/coral_{asset_index:02d}.glb</uri><scale>{scale:.3f} {scale:.3f} {scale:.3f}</scale></mesh></geometry>
        </visual>
      </link>
    </model>'''
            )
    if len(models) != coral_count:
        raise RuntimeError(f"Placed only {len(models)} of {coral_count} coral models")
    return f"    <!-- Random coral build seed: {seed} (site={site}) -->\n" + "\n".join(models)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--site", choices=sorted(SITE_PROFILES.keys()), default="submerged_pier")
    parser.add_argument("--seed", type=int, help="Use a repeatable coral layout")
    args = parser.parse_args()

    seed = args.seed if args.seed is not None else secrets.randbits(64)
    source = args.source.read_text(encoding="utf-8")
    marker = "<!-- GENERATED_CORAL_MODELS -->"
    if source.count(marker) != 1:
        raise ValueError(f"Expected exactly one {marker!r} marker in {args.source}")
    result = source.replace(marker, coral_models(seed, site=args.site))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(result, encoding="utf-8", newline="\n")
    print(f"Generated {SITE_PROFILES[args.site]['coral_count']} coral instances (site={args.site}, seed={seed}) at {args.output}")


if __name__ == "__main__":
    main()
