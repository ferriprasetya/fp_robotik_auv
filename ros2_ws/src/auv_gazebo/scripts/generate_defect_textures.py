#!/usr/bin/env python3
"""Create small, deterministic PBR albedo maps using only Python stdlib."""

from __future__ import annotations

import random
import struct
import zlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "models"
SIZE = 512


def _png_chunk(tag: bytes, content: bytes) -> bytes:
    return struct.pack(">I", len(content)) + tag + content + struct.pack(">I", zlib.crc32(tag + content) & 0xFFFFFFFF)


def save_png(path: Path, pixels: list[tuple[int, int, int]]) -> None:
    raw = b"".join(b"\x00" + bytes(channel for pixel in pixels[y * SIZE:(y + 1) * SIZE] for channel in pixel) for y in range(SIZE))
    header = struct.pack(">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", header) + _png_chunk(b"IDAT", zlib.compress(raw, 7)) + _png_chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def coarse_field(seed: int, cells: int = 33) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.uniform(-1.0, 1.0) for _ in range(cells)] for _ in range(cells)]


def sample_field(field: list[list[float]], x: float, y: float) -> float:
    cells = len(field)
    gx = x * (cells - 1)
    gy = y * (cells - 1)
    x0, y0 = int(gx), int(gy)
    x1, y1 = min(x0 + 1, cells - 1), min(y0 + 1, cells - 1)
    fx, fy = gx - x0, gy - y0
    top = field[y0][x0] * (1 - fx) + field[y0][x1] * fx
    bottom = field[y1][x0] * (1 - fx) + field[y1][x1] * fx
    return top * (1 - fy) + bottom * fy


def concrete_texture() -> None:
    field = coarse_field(1801)
    rng = random.Random(1802)
    pixels = []
    for y in range(SIZE):
        for x in range(SIZE):
            cloud = sample_field(field, x / (SIZE - 1), y / (SIZE - 1))
            grain = rng.uniform(-12.0, 12.0)
            sediment = max(0.0, (y / SIZE - 0.55) * 18.0)
            shade = max(0, min(255, round(128 + cloud * 17 + grain - sediment)))
            pixels.append((shade, max(0, shade - 2), max(0, shade - 7)))
    save_png(ROOT / "submerged_pier" / "materials" / "concrete_albedo.png", pixels)


def steel_texture() -> None:
    field = coarse_field(2901)
    rng = random.Random(2902)
    blobs = []
    for _ in range(34):
        blobs.append((rng.random(), rng.random(), rng.uniform(0.018, 0.09), rng.uniform(0.025, 0.17), rng.uniform(0.35, 1.0)))
    pixels = []
    for y in range(SIZE):
        for x in range(SIZE):
            u, v = x / SIZE, y / SIZE
            weathering = 0.0
            for cx, cy, rx, ry, weight in blobs:
                dx = min(abs(u - cx), 1.0 - abs(u - cx))
                dy = v - cy
                distance = (dx / rx) ** 2 + (dy / ry) ** 2
                if distance < 1.0:
                    weathering = max(weathering, weight * (1.0 - distance) ** 0.35)
            grain = sample_field(field, u, v) * 11.0 + rng.uniform(-7.0, 7.0)
            if weathering > 0.08:
                pixels.append((min(255, round(95 + 105 * weathering + grain)), max(0, round(105 - 54 * weathering + grain * 0.5)), max(0, round(108 - 78 * weathering + grain * 0.3))))
            else:
                tone = round(120 + grain)
                pixels.append((max(0, tone - 14), max(0, tone - 4), min(255, tone + 2)))
    save_png(ROOT / "steel_pile" / "materials" / "steel_albedo.png", pixels)


if __name__ == "__main__":
    concrete_texture()
    steel_texture()
