#!/usr/bin/env python3
"""Generate deterministic, local OBJ decals for the submerged pier assets."""

from __future__ import annotations

import math
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "models"


class ObjMesh:
    def __init__(self) -> None:
        self.vertices: list[tuple[float, float, float]] = []
        self.faces: list[tuple[int, int, int]] = []

    def add_surface_polygon(
        self,
        points: list[tuple[float, float]],
        radius: float,
        thickness_offset: float,
    ) -> None:
        """Triangulate a polygon in unwrapped (arc length, z) coordinates."""
        if len(points) < 3:
            return
        center_s = sum(point[0] for point in points) / len(points)
        center_z = sum(point[1] for point in points) / len(points)
        center_index = len(self.vertices) + 1
        self.vertices.append(self._surface_point(center_s, center_z, radius + thickness_offset))
        ring_start = len(self.vertices) + 1
        self.vertices.extend(
            self._surface_point(s, z, radius + thickness_offset) for s, z in points
        )
        for index in range(len(points)):
            a = ring_start + index
            b = ring_start + ((index + 1) % len(points))
            self.faces.append((center_index, a, b))

    @staticmethod
    def _surface_point(s: float, z: float, radius: float) -> tuple[float, float, float]:
        theta = s / radius
        return (radius * math.cos(theta), radius * math.sin(theta), z)

    def add_crack(self, points: list[tuple[float, float]], width: float, radius: float) -> None:
        """Create a narrow branching line as a sequence of curved surface quads."""
        left: list[tuple[float, float]] = []
        right: list[tuple[float, float]] = []
        half = width / 2
        for index, (s, z) in enumerate(points):
            before = points[max(0, index - 1)]
            after = points[min(len(points) - 1, index + 1)]
            ds, dz = after[0] - before[0], after[1] - before[1]
            length = max(math.hypot(ds, dz), 1e-6)
            ns, nz = -dz / length, ds / length
            left.append((s + ns * half, z + nz * half))
            right.append((s - ns * half, z - nz * half))
        for index in range(len(points) - 1):
            self.add_quad_on_surface(
                left[index], right[index], right[index + 1], left[index + 1], radius
            )

    def add_quad_on_surface(
        self,
        a: tuple[float, float],
        b: tuple[float, float],
        c: tuple[float, float],
        d: tuple[float, float],
        radius: float,
    ) -> None:
        start = len(self.vertices) + 1
        self.vertices.extend(self._surface_point(s, z, radius) for s, z in (a, b, c, d))
        self.faces.extend(((start, start + 1, start + 2), (start, start + 2, start + 3)))

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as output:
            output.write("# Deterministic procedural surface decal; dimensions are metres.\n")
            for x, y, z in self.vertices:
                output.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
            for face in self.faces:
                output.write(f"f {face[0]} {face[1]} {face[2]}\n")


def write_visual_model(model_name: str, link_name: str, visuals: list[str]) -> None:
    """Write camera-readable decals as lit SDF primitives, avoiding mesh shader defaults."""
    lines = [
        '<?xml version="1.0"?>',
        '<sdf version="1.9">',
        f'  <model name="{model_name}">',
        '    <static>true</static>',
        f'    <link name="{link_name}">',
        *visuals,
        '    </link>',
        '  </model>',
        '</sdf>',
        '',
    ]
    (ROOT / model_name / "model.sdf").write_text("\n".join(lines), encoding="utf-8")


def box_decal(name: str, pose: tuple[float, float, float, float, float],
              size: tuple[float, float, float], color: tuple[float, float, float]) -> str:
    x, y, z, roll, yaw = pose
    sx, sy, sz = size
    r, g, b = color
    return (
        f'      <visual name="{name}"><pose>{x:.5f} {y:.5f} {z:.5f} {roll:.5f} 0 {yaw:.5f}</pose>'
        f'<geometry><box><size>{sx:.5f} {sy:.5f} {sz:.5f}</size></box></geometry>'
        f'<material><ambient>{r * 0.55:.3f} {g * 0.55:.3f} {b * 0.55:.3f} 1</ambient>'
        f'<diffuse>{r:.3f} {g:.3f} {b:.3f} 1</diffuse>'
        '<specular>0.01 0.01 0.01 1</specular></material></visual>'
    )


def surface_box_decal(name: str, theta: float, radius: float, z: float,
                      width: float, height: float, color: tuple[float, float, float]) -> str:
    x, y = radius * math.cos(theta), radius * math.sin(theta)
    # yaw aligns the box's thin x-axis with the local radial direction.
    r, g, b = color
    return (
        f'      <visual name="{name}"><pose>{x:.5f} {y:.5f} {z:.5f} 0 0 {theta:.5f}</pose>'
        f'<geometry><box><size>0.02000 {width:.5f} {height:.5f}</size></box></geometry>'
        f'<material><ambient>{r * 0.55:.3f} {g * 0.55:.3f} {b * 0.55:.3f} 1</ambient>'
        f'<diffuse>{r:.3f} {g:.3f} {b:.3f} 1</diffuse>'
        '<specular>0.01 0.01 0.01 1</specular></material></visual>'
    )


def generate_cracks() -> None:
    mesh = ObjMesh()
    decal_visuals: list[str] = []
    rng = random.Random(72)
    radius = 0.556
    for theta_center, z_center, length in ((math.pi, 0.36, 0.82), (2.35, -0.92, 0.62), (3.72, -2.12, 0.73)):
        s_center = theta_center * radius
        count = 38
        path = []
        for index in range(count):
            t = index / (count - 1)
            s = s_center + (t - 0.5) * length + 0.025 * math.sin(t * 19.0 + z_center)
            z = z_center + (t - 0.5) * 0.85 + 0.055 * math.sin(t * 15.0 + 0.7) + rng.uniform(-0.012, 0.012)
            path.append((s, z))
        mesh.add_crack(path, 0.014, radius)
        paths = [(path, 0.014)]
        # Short offshoots make the cracks branched instead of straight painted lines.
        for branch_t, direction in ((0.30, -1.0), (0.63, 1.0)):
            start_i = round(branch_t * (count - 1))
            start = path[start_i]
            branch = [
                (start[0] + direction * step * 0.012, start[1] + step * 0.022 + 0.012 * math.sin(step))
                for step in range(22)
            ]
            mesh.add_crack(branch, 0.009, radius)
            paths.append((branch, 0.009))
        for line, width in paths:
            for start, end in zip(line, line[1:]):
                ds, dz = end[0] - start[0], end[1] - start[1]
                mid_s, mid_z = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
                # Follow the cylinder: local X is radial, local Y is tangent.
                theta = mid_s / radius
                decal_radius = 0.558
                x = decal_radius * math.cos(theta)
                y = decal_radius * math.sin(theta)
                length = math.hypot(ds, dz) + 0.006
                # After yaw=theta, local +Z tilts along the s/z path by this roll.
                roll = math.atan2(-ds, dz)
                decal_visuals.append(box_decal(
                    f"crack_{len(decal_visuals):03d}",
                    (x, y, mid_z, roll, theta),
                    (0.014, width, length),
                    (0.055, 0.040, 0.026),
                ))
    mesh.write(ROOT / "concrete_cracks" / "meshes" / "cracks.obj")
    write_visual_model("concrete_cracks", "crack_decals", decal_visuals)


def add_irregular_patch(mesh: ObjMesh, rng: random.Random, theta: float, z: float,
                        width: float, height: float, radius: float, phase: float) -> None:
    points = []
    count = 18
    for index in range(count):
        angle = 2 * math.pi * index / count
        wobble = 0.78 + 0.22 * rng.random()
        s = theta * radius + math.cos(angle + phase) * width * 0.5 * wobble
        zz = z + math.sin(angle + phase) * height * 0.5 * wobble
        points.append((s, zz))
    mesh.add_surface_polygon(points, radius, 0.004)


def generate_biofouling() -> None:
    mesh = ObjMesh()
    decals: list[str] = []
    rng = random.Random(91)
    for patch_index, (theta, z, width, height) in enumerate((
        (math.pi, -1.25, 0.30, 0.48), (math.pi, -2.75, 0.38, 0.55),
        (0.9, -0.55, 0.28, 0.40), (4.1, 0.75, 0.24, 0.34),
        (2.2, -1.85, 0.25, 0.36), (5.4, -2.85, 0.30, 0.42),
    )):
        add_irregular_patch(mesh, rng, theta, z, width, height, 0.556, rng.random() * 6.28)
        for piece in range(7):
            t = (piece - 3) / 3
            jitter = rng.uniform(-0.045, 0.045)
            piece_width = width * rng.uniform(0.22, 0.40)
            piece_height = height * rng.uniform(0.22, 0.36)
            decals.append(surface_box_decal(
                f"biofouling_{patch_index:02d}_{piece:02d}", theta, 0.557,
                z + t * height * 0.28 + jitter, piece_width, piece_height,
                (0.11, 0.48, 0.035),
            ))
    mesh.write(ROOT / "marine_biofouling" / "meshes" / "algae.obj")
    write_visual_model("marine_biofouling", "growth_decals", decals)


def generate_corrosion() -> None:
    mesh = ObjMesh()
    decals: list[str] = []
    rng = random.Random(113)
    # Steel pile local radius is 0.14 m and its pose is in the world file.
    for patch_index, (theta, z, width, height) in enumerate((
        (-2.4, -1.1, 0.34, 0.75), (-2.2, 0.25, 0.30, 0.56),
        (0.6, 0.8, 0.28, 0.5), (1.6, -0.45, 0.38, 0.68),
    )):
        add_irregular_patch(mesh, rng, theta, z, width, height, 0.144, rng.random() * 6.28)
        for piece in range(8):
            t = (piece - 3.5) / 3.5
            jitter = rng.uniform(-0.035, 0.035)
            piece_width = width * rng.uniform(0.24, 0.42)
            piece_height = height * rng.uniform(0.20, 0.32)
            decals.append(surface_box_decal(
                f"corrosion_{patch_index:02d}_{piece:02d}", theta, 0.149,
                z + t * height * 0.27 + jitter, piece_width, piece_height,
                (0.78, 0.22, 0.025),
            ))
    mesh.write(ROOT / "steel_corrosion" / "meshes" / "rust.obj")
    write_visual_model("steel_corrosion", "rust_decals", decals)


if __name__ == "__main__":
    generate_cracks()
    generate_biofouling()
    generate_corrosion()
