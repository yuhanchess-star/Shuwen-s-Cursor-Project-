"""
Procedural wilderness terrain generator.

Builds a 2D grid with Perlin-style elevation noise, rocky obstacles,
and a winding dirt trail from start to goal.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Optional, Tuple

import numpy as np

from config import (
    ELEVATION_MAX,
    ELEVATION_MIN,
    GRID_HEIGHT,
    GRID_WIDTH,
    ROCK_DENSITY,
    TRAIL_WIDTH,
    TRAIL_WINDINESS,
)


class CellType(IntEnum):
    GRASS = 0
    TRAIL = 1
    ROCK = 2
    WATER = 3


@dataclass
class TerrainCell:
    """Single grid cell with type, elevation, and traversability."""

    cell_type: CellType = CellType.GRASS
    elevation: float = 0.0
    traversable: bool = True


@dataclass
class WildernessEnvironment:
    """Complete wilderness map with terrain, trail, and metadata."""

    width: int = GRID_WIDTH
    height: int = GRID_HEIGHT
    cells: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=object))
    trail_path: List[Tuple[float, float]] = field(default_factory=list)
    start: Tuple[float, float] = (0.0, 0.0)
    goal: Tuple[float, float] = (0.0, 0.0)
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if self.cells.size == 0:
            self.generate()

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def generate(self, seed: Optional[int] = None) -> None:
        """Build terrain, trail, and obstacles from scratch."""
        if seed is not None:
            self.seed = seed
        rng = random.Random(self.seed)

        self.cells = np.empty((self.height, self.width), dtype=object)
        for y in range(self.height):
            for x in range(self.width):
                self.cells[y, x] = TerrainCell()

        self._generate_elevation(rng)
        self._generate_water_patches(rng)
        self.trail_path = self._generate_trail(rng)
        self._mark_trail_cells()
        self._scatter_rocks(rng)
        self._set_start_goal()

    def _generate_elevation(self, rng: random.Random) -> None:
        """Layered value noise for uneven wilderness elevation."""
        base = self._value_noise_grid(octaves=4, scale=0.08, rng=rng)
        detail = self._value_noise_grid(octaves=2, scale=0.2, rng=rng) * 0.25
        combined = np.clip(base + detail, 0.0, 1.0)

        for y in range(self.height):
            for x in range(self.width):
                cell: TerrainCell = self.cells[y, x]
                cell.elevation = (
                    ELEVATION_MIN + combined[y, x] * (ELEVATION_MAX - ELEVATION_MIN)
                )

    def _value_noise_grid(
        self, octaves: int, scale: float, rng: random.Random
    ) -> np.ndarray:
        """Simple fractal value noise on the grid."""
        grid = np.zeros((self.height, self.width), dtype=np.float64)
        amplitude = 1.0
        frequency = 1.0
        total_amplitude = 0.0

        for _ in range(octaves):
            layer = self._single_octave_noise(scale * frequency, rng)
            grid += layer * amplitude
            total_amplitude += amplitude
            amplitude *= 0.5
            frequency *= 2.0

        if total_amplitude > 0:
            grid /= total_amplitude
        return grid

    def _single_octave_noise(
        self, scale: float, rng: random.Random
    ) -> np.ndarray:
        """Bilinear-interpolated random lattice noise."""
        lattice_w = max(2, int(self.width * scale) + 2)
        lattice_h = max(2, int(self.height * scale) + 2)
        lattice = np.array(
            [[rng.random() for _ in range(lattice_w)] for _ in range(lattice_h)]
        )

        grid = np.zeros((self.height, self.width), dtype=np.float64)
        for y in range(self.height):
            for x in range(self.width):
                fx = x * scale
                fy = y * scale
                ix = int(fx)
                iy = int(fy)
                tx = fx - ix
                ty = fy - iy

                ix1 = min(ix + 1, lattice_w - 1)
                iy1 = min(iy + 1, lattice_h - 1)

                v00 = lattice[iy, ix]
                v10 = lattice[iy, ix1]
                v01 = lattice[iy1, ix]
                v11 = lattice[iy1, ix1]

                sx = tx * tx * (3 - 2 * tx)
                sy = ty * ty * (3 - 2 * ty)
                v0 = v00 + sx * (v10 - v00)
                v1 = v01 + sx * (v11 - v01)
                grid[y, x] = v0 + sy * (v1 - v0)

        return grid

    def _generate_water_patches(self, rng: random.Random) -> None:
        """Place low-elevation water in valleys."""
        threshold = ELEVATION_MIN + 0.12 * (ELEVATION_MAX - ELEVATION_MIN)
        for y in range(self.height):
            for x in range(self.width):
                cell: TerrainCell = self.cells[y, x]
                if cell.elevation < threshold and rng.random() < 0.6:
                    cell.cell_type = CellType.WATER
                    cell.traversable = False

    def _generate_trail(self, rng: random.Random) -> List[Tuple[float, float]]:
        """
        Generate a winding path from west edge to east edge using
        biased random walk with Perlin-like heading perturbation.
        """
        start_y = rng.uniform(self.height * 0.25, self.height * 0.75)
        x, y = 2.0, start_y
        path: List[Tuple[float, float]] = [(x, y)]
        heading = 0.0  # radians, 0 = east

        max_steps = self.width * 4
        for _ in range(max_steps):
            if x >= self.width - 3:
                break

            # Bias toward east with sinusoidal windiness
            heading += rng.uniform(-TRAIL_WINDINESS, TRAIL_WINDINESS)
            heading = heading * 0.7  # dampen drift

            # Gentle vertical pull toward map center
            center_pull = (self.height / 2 - y) * 0.002
            heading += center_pull

            step = 0.8 + rng.uniform(-0.1, 0.1)
            x += math.cos(heading) * step + 0.6  # eastward bias
            y += math.sin(heading) * step

            x = float(np.clip(x, 1, self.width - 2))
            y = float(np.clip(y, 2, self.height - 3))
            path.append((x, y))

        path.append((self.width - 2.0, path[-1][1]))
        return self._smooth_path(path)

    def _smooth_path(
        self, path: List[Tuple[float, float]], window: int = 3
    ) -> List[Tuple[float, float]]:
        """Moving-average smoothing for a natural trail curve."""
        if len(path) <= window:
            return path
        smoothed: List[Tuple[float, float]] = []
        half = window // 2
        for i in range(len(path)):
            lo = max(0, i - half)
            hi = min(len(path), i + half + 1)
            sx = sum(p[0] for p in path[lo:hi]) / (hi - lo)
            sy = sum(p[1] for p in path[lo:hi]) / (hi - lo)
            smoothed.append((sx, sy))
        return smoothed

    def _mark_trail_cells(self) -> None:
        """Stamp trail width along the path polyline."""
        half_w = TRAIL_WIDTH / 2.0
        for px, py in self.trail_path:
            for dy in range(-int(math.ceil(half_w)), int(math.ceil(half_w)) + 1):
                for dx in range(-int(math.ceil(half_w)), int(math.ceil(half_w)) + 1):
                    if dx * dx + dy * dy > half_w * half_w:
                        continue
                    cx = int(round(px)) + dx
                    cy = int(round(py)) + dy
                    if not self.in_bounds(cx, cy):
                        continue
                    cell: TerrainCell = self.cells[cy, cx]
                    if cell.cell_type != CellType.WATER:
                        cell.cell_type = CellType.TRAIL
                        cell.traversable = True
                        # Compact trail surface — slightly lower elevation
                        cell.elevation *= 0.85

    def _scatter_rocks(self, rng: random.Random) -> None:
        """Place rocky obstacles on grass, avoiding the trail."""
        for y in range(self.height):
            for x in range(self.width):
                cell: TerrainCell = self.cells[y, x]
                if cell.cell_type != CellType.GRASS:
                    continue
                # Higher elevation → more rocks
                elev_factor = (cell.elevation - ELEVATION_MIN) / (
                    ELEVATION_MAX - ELEVATION_MIN + 1e-6
                )
                prob = ROCK_DENSITY * (0.5 + elev_factor)
                if rng.random() < prob:
                    cell.cell_type = CellType.ROCK
                    cell.traversable = False
                    cell.elevation += 0.05

    def _set_start_goal(self) -> None:
        """Place start at trail head and goal at trail end."""
        self.start = self.trail_path[0]
        self.goal = self.trail_path[-1]

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def get_cell(self, x: float, y: float) -> Optional[TerrainCell]:
        ix, iy = int(x), int(y)
        if not self.in_bounds(ix, iy):
            return None
        return self.cells[iy, ix]

    def elevation_at(self, x: float, y: float) -> float:
        """Bilinear elevation sample for smooth physics."""
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        if not self.in_bounds(x0, y0):
            return ELEVATION_MIN

        x1 = min(x0 + 1, self.width - 1)
        y1 = min(y0 + 1, self.height - 1)
        tx = x - x0
        ty = y - y0

        e00 = self.cells[y0, x0].elevation
        e10 = self.cells[y0, x1].elevation
        e01 = self.cells[y1, x0].elevation
        e11 = self.cells[y1, x1].elevation

        e0 = e00 + tx * (e10 - e00)
        e1 = e01 + tx * (e11 - e01)
        return e0 + ty * (e1 - e0)

    def is_traversable(self, x: float, y: float) -> bool:
        cell = self.get_cell(x, y)
        return cell.traversable if cell else False

    def terrain_friction(self, x: float, y: float) -> float:
        """Return friction multiplier based on surface type."""
        cell = self.get_cell(x, y)
        if cell is None:
            return 2.0
        if cell.cell_type == CellType.TRAIL:
            return 1.0
        if cell.cell_type == CellType.GRASS:
            return 1.4
        if cell.cell_type == CellType.ROCK:
            return 3.0
        return 2.0

    def gradient_at(self, x: float, y: float) -> Tuple[float, float]:
        """Elevation gradient (slope direction) for rough-terrain physics."""
        delta = 0.5
        ex0 = self.elevation_at(x - delta, y)
        ex1 = self.elevation_at(x + delta, y)
        ey0 = self.elevation_at(x, y - delta)
        ey1 = self.elevation_at(x, y + delta)
        return (ex1 - ex0) / (2 * delta), (ey1 - ey0) / (2 * delta)

    def raycast(
        self,
        origin: Tuple[float, float],
        angle: float,
        max_range: float,
    ) -> Tuple[float, Tuple[float, float]]:
        """
        Cast a ray and return (hit_distance, hit_point).
        Distance equals max_range if no obstacle is hit.
        """
        ox, oy = origin
        step = 0.15
        dist = 0.0
        while dist < max_range:
            dist += step
            rx = ox + math.cos(angle) * dist
            ry = oy + math.sin(angle) * dist
            if not self.in_bounds(int(rx), int(ry)):
                return dist, (rx, ry)
            cell = self.get_cell(rx, ry)
            if cell and not cell.traversable:
                return dist, (rx, ry)
        end = (ox + math.cos(angle) * max_range, oy + math.sin(angle) * max_range)
        return max_range, end

    def nearest_trail_point(
        self, x: float, y: float, search_radius: int = 20
    ) -> Tuple[float, float, float]:
        """
        Find nearest point on trail path.
        Returns (trail_x, trail_y, distance).
        """
        best_dist = float("inf")
        best_point = self.trail_path[0]
        for px, py in self.trail_path:
            if abs(px - x) > search_radius and abs(py - y) > search_radius:
                continue
            d = math.hypot(px - x, py - y)
            if d < best_dist:
                best_dist = d
                best_point = (px, py)
        return best_point[0], best_point[1], best_dist

    def trail_progress(self, x: float, y: float) -> float:
        """Fraction [0, 1] of trail completed based on nearest path index."""
        if not self.trail_path:
            return 0.0
        best_idx = 0
        best_dist = float("inf")
        for i, (px, py) in enumerate(self.trail_path):
            d = math.hypot(px - x, py - y)
            if d < best_dist:
                best_dist = d
                best_idx = i
        return best_idx / max(1, len(self.trail_path) - 1)

    # ------------------------------------------------------------------
    # Rendering helpers
    # ------------------------------------------------------------------

    def elevation_color(self, cell: TerrainCell) -> Tuple[int, int, int]:
        """Map cell type + elevation to an RGB color."""
        from config import COLOR_GRASS, COLOR_ROCK, COLOR_TRAIL, COLOR_WATER

        t = (cell.elevation - ELEVATION_MIN) / (ELEVATION_MAX - ELEVATION_MIN + 1e-6)

        if cell.cell_type == CellType.WATER:
            return COLOR_WATER
        if cell.cell_type == CellType.ROCK:
            shade = int(70 + t * 40)
            return (shade, shade, shade + 5)
        if cell.cell_type == CellType.TRAIL:
            r = int(COLOR_TRAIL[0] * (0.85 + 0.15 * t))
            g = int(COLOR_TRAIL[1] * (0.85 + 0.15 * t))
            b = int(COLOR_TRAIL[2] * (0.85 + 0.15 * t))
            return (r, g, b)
        # Grass with elevation shading
        r = int(COLOR_GRASS[0] * (0.7 + 0.3 * t))
        g = int(COLOR_GRASS[1] * (0.7 + 0.3 * t))
        b = int(COLOR_GRASS[2] * (0.7 + 0.3 * t))
        return (r, g, b)


def create_environment(seed: Optional[int] = None) -> WildernessEnvironment:
    """Factory for a fresh wilderness map."""
    env = WildernessEnvironment(seed=seed)
    env.generate(seed=seed)
    return env
