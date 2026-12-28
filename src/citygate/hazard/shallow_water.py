"""A shallow-water solver on a staggered (MAC) grid, ported from XCOM123's ``fluid/ShallowWater.cpp``.

The water lives on a grid of square cells seen from above. Each cell holds how deep the water is
over the bed, and each side between two cells holds how fast the water flows through it. A step
does what the shallow-water equations say:

1. the slope of the water surface accelerates the water down the slope, so a bump spreads out as
   waves that travel at sqrt(gravity * depth);
2. the water carries its own speed along (advection), so currents bend round obstacles;
3. the water that flows through the sides moves from cell to cell, so the total volume is kept
   exactly and no cell gives away more water than it has.

Steps are cut into smaller ones as the speed of the waves needs, so any duration is stable. Walls
are solid cells that no water enters, the bed can slope, and cells with no water are dry, which
water floods over when it reaches them. The same calls always give the same result.

Arrays are indexed ``[j, i]`` with ``j`` the row (north) and ``i`` the column (east). ``flow_u`` has
``width + 1`` columns of sides facing east and ``flow_v`` has ``height + 1`` rows of sides facing north.

Left out of the port because the twin does not need them: sponge cells, velocity sources
(``AddVelocity``), point queries (``SurfaceHeightAt``, ``VelocityAt``) and the frame-time cap
(at most 64 small steps per call, with up to two seconds carried over), which exists to keep a game
frame fast. Added: an open boundary, whose water level the caller sets over time (the sea), and
Manning friction per cell, so that shallow water crosses rough ground slowly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WaterSettings:
    width: int  # cells along x (east)
    height: int  # cells along y (north)
    cell_size: float  # metres
    gravity: float = 9.81
    drag: float = 0.02  # share of the flow speed lost per second to friction with the bed
    min_depth: float = 1e-3  # water shallower than this counts as a dry cell
    courant: float = 0.45  # how far, in cells, the fastest wave may travel in one small step
    advect: bool = True  # whether the flow carries its own speed along


class ShallowWater:
    def __init__(self, settings: WaterSettings):
        if settings.width < 2 or settings.height < 2:
            raise ValueError("the grid needs at least 2 x 2 cells")
        self.settings = settings
        shape = (settings.height, settings.width)
        self.bed = np.zeros(shape)
        self.roughness = np.zeros(shape)  # Manning's n of the bed; zero leaves only the linear drag
        self.depth = np.zeros(shape)
        self.solid = np.zeros(shape, dtype=bool)
        self.boundary = np.zeros(shape, dtype=bool)
        self.flow_u = np.zeros((settings.height, settings.width + 1))
        self.flow_v = np.zeros((settings.height + 1, settings.width))
        self.boundary_level: float | None = None

    # --- the bed, the walls and the water in place -------------------------------------------------

    def set_bed(self, bed: np.ndarray) -> None:
        """Set the height of the bed of every cell. The depth of water is kept."""
        self.bed = np.array(bed, dtype=float)

    def set_roughness(self, manning_n: np.ndarray) -> None:
        """Set Manning's roughness of the bed of every cell: how strongly the ground holds the water back."""
        self.roughness = np.array(manning_n, dtype=float)

    def set_solid(self, mask: np.ndarray) -> None:
        """Make the cells in ``mask`` walls, which no water enters. A cell that becomes a wall loses its water."""
        self.solid = np.array(mask, dtype=bool)
        self.depth[self.solid] = 0.0
        self._stop_flow_through_walls()

    def fill_to_level(self, level: float) -> None:
        """Fill every cell that is not a wall with water up to height ``level``; higher beds stay dry."""
        self.depth = np.where(self.solid, 0.0, np.maximum(level - self.bed, 0.0))

    def set_boundary(self, mask: np.ndarray) -> None:
        """Mark cells whose water level the caller sets with ``set_boundary_level``: an open edge such as the sea."""
        self.boundary = np.array(mask, dtype=bool)

    def set_boundary_level(self, level: float) -> None:
        """Hold the water in the boundary cells at surface height ``level`` (dry where the bed is higher)."""
        self.boundary_level = level
        self._hold_boundary()

    def add_volume(self, x: float, y: float, radius: float, volume: float) -> float:
        """Add ``volume`` cubic metres over the cells within ``radius`` of a point, more at its centre.

        The same volume goes in whatever the cell size. Negative volume takes water out. Returns the
        volume actually added, which is less when the cells have no water to give.
        """
        size = self.settings.cell_size
        reach = max(radius / size, 0.75)  # at least reaches the centre of the cell the point is in
        rows, cols = np.indices(self.depth.shape)
        distance = np.hypot(cols + 0.5 - x / size, rows + 0.5 - y / size) / reach
        weight = np.where((distance < 1.0) & ~self.solid, 1.0 - distance**2, 0.0)
        if weight.sum() <= 0.0:
            return 0.0
        wanted = volume * weight / weight.sum()
        area = size * size
        if volume >= 0.0:
            self.depth += wanted / area
            return float(wanted.sum())
        taken = np.minimum(-wanted, self.depth * area)
        self.depth -= taken / area
        return float(-taken.sum())

    # --- what the water looks like -------------------------------------------------------------------

    def total_volume(self) -> float:
        """The cubic metres of water in the whole grid."""
        return float(self.depth.sum()) * self.settings.cell_size**2

    def surface_height(self) -> np.ndarray:
        return self.bed + self.depth

    def is_wet(self) -> np.ndarray:
        return ~self.solid & (self.depth > self.settings.min_depth)

    def fastest_wave(self) -> float:
        """The fastest the waves can travel now, in metres per second: what sets the size of the small steps."""
        deepest = float(self.depth.max())
        fastest_flow = max(float(np.abs(self.flow_u).max()), float(np.abs(self.flow_v).max()))
        return float(np.sqrt(self.settings.gravity * deepest)) + fastest_flow

    def stable_step(self) -> float:
        """The longest small step, in seconds, for which no wave crosses more than ``courant`` cells."""
        return self.settings.courant * self.settings.cell_size / max(self.fastest_wave(), 1e-3)

    # --- time ----------------------------------------------------------------------------------------

    def step(self, seconds: float) -> None:
        """Advance the water by ``seconds``, in as many small steps as its waves need."""
        if not (np.isfinite(seconds) and seconds > 0.0):
            return
        remaining = seconds
        while remaining > 1e-9:
            dt = min(remaining, self.stable_step())
            self.advance(dt)
            remaining -= dt

    def advance(self, dt: float) -> None:
        """One small step. ``dt`` must not exceed ``stable_step()``."""
        self._accelerate_by_surface_slope(dt)
        if self.settings.advect:
            self._advect(dt)
        self._move_water(dt)
        self._hold_boundary()

    def _hold_boundary(self) -> None:
        """Put the boundary cells back at the level last set, after the water has moved through them."""
        if self.boundary_level is not None:
            self.depth[self.boundary] = np.maximum(self.boundary_level - self.bed[self.boundary], 0.0)

    # --- the three parts of a step -----------------------------------------------------------------

    def _stop_flow_through_walls(self) -> None:
        wall_u = np.zeros_like(self.flow_u, dtype=bool)
        wall_u[:, :-1] |= self.solid
        wall_u[:, 1:] |= self.solid
        self.flow_u[wall_u] = 0.0
        wall_v = np.zeros_like(self.flow_v, dtype=bool)
        wall_v[:-1, :] |= self.solid
        wall_v[1:, :] |= self.solid
        self.flow_v[wall_v] = 0.0

    def _accelerate_by_surface_slope(self, dt: float) -> None:
        """The water flows down the slope of its surface, and loses a little speed to the bed."""
        everything = slice(None)
        west, east = slice(0, -1), slice(1, None)
        self.flow_u[:, 1:-1] = self._accelerated(
            self.flow_u[:, 1:-1], (everything, west), (everything, east), dt
        )
        self.flow_v[1:-1, :] = self._accelerated(
            self.flow_v[1:-1, :], (west, everything), (east, everything), dt
        )

    def _accelerated(self, flow: np.ndarray, first: tuple, second: tuple, dt: float) -> np.ndarray:
        """The new flow through the sides between the cells ``first`` and ``second``."""
        s = self.settings
        depth_1, depth_2 = self.depth[first], self.depth[second]
        bed_1, bed_2 = self.bed[first], self.bed[second]
        wet_1, wet_2 = depth_1 > s.min_depth, depth_2 > s.min_depth
        surface_1, surface_2 = bed_1 + depth_1, bed_2 + depth_2
        blocked = (
            self.solid[first] | self.solid[second]
            | (~wet_1 & ~wet_2)
            # Water does not flow uphill out of a dry cell: nothing there pushes it.
            | (~wet_1 & (bed_1 >= surface_2))
            | (~wet_2 & (bed_2 >= surface_1))
        )
        push = s.gravity * dt / s.cell_size
        accelerated = (flow - push * (surface_2 - surface_1)) * np.exp(-s.drag * dt)
        face_depth = np.maximum(np.maximum(surface_1, surface_2) - np.maximum(bed_1, bed_2), s.min_depth)
        roughness = 0.5 * (self.roughness[first] + self.roughness[second])
        # Manning friction, taken implicitly so that it can only slow the flow, however thin the water.
        accelerated /= 1.0 + dt * s.gravity * roughness**2 * np.abs(flow) / face_depth ** (4.0 / 3.0)
        return np.where(blocked, 0.0, accelerated)

    def _sample_u(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """The flow along x at points given in grid units, blended between the sides around them."""
        w, h = self.settings.width, self.settings.height
        fx = np.clip(x, 0.0, w)
        fz = np.clip(z - 0.5, 0.0, h - 1)
        i = np.minimum(fx.astype(int), w - 1)
        j = np.minimum(fz.astype(int), h - 2)
        return _blend_four(self.flow_u, j, i, fx - i, fz - j)

    def _sample_v(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        w, h = self.settings.width, self.settings.height
        fx = np.clip(x - 0.5, 0.0, w - 1)
        fz = np.clip(z, 0.0, h)
        i = np.minimum(fx.astype(int), w - 2)
        j = np.minimum(fz.astype(int), h - 1)
        return _blend_four(self.flow_v, j, i, fx - i, fz - j)

    def _advect(self, dt: float) -> None:
        """The speed at a side now is the speed at the place its water came from a step ago.

        A side that was still stays still, so advection never starts a flow where the slope did not.
        """
        cells_per_metre = 1.0 / self.settings.cell_size

        # Only the moving sides are sampled, because most of the grid is dry ground.
        old_u = self.flow_u[:, 1:-1]
        rows, cols = np.nonzero(old_u)
        x, z = cols + 1.0, rows + 0.5  # grid position of each moving interior x-facing side
        u, v = old_u[rows, cols], self._sample_v(x, z)
        new_u = np.zeros_like(old_u)
        new_u[rows, cols] = self._sample_u(x - u * dt * cells_per_metre, z - v * dt * cells_per_metre)

        old_v = self.flow_v[1:-1, :]
        rows, cols = np.nonzero(old_v)
        x, z = cols + 0.5, rows + 1.0
        u, v = self._sample_u(x, z), old_v[rows, cols]
        new_v = np.zeros_like(old_v)
        new_v[rows, cols] = self._sample_v(x - u * dt * cells_per_metre, z - v * dt * cells_per_metre)

        # Both are written only now, so that each was sampled from the flows as they were.
        self.flow_u[:, 1:-1] = new_u
        self.flow_v[1:-1, :] = new_v

    def _move_water(self, dt: float) -> None:
        """Move water from cell to cell through the sides.

        The depth that flows is that of the water on the upstream side, above the higher of the two
        beds, and no cell gives away more water than it holds, so depth never goes below zero and the
        volume is exactly what it was. What flows through every side is worked out first, from the
        depths as they are at the start, and only then is any depth changed: otherwise the result would
        depend on the order the sides are visited in.
        """
        per_cell = dt / self.settings.cell_size  # flow speed to depth moved
        everything = slice(None)
        west, east = slice(0, -1), slice(1, None)
        pairs = (
            (self.flow_u[:, 1:-1], (everything, west), (everything, east)),
            (self.flow_v[1:-1, :], (west, everything), (east, everything)),
        )
        amounts = [self._depth_moved(flow, first, second, per_cell) for flow, first, second in pairs]

        # What each cell would give away in all, and so how much of it it can really give.
        outflow = np.zeros_like(self.depth)
        for amount, (_, first, second) in zip(amounts, pairs, strict=True):
            outflow[first] += np.maximum(amount, 0.0)
            outflow[second] += np.maximum(-amount, 0.0)
        can_give = np.divide(self.depth, outflow, out=np.ones_like(self.depth), where=outflow > self.depth)

        change = np.zeros_like(self.depth)
        for amount, (_, first, second) in zip(amounts, pairs, strict=True):
            scaled = amount * np.where(amount > 0.0, can_give[first], can_give[second])
            change[first] -= scaled
            change[second] += scaled
        # Only rounding can make a depth negative.
        self.depth = np.maximum(self.depth + change, 0.0)

    def _depth_moved(self, flow: np.ndarray, first: tuple, second: tuple, per_cell: float) -> np.ndarray:
        """The depth that moves through a side this step, positive from ``first`` to ``second``."""
        upstream_level = np.where(
            flow > 0.0,
            self.bed[first] + self.depth[first],
            self.bed[second] + self.depth[second],
        )
        face_depth = np.maximum(upstream_level - np.maximum(self.bed[first], self.bed[second]), 0.0)
        return face_depth * flow * per_cell


def _blend_four(values: np.ndarray, j: np.ndarray, i: np.ndarray, tx: np.ndarray, tz: np.ndarray) -> np.ndarray:
    """Bilinear blend of ``values`` between rows ``j``, ``j + 1`` and columns ``i``, ``i + 1``."""
    # Flat indices with ``take`` read the four corners faster than pairs of index arrays.
    stride = values.shape[1]
    corner = j * stride + i
    low = values.take(corner) * (1 - tx) + values.take(corner + 1) * tx
    high = values.take(corner + stride) * (1 - tx) + values.take(corner + stride + 1) * tx
    return low * (1 - tz) + high * tz
