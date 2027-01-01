"""
The grids that the components of galaxies are evaluated on, on a driver:
of a galaxy on the plane of the sky or on its depth axis (galaxy_grid),
and of galaxies on one line of sight (LineGrids).
"""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from gbkfit.driver import Driver
from gbkfit.grid import Grid
from .components.depth import (
    DepthAxis, DepthPlanes, depth_line, most_planes)
from .components.plan import NativeGrid


class GalaxyGrid(NamedTuple):
    """
    The grid of a galaxy, in its frame (centred on its plane): that of
    the native evaluation functions, and the voxels of its extra
    outputs, where they are among the planes of the grid (voxels) and
    the position of the first (zero, arcsec; None on the plane of the
    sky, which is all of them).
    """
    native: NativeGrid
    voxels: slice
    zero: float | None

    def on_voxels(
            self, extra: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Return the part on its voxels of data on its planes."""
        return {name: data[self.voxels] for name, data in extra.items()}


class LineGrids:
    """
    The grids of galaxies on one line of sight (see DepthLine), each
    with its own depth axis, which follow the positions of the galaxies
    along it (see at): on the x and y axes of a grid and on a spectral
    axis. The most planes that they have is nplanes.
    """

    def __init__(
            self,
            driver: Driver,
            dtype: np.dtype,
            grid: Grid,
            spectral: Grid,
            axes: Sequence[DepthAxis]
    ):
        self._driver = driver
        self._sky = _sky_grid(grid, spectral)
        self._axes = tuple(axes)
        self.nplanes = most_planes(axes)
        # The lengths of the planes, and their positions in the frame of
        # each galaxy
        self._planes = driver.mem_alloc_s(
            (1 + len(axes), self.nplanes), dtype)
        # The last ones, which stay as long as the galaxies do (one
        # alone always does)
        self._positions: tuple[float, ...] | None = None
        self._grids: list[GalaxyGrid] = []

    def at(self, positions: Sequence[float]) -> list[GalaxyGrid]:
        """
        Return the grid of each galaxy, for galaxies at the given
        positions along the line of sight (arcsec, away from the
        viewer): valid until the next call.
        """
        positions = tuple(positions)
        if positions != self._positions:
            self._grids = self._place(positions)
            self._positions = positions
        return self._grids

    def _place(self, positions: tuple[float, ...]) -> list[GalaxyGrid]:
        """Return the grids at the given positions (see at)."""
        line = depth_line(self._axes, positions)
        centres, lengths = line.planes
        nz = len(lengths)
        step = self._axes[0].step
        frames = [centres - position for position in positions]
        uneven = bool((lengths != step).any())
        planes_h, planes_d = self._planes
        if uneven:
            planes_h[:, :nz] = [lengths, *frames]
            self._driver.mem_copy_h2d(planes_h, planes_d)
        size, steps, zero = (
            self._sky[key][:2]
            for key in ('spat_size', 'spat_step', 'spat_zero'))
        grids = []
        for g, (frame, voxels) in enumerate(zip(frames, line.voxels)):
            native = self._sky | dict(
                spat_size=(*size, nz), spat_step=(*steps, step),
                spat_zero=(*zero, float(frame[0])))
            if uneven:
                native |= dict(
                    points_z=planes_d[1 + g, :nz], depths=planes_d[0, :nz],
                    planes=DepthPlanes(frame, lengths))
            grids.append(
                GalaxyGrid(native, voxels, float(frame[voxels.start])))
        return grids


def galaxy_grid(
        driver: Driver,
        dtype: np.dtype,
        grid: Grid,
        spectral: Grid,
        depth: DepthAxis | None
) -> GalaxyGrid:
    """
    Return the grid of a galaxy on the x and y axes of a grid and a
    spectral axis: on its depth axis, or without one, on the plane of
    the sky.
    """
    if depth is None:
        return GalaxyGrid(_sky_grid(grid, spectral), slice(None), None)
    return LineGrids(driver, dtype, grid, spectral, [depth]).at([0.0])[0]


def _sky_grid(grid: Grid, spectral: Grid) -> NativeGrid:
    """
    Return the grid of the native evaluation functions on the plane of
    the sky: the x and y axes of the grid, and the spectral axis.
    """
    return NativeGrid(
        spat_size=(*grid.size[:2], 1),
        spat_step=(*grid.coords.step[:2], 0),
        spat_zero=(*grid.zero()[:2], 0),
        spat_rota=grid.coords.rota,
        slab_zero=0,
        spec_size=spectral.size[0],
        spec_step=spectral.coords.step[0],
        spec_zero=spectral.zero()[0])
