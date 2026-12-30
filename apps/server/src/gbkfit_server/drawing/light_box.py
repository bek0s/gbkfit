"""
The extent of the light of a galaxy that can be seen (see extents_of).
"""

from typing import NamedTuple

import numpy as np

from .laid_flat import FlatComponent
from .light import LoadedLight


__all__ = [
    'Box',
    'Extent',
    'extents_of'
]


# The faintest light that can be seen, relative to the brightest. The
# logarithmic scale of the page shows this range.
FAINTEST = 1e-4

# How much brighter a disk without thickness can be seen than face-on.
# The page draws a sheet that is almost edge-on no brighter than this.
STEEPEST = 20

# The grids that find the light. Their number of voxels along each side
# is odd, so that one is at the centre, where the light is brightest.
# The first grid is a little wider than the component, and the next one
# this many times wider if the light goes on.
_NVOXELS = 25
_MARGIN = 1.2
_GROWTH = 3
# Two or three grids are usually enough
_MOST_GRIDS = 5
# A grid fits if the light fills this part of it along every side
_FITS = 0.8


class Box(NamedTuple):
    """
    A box along x, y and the line of sight, in arcsec from the centre of
    a galaxy.
    """
    low: np.ndarray
    high: np.ndarray

    def __and__(self, other: Box) -> Box:
        """Return the common part of two boxes."""
        return Box(
            np.maximum(self.low, other.low), np.minimum(self.high, other.high))

    def __or__(self, other: Box) -> Box:
        """Return the box around two boxes."""
        return Box(
            np.minimum(self.low, other.low), np.maximum(self.high, other.high))

    @property
    def size(self) -> np.ndarray:
        """The length along each axis; not positive for an empty box."""
        return self.high - self.low

    def holds(self, other: Box) -> bool:
        """Return whether another box is inside this one."""
        return bool(np.all(self.low <= other.low)
                    and np.all(self.high >= other.high))


class _Grid:
    """
    The light of a component that is laid flat, on a coarse grid.

    Attributes
    ----------
    half : ndarray
        The half width of the grid along each axis (x, y, z), in arcsec.
    voxel : ndarray
        The size of the voxels along each axis, in arcsec.
    light : ndarray
        The light of the voxels (z, y, x). A disk without thickness has
        one plane of them.
    """

    def __init__(
            self, loaded: LoadedLight, component: FlatComponent,
            half: np.ndarray):
        self._is_thin = loaded.is_thin(component.index)
        self.half = half * (1, 1, 0) if self._is_thin else half
        self.voxel = 2 * self.half / (_NVOXELS - 1)
        naxes = 2 if self._is_thin else 3
        first = np.array([*component.centre, 0.0]) - self.half
        light = loaded.evaluate(
            component.values, [component.index], (_NVOXELS,) * naxes,
            self.voxel[:naxes], first[:naxes])
        self.light = light[np.newaxis] if self._is_thin else light

    def seen(self, brightest: float) -> np.ndarray:
        """
        Return the centres (n, 3) of the voxels whose light can be seen
        from any side, if the brightest light of the galaxy is as given.
        """
        x, y, z = (
            np.linspace(-h, h, n) for h, n in zip(
                self.half, self.light.shape[::-1], strict=True))
        gain: float | np.ndarray = STEEPEST
        if not self._is_thin:
            # From the side, a line of sight can run through the light
            # for as long as the light is wide, about twice its distance
            # from the centre
            r = np.sqrt(
                x ** 2 + y[:, np.newaxis] ** 2
                + z[:, np.newaxis, np.newaxis] ** 2)
            gain = np.maximum(2 * r / self.voxel[2], 1)
        k, j, i = np.nonzero(self.light * gain >= FAINTEST * brightest)
        return np.stack([x[i], y[j], z[k]], axis=-1)


class Extent(NamedTuple):
    """
    The extent of the light of a component that can be seen.

    Attributes
    ----------
    half : ndarray
        The half width along each axis (x, y, z) of the component laid
        flat, in arcsec from its centre.
    points : ndarray
        The points (n, 3) in space whose light can be seen, in arcsec
        from the centre of the galaxy.
    margin : float
        How far the light of a point can reach, in arcsec.
    """
    half: np.ndarray
    points: np.ndarray
    margin: float

    @property
    def box(self) -> Box:
        """The box around the light."""
        return Box(
            self.points.min(axis=0) - self.margin,
            self.points.max(axis=0) + self.margin)


def extents_of(
        loaded: LoadedLight, components: list[FlatComponent]
) -> list[Extent | None]:
    """
    Return the extent of the light of each component that can be seen
    from any side; None if a component has no such light.

    Light can be seen if it is not fainter than FAINTEST times the
    brightest light of the components, seen face-on. The extents are
    found with the components laid flat, on coarse grids that are made
    to fit the light.
    """
    grids = [
        _Grid(loaded, component, np.full(3, _MARGIN * component.radius))
        for component in components]
    brightest = max(
        float(grid.light.sum(axis=0).max(initial=0.0)) for grid in grids)
    if brightest <= 0:
        return [None] * len(components)
    return [
        _extent(loaded, component, grid, brightest)
        for component, grid in zip(components, grids, strict=True)]


def _extent(
        loaded: LoadedLight, component: FlatComponent, grid: _Grid,
        brightest: float
) -> Extent | None:
    """Return the extent of the light of a component (see Extent)."""
    seen = grid.seen(brightest)
    for _ in range(_MOST_GRIDS):
        if not len(seen):
            return None
        extent = np.abs(seen).max(axis=0)
        # The light goes on where the last voxels are seen
        goes_on = (extent > grid.half - grid.voxel / 2) & (grid.half > 0)
        if not goes_on.any() and np.all(
                extent + grid.voxel >= _FITS * grid.half):
            break
        grid = _Grid(loaded, component, np.where(
            goes_on, _GROWTH * grid.half, extent + grid.voxel))
        seen = grid.seen(brightest)
    if not len(seen):
        return None
    # The corners of a voxel are the farthest, whatever its turn
    return Extent(
        grid.half, component.lifted(seen),
        float(np.linalg.norm(grid.voxel)) / 2)
