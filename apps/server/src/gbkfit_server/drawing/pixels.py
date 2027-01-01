"""The pixels of ideal observations of a galaxy (see IdealPixels)."""

import dataclasses
import math
from collections.abc import Iterator
from typing import Any, Self

from gbkfit.model import Galaxy
from gbkfit_server.model import Point


__all__ = [
    'IdealPixels'
]


# About how many voxels a strip has at most (see IdealPixels.strips).
# The extra outputs of a component that moves are six numbers for each
# voxel. Smaller strips take longer.
_STRIP_VOXELS = 2 ** 21


@dataclasses.dataclass(frozen=True)
class IdealPixels:
    """
    The pixels of an ideal observation of a galaxy: a square field (see
    square), or some rows of it (see strips).

    Attributes
    ----------
    nx : int
        The number of pixels along x.
    ny : int
        The number of pixels along y.
    step : float
        The size of the pixels, in arcsec.
    rpix : Point
        The reference pixel (x, y). The model measures positions from
        this pixel. It can be outside the strip.
    depth : float or None
        The length of the field along the line of sight, in arcsec. None
        if the galaxy has no depth.
    """
    nx: int
    ny: int
    step: float
    rpix: Point
    depth: float | None

    @classmethod
    def square(
            cls, galaxy: Galaxy, radius: float, size: int, width: float,
            centre: Point
    ) -> Self:
        """
        Return the pixels of a square field.

        The field is as deep as its diagonal is long, or as the galaxy
        if that is deeper. Otherwise a field that is smaller than an
        inclined galaxy would miss light in front of it and behind it.

        Parameters
        ----------
        galaxy : Galaxy
            The galaxy.
        radius : float
            The largest radius of the galaxy, in arcsec.
        size : int
            The number of pixels along each side.
        width : float
            The width of the field, in arcsec.
        centre : Point
            The centre of the field on the sky, in arcsec.
        """
        step = width / size
        x, y = ((size - 1) / 2 - c / step for c in centre)
        return cls(
            nx=size, ny=size, step=step, rpix=(x, y),
            depth=max(math.hypot(width, width), 2 * radius)
            if _has_depth(galaxy) else None)

    def strips(self) -> Iterator[Self]:
        """
        Iterate over strips of rows that cover the field, from the first
        row. Ideal observations have no PSF, so each strip can be
        evaluated alone. The memory of an evaluation is then that of a
        strip, and not that of the field.
        """
        planes = 1 if self.depth is None else self.depth / self.step
        rows = max(1, int(_STRIP_VOXELS / (planes * self.nx)))
        x, y = self.rpix
        for first in range(0, self.ny, rows):
            yield dataclasses.replace(
                self, ny=min(rows, self.ny - first), rpix=(x, y - first))

    def options(self) -> dict[str, Any]:
        """Return the pixels as options of an observation."""
        options = dict(
            size=[self.nx, self.ny], step=[self.step] * 2,
            rpix=list(self.rpix))
        return options if self.depth is None \
            else options | dict(depth=dict(extent=self.depth))


def _has_depth(galaxy: Galaxy) -> bool:
    """
    Return whether a component of a galaxy can need an evaluation along
    the line of sight.
    """
    return any(
        component.needs_depth(spectral=True) or component.opacity() is not None
        for component in galaxy.components())
