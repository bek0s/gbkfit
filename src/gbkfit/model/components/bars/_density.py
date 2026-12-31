"""
The density of a thin bar that the mass of its galaxy follows
(ThinBarDensity).
"""

from typing import TYPE_CHECKING

import numpy as np

from gbkfit.params import ParamValues
from .._nodal import subring_radii, tail_end, tail_radii
from ._profiles import mean_density

if TYPE_CHECKING:
    from .bar import ThinBar


# The rings of a bar by default, on which its mean density is linear
# between their radii: next to its centre, where it can have a cusp, of
# the first radius (over its rmax) and each _RING_GROWTH wider than the
# one before, and of at most the width _RING_WIDTH (over its rmax)
_RING_FIRST = 1e-3
_RING_GROWTH = 1.1
_RING_WIDTH = 1 / 64


class ThinBarDensity:
    """
    The density of a thin bar for the mass disks that follow it
    (see mass.base.DiskDensity): its mean around the axis of its plane,
    one term, in kpc.

    Parameters
    ----------
    bar : ThinBar
        The bar.
    params : ParamValues
        The values of the parameters of its profile and its shape.
    kpc_per_arcsec : float
        The length of an arcsec in its galaxy.
    mass_per_unit : float, optional
        The mass surface density (Msun/kpc^2) of one unit of its light,
        if that has a unit (see _units.mass_per_unit).
    """

    def __init__(
            self,
            bar: ThinBar,
            params: ParamValues,
            kpc_per_arcsec: float,
            mass_per_unit: float | None
    ):
        self._bar = bar
        self._params = params
        self._kpc_per_arcsec = kpc_per_arcsec
        self._mass_per_unit = mass_per_unit

    def mass_per_unit(self) -> float | None:
        return self._mass_per_unit

    def knots(self, rstep: float | None) -> np.ndarray:
        """
        Return the radii (kpc) of its rings, to its rmax: those of its
        own (see _RING_WIDTH), or rings of width at most rstep (arcsec);
        and beyond, those of a tail (see _nodal.tail_radii), to its end.
        """
        rmax = self._bar.rmax()
        radii = _rings(rmax) if rstep is None \
            else subring_radii((0.0, rmax), rstep)
        return np.array((*radii, *tail_radii(radii), tail_end(radii))) \
            * self._kpc_per_arcsec

    def thick(self) -> bool:
        return False

    def surface_densities(self, R: np.ndarray) -> np.ndarray:
        """
        Return its mean surface density at the radii R (kpc): an array
        of shape (1, len(R)); 0 from the end of its tail on (see knots),
        as of a disk (see NodalDiskDensity.surface_densities).
        """
        r = np.asarray(R, dtype=float) / self._kpc_per_arcsec
        end = tail_end((self._bar.rmax(),))
        return np.where(
            r < end, mean_density(self._bar, self._params, r), 0.0)[None]

    # It has no height
    def height_pdfs(self, R: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.zeros((0, len(R), len(z)))

    def height_cuts(self) -> tuple[float, ...]:
        return ()

    def height_nodes(self) -> None:
        return None

    def height_tops(self) -> tuple[float, ...]:
        return ()


def _rings(rmax: float) -> tuple[float, ...]:
    """Return the radii of the rings of a bar of the given rmax."""
    radii = [0.0, _RING_FIRST]
    while (r := min(radii[-1] * _RING_GROWTH, radii[-1] + _RING_WIDTH)) < 1:
        radii.append(r)
    return tuple(rmax * r for r in (*radii, 1.0))
