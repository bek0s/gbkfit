"""
Point masses (e.g. a central black hole).
"""

import numpy as np
import numpy.typing as npt

from gbkfit.constants import G
from gbkfit.params import ParamDesc, ParamValues
from gbkfit.params.pdescs import ParamScalarDesc
from .base import MassContext, MassSpherical
from .placement import SkyPlacement
from .sky import PointLayer, SkyLayer


__all__ = [
    'MassPoint'
]


class MassPoint(MassSpherical):
    """
    A point mass of 10^log_m Msun at the centre: v^2 = G M / r and the
    potential -G M / r. Its density is 0 away from the centre. On the
    sky, a point at the centre of its galaxy
    (see placement.SkyProjected).

    Parameters
    ----------
    name : str
        Its name (see MassComponent).
    """

    @staticmethod
    def type() -> str:
        return 'point'

    @staticmethod
    def type_title() -> str:
        return 'Point mass'

    def pdescs(self) -> dict[str, ParamDesc]:
        return dict(log_m=ParamScalarDesc(
            title='Log mass', desc="log10 of the mass", unit='dex(solMass)',
            default=8))

    def density_spherical(
            self,
            r: np.ndarray,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        return np.zeros_like(np.asarray(r, dtype=float))

    def enclosed_mass(
            self,
            r: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        r = np.asarray(r, dtype=float)
        return np.where(r > 0, 10 ** params['log_m'], 0.0)

    def potential(
            self,
            R: npt.ArrayLike,
            z: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        r = np.hypot(R, z)
        return -G * 10 ** params['log_m'] / r

    def takes_mass_centre(self) -> bool:
        return True

    def takes_mass_plane(self) -> bool:
        return False

    def sky_layers(
            self,
            params: ParamValues,
            context: MassContext,
            placement: SkyPlacement
    ) -> tuple[SkyLayer, ...]:
        return (PointLayer(placement.centre(), 10.0 ** params['log_m']),)
