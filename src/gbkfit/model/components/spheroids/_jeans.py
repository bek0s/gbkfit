"""
The Jeans kinematics of a spheroid (JeansMotion): its stars in a steady
state in the gravity of its galaxy, their mean velocity and dispersions
from the Jeans equations of a velocity ellipsoid aligned with cylinders
(see _jeans_cyl.CylindricalJeans) or with spheres
(see _jeans_sph.SphericalJeans), tabled in each evaluation
(JeansTables), and the split of their azimuthal motion into rotation and
dispersion that both take (split_rotation).
"""

import abc
import dataclasses
import math
from typing import Any

import numpy as np

from gbkfit.driver import Driver
from gbkfit.params import ModelEvaluationError, ParamValues
from ...gravity import Capability
from .._native import ParamBuffer
from .._needs import Need
from ..base import ComponentState
from ._motion import SpheroidMotion


__all__ = [
    'SPHERICAL_TABLE_SHAPE',
    'JeansMotion',
    'JeansTables',
    'split_rotation'
]


@dataclasses.dataclass(frozen=True)
class JeansTables(ComponentState, abc.ABC):
    """
    The mean rotation and the dispersions (km/s) of the stars of a
    spheroid of Jeans kinematics in one evaluation, on a grid of two
    axes (see native_range), as its kernels draw them (see the native
    SpheroidArgs::jeans): four planes, <v_phi>, the radial, the
    azimuthal and the vertical (of cylinders) or polar (of spheres)
    dispersion, each of the alignment of the velocity ellipsoid.
    """

    @abc.abstractmethod
    def planes(self) -> tuple[np.ndarray, ...]:
        """Return its four planes, each of the shape of the grid."""
        pass

    @abc.abstractmethod
    def midplane(self, R: np.ndarray) -> np.ndarray:
        """
        Return its values at the midplane of the spheroid at the radii R
        (arcsec), as its kernels draw them (linearly in ln R between its
        points, and beyond them, their first or last values): an array
        of shape (4, len(R)), <v_phi>, sigma_R, sigma_phi and sigma_z
        (km/s), which the dispersions of both alignments are at the
        midplane.
        """
        pass

    @abc.abstractmethod
    def native_range(self) -> tuple[float, ...]:
        """
        Return the range of its grid (see SpheroidArgs::jeans_range).
        """
        pass

    @abc.abstractmethod
    def spherical(self) -> bool:
        """
        Check whether its velocity ellipsoid is aligned with spheres.
        """
        pass


def split_rotation(
        nu: np.ndarray,
        vphi2: np.ndarray,
        sphi2: np.ndarray,
        kappa: float,
        values: str
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the mean rotation <v_phi> and the azimuthal dispersion
    sigma_phi (km/s) of the stars of a spheroid of Jeans kinematics at
    the points of its tables: of the density of its light (nu),
    <v_phi^2>, the azimuthal dispersion sigma_phi^2 of a model whose
    rotation is kappa = 1 (sphi2; e.g. sigma_R^2 on cylinders), and
    kappa,

        <v_phi> = kappa (<v_phi^2> - sphi2)^(1/2),
        sigma_phi^2 = <v_phi^2> - <v_phi>^2;

    values names the values of its parameters, for messages
    (e.g. "beta_z = 0.2").

    Raises
    ------
    ModelEvaluationError
        If <v_phi^2> is negative where there is light.
    """
    with np.errstate(invalid='ignore'):
        rotation = vphi2 - sphi2
        # Where <v_phi^2> is below sphi2, no real kappa (<v_phi^2> -
        # sphi2)^(1/2) exists: the stars cannot rotate with that
        # sigma_phi. As JamPy (Cappellari 2008, 2020), their mean
        # rotation is then 0, and sigma_phi^2 = <v_phi^2>: the second
        # moments of the Jeans equations hold everywhere, and only the
        # split of <v_phi^2> into rotation and dispersion (the
        # assumption that kappa scales) gives way. A choice: NaN there
        # would leave ordinary fast rotators (of cylinders, beta_z above
        # about 0.6 (1 - q) at their centres) without a model. Where
        # kappa is above 1 and rotation dominates (<v_phi^2> / sphi2
        # above kappa^2 / (kappa^2 - 1): 5.8 for kappa 1.1), kappa
        # (<v_phi^2> - sphi2)^(1/2) exceeds <v_phi^2>^(1/2), and
        # sigma_phi^2 = <v_phi^2> - <v_phi>^2 would be negative: more
        # rotation than the stars have motion. The rotation is capped
        # there at <v_phi^2>^(1/2): all their motion is rotation, and
        # sigma_phi is 0 (a cold rotation). The other side of the same
        # rule: the second moments hold, and only the split of <v_phi^2>
        # gives way. (NaN there made the whole model NaN from kappa
        # about 1.15 on, and a fit saw a flat, false minimum of its
        # chi-square: audit 2026-10-31 #7.) The sign of kappa is that of
        # the rotation.
        speed = np.sqrt(np.maximum(vphi2, 0))
        vphi = np.sign(kappa) * np.minimum(
            abs(kappa) * np.sqrt(np.maximum(rotation, 0)), speed)
    # Where <v_phi^2> is negative (or not a number) no motion solves the
    # Jeans equations: an error, not NaN tables, where there is light (a
    # comparison would score a model of NaN as one without values there,
    # a flat chi-square that can beat a real fit; a fitter takes the
    # error as a point it cannot evaluate: audit 2026-10-31 #8). Light
    # that no model sees (below the round-off of the brightest point in
    # float32, far below the range of any data; e.g. of a Gaussian
    # profile far within a large rmax, whose steep fall outweighs the
    # gravity there) moves with neither rotation nor dispersion there
    # (see the maximums).
    lit = nu > np.finfo(np.float32).eps * np.max(nu, initial=0)
    unsolved = lit & ~(vphi2 >= 0)
    if unsolved.any():
        raise ModelEvaluationError(
            f"the Jeans equations of the spheroid have no solution at "
            f"{values}: <v_phi^2> is negative at "
            f"{np.count_nonzero(unsolved)} of the points of its tables with "
            f"light (the pressure outweighs the gravity there)")
    # (the maximum takes the round-off of the cap, which can leave
    # sigma_phi^2 a hair below 0)
    sphi = np.sqrt(np.maximum(vphi2 - vphi ** 2, 0))
    return vphi, sphi


class JeansMotion(SpheroidMotion, abc.ABC):
    """
    The stars of a spheroid in a steady state in the gravity of its
    galaxy, by the Jeans equations (see CylindricalJeans and
    SphericalJeans), from the forces of all the mass of the galaxy and
    the density of the light of the spheroid (its whole profile). Each
    point of the spheroid moves with a Gaussian distribution of
    velocities of the mean <v_phi> and the dispersions of its tables
    (the velocity ellipsoid seen along the line of sight): the Jeans
    equations give the mean and the dispersion of the stars, not the
    shape of their distribution, so fit those (see Spheroid). Its state
    is its tables (see JeansTables), in the groups 'jeans' (the four
    planes of the tables) and 'jeans_range' of the buffer.
    """

    @staticmethod
    def kind() -> str:
        return 'jeans'

    def needs(self, label: str) -> tuple[Need, ...]:
        return (
            Need(Capability.MASS, f"{label} need the mass of its galaxy"),
            Need(Capability.FORCES,
                 f"{label} take the forces of its gravity off its plane"))

    def takes_light(self) -> bool:
        return True

    def state_params(self) -> tuple[str, ...]:
        return tuple(self.pdescs())

    def native(
            self, driver: Driver, dtype: np.dtype, buffer: ParamBuffer
    ) -> dict[str, Any]:
        return dict(
            jeans=buffer.device('jeans'),
            jeans_range=buffer.device('jeans_range'))

    def write(
            self,
            buffer: ParamBuffer,
            params: ParamValues,
            state: ComponentState | None
    ) -> None:
        if not isinstance(state, JeansTables):
            raise ValueError(
                "the Jeans kinematics of a spheroid need its tables (its "
                "state, see JeansTables)")
        buffer.host('jeans')[:] = np.stack(state.planes()).ravel()
        buffer.host('jeans_range')[:] = state.native_range()


# The shape of the spherical Jeans tables (radii, polar angles), of both
# of their solvers (see _jeans_sph)
SPHERICAL_TABLE_SHAPE = (64, 65)


def table_size(shape: tuple[int, int]) -> int:
    """Return the number of values of the four planes of tables."""
    return 4 * math.prod(shape)
