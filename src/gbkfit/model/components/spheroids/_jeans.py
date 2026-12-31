"""
The Jeans kinematics of a spheroid (JeansMotion): its stars in a steady
state in the gravity of its galaxy, their mean velocity and dispersions
from the Jeans equations of a velocity ellipsoid aligned with cylinders
(see _jeans_cyl.CylindricalJeans) or with spheres
(see _jeans_sph.SphericalJeans), tabled in each evaluation
(JeansTables), and the split of their azimuthal motion into rotation and
dispersion that both take (split_rotation).

References
----------
Cappellari M., 2008, MNRAS 390, 71
Cappellari M., 2020, MNRAS 494, 4819
"""

import abc
import dataclasses
import math
from typing import Any

import numpy as np

from gbkfit.driver import Driver
from gbkfit.params import ModelEvaluationError, ParamValues
from ..._capabilities import Capability, Need
from ...gravity.gravities import GravityField
from .._motion import ComponentMotion
from .._native import ParamBuffer
from .._profile_light import SpheroidLight
from ..stage import ComponentState, GalaxyMass


@dataclasses.dataclass(frozen=True)
class JeansTables(ComponentState, abc.ABC):
    """
    The mean rotation and the dispersions (km/s) of the stars of a
    spheroid of Jeans kinematics in one evaluation, on a grid of two
    axes (see native_range), as its kernels draw them (see the native
    SpheroidArgs::jeans): four planes, <v_phi>, the radial, the
    azimuthal and the vertical (of cylinders) or polar (of spheres)
    dispersion, each of the alignment of the velocity ellipsoid; and the
    share of the light where the Jeans equations have no solution
    (see split_rotation).
    """
    unsolved: float

    def warnings(self) -> dict[str, str]:
        if not self.unsolved > 0:
            return {}
        return dict(unsolved_light=(
            f"the Jeans equations have no solution for the stars of "
            f"{100 * self.unsolved:.2g}% of the light"))

    @abc.abstractmethod
    def planes(self) -> tuple[np.ndarray, ...]:
        """Return its four planes, each of the shape of the grid."""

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

    @abc.abstractmethod
    def native_range(self) -> tuple[float, ...]:
        """
        Return the range of its grid (see SpheroidArgs::jeans_range).
        """

    @abc.abstractmethod
    def spherical(self) -> bool:
        """
        Check whether its velocity ellipsoid is aligned with spheres.
        """


def split_rotation(
        nu: np.ndarray,
        volume: np.ndarray,
        vphi2: np.ndarray,
        sphi2: np.ndarray,
        kappa: float,
        unsolved_light: float,
        values: str
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Return the mean rotation <v_phi> and the azimuthal dispersion
    sigma_phi (km/s) of the stars of a spheroid of Jeans kinematics at
    the points of its tables: of the density of its light (nu),
    <v_phi^2>, the azimuthal dispersion sigma_phi^2 of a model whose
    rotation is kappa = 1 (sphi2; e.g. sigma_R^2 on cylinders), and
    kappa,

        <v_phi> = kappa (<v_phi^2> - sphi2)^(1/2),
        sigma_phi^2 = <v_phi^2> - <v_phi>^2;

    and the share of its light where <v_phi^2> is negative, which no
    stars have: they are 0 there. The volume of each point (in any unit;
    0 outside the spheroid) weighs its light; unsolved_light is the
    largest share that is let through (see JeansSpheroid), and values
    names the values of its parameters, for messages (e.g. "beta_z =
    0.2").

    Raises
    ------
    ModelEvaluationError
        If <v_phi^2> is negative for more than that share of its light.
    """
    # Where <v_phi^2> is negative (or not a number) no motion solves the
    # Jeans equations: an error, not NaN tables (a comparison would
    # score a model of NaN as one without values there, a flat
    # chi-square that can beat a real fit; a fitter takes the error as a
    # point it cannot evaluate), unless few of the stars are there: e.g.
    # far out, beyond any data, where one anisotropy for the whole
    # spheroid does not hold (JamPy adds up the negative <v_phi^2>
    # unseen). Light that no model sees (below the round-off of the
    # brightest point in float32, far below the range of any data; e.g.
    # of a Gaussian profile far within a large rmax, whose steep fall
    # outweighs the gravity there) does not count
    solved = vphi2 >= 0
    light = nu * volume
    lit = nu > np.finfo(np.float32).eps * np.max(nu, initial=0)
    lost = np.sum(light, where=lit & ~solved)
    unsolved = float(lost / np.sum(light)) if lost > 0 else 0.0
    if unsolved > unsolved_light:
        raise ModelEvaluationError(
            f"the Jeans equations of the spheroid have no solution at "
            f"{values}: <v_phi^2> is negative for the stars of "
            f"{100 * unsolved:.2g}% of its light, more than the "
            f"{100 * unsolved_light:.2g}% of unsolved_light (the pressure "
            f"outweighs the gravity there)")
    vphi2 = np.where(solved, vphi2, 0.0)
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
        # gives way. (NaN there would make the whole model NaN from
        # kappa about 1.15 on, and a fit would see a flat, false minimum
        # of its chi-square.) The sign of kappa is that of the rotation.
        vphi = np.sign(kappa) * np.minimum(
            abs(kappa) * np.sqrt(np.maximum(rotation, 0)),
            np.sqrt(vphi2))
    # The maximum takes the round-off of the cap, which can leave
    # sigma_phi^2 a hair below 0
    sphi = np.sqrt(np.maximum(vphi2 - vphi ** 2, 0))
    return vphi, sphi, unsolved


class JeansMotion(ComponentMotion, abc.ABC):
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
    planes of the tables) and 'jeans_range' of the buffer; a spheroid
    of the given rmax (arcsec), which bounds them, and the largest share
    of its light that they may leave without a solution
    (see split_rotation).
    """

    def __init__(self, rmax: float, unsolved_light: float):
        self._rmax = rmax
        self._unsolved_light = unsolved_light

    @staticmethod
    def kind() -> str:
        return 'jeans'

    @staticmethod
    @abc.abstractmethod
    def table_shape() -> tuple[int, int]:
        """Return the shape of its tables (radii, angles or heights)."""

    @staticmethod
    @abc.abstractmethod
    def spherical() -> bool:
        """
        Check whether its velocity ellipsoid is aligned with spheres
        (else with cylinders).
        """

    @abc.abstractmethod
    def _groundwork(
            self,
            light: SpheroidLight,
            field: GravityField,
            kpc_per_arcsec: float
    ) -> object:
        """
        Return the groundwork of its tables (see groundwork), of the
        light of its spheroid in the gravity of its galaxy (field), in a
        galaxy of the given length of an arcsec (kpc).
        """

    def options(self) -> dict[str, Any]:
        return dict(
            alignment='spherical' if self.spherical() else 'cylindrical',
            unsolved_light=self._unsolved_light)

    def needs(self, label: str) -> tuple[Need, ...]:
        return (
            Need(Capability.MASS, f"{label} need the mass of its galaxy"),
            Need(Capability.FORCES,
                 f"{label} take the forces of its gravity off its plane"))

    def takes_light(self) -> bool:
        return True

    def state_params(self) -> tuple[str, ...]:
        return tuple(self.pdescs())

    def groundwork(
            self, light: SpheroidLight, mass: GalaxyMass | None
    ) -> object:
        """
        Return the groundwork of its tables in an evaluation: what the
        light of its spheroid and the gravity of its galaxy alone set of
        them.

        Raises
        ------
        ValueError
            If the galaxy has no mass.
        """
        if mass is None:
            raise ValueError(
                "the Jeans kinematics of a spheroid need the mass of its "
                "galaxy")
        return self._groundwork(
            light, mass.field, mass.context.kpc_per_arcsec)

    def sizes(self) -> dict[str, int]:
        # The four planes of the tables, and their range
        return dict(jeans=4 * math.prod(self.table_shape()), jeans_range=4)

    def native(
            self, driver: Driver, dtype: np.dtype, buffer: ParamBuffer
    ) -> dict[str, Any]:
        return dict(
            jeans=buffer.device('jeans'),
            jeans_range=buffer.device('jeans_range'),
            jeans_shape=self.table_shape(),
            jeans_spherical=self.spherical())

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
