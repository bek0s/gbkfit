"""
The Jeans kinematics of a spheroid with its velocity ellipsoid aligned
with spheres (SphericalJeans; the equations of JAM 9, Cappellari 2026,
MNRAS 549, stag420, hereafter C26, of any anisotropy beta(r, theta),
see _anisotropy), tabled for the kernels in each evaluation
(SphericalTables), by one of two solvers, as the light of the spheroid
asks: the spectral solver of C26, as JamPy 9 (see _jeans_spectral), for
light that goes on at every radius, whose slope changes smoothly (e.g. a
Sersic profile, a sum of Gaussians); or the integral of the pressure
along the characteristics (see _jeans_march) for light that ends by
design (a profile given at nodes), whose slope has cusps, which the
spectral solver cannot take.

References
----------
Cappellari M., 2026, MNRAS 549, stag420 (C26)
"""

import dataclasses
import math
from collections.abc import Callable
from typing import Any

import numpy as np

from gbkfit.params import (
    ModelEvaluationError, ParamDesc, ParamScalarDesc, ParamValues)
from ...gravity.gravities import GravityField
from .._profile_light import SpheroidLight
from ._anisotropy import JeansAnisotropy, jeans_anisotropy_parser
from ._jeans import (
    JeansMotion, JeansTables, SPHERICAL_TABLE_SHAPE, split_rotation)
from ._jeans_march import (
    MarchGroundwork, march_groundwork, march_moments, march_range)
from ._jeans_spectral import (
    SpectralGroundwork, spectral_groundwork, spectral_moments, spectral_range)
from ._jeans_unsolved import UnsolvedLimit, unsolved_stars


# The step of the angle (radians) of the central difference of the
# anisotropy along it
_DTHETA = 1e-4


@dataclasses.dataclass(frozen=True)
class SphericalTables(JeansTables):
    """
    The Jeans tables of a spheroid of a velocity ellipsoid aligned with
    spheres in one evaluation (see spherical_tables), on its spherical
    radii r = exp(lnr_zero + i lnr_step) (arcsec) and its polar angles
    from its axis theta_step j (radians, to pi / 2): <v_phi>, sigma_r,
    sigma_phi and sigma_theta (km/s; see JeansTables).
    """
    lnr_zero: float
    lnr_step: float
    theta_step: float
    vphi: np.ndarray
    sigma_r: np.ndarray
    sigma_phi: np.ndarray
    sigma_theta: np.ndarray

    def planes(self) -> tuple[np.ndarray, ...]:
        return self.vphi, self.sigma_r, self.sigma_phi, self.sigma_theta

    def midplane(self, R: np.ndarray) -> np.ndarray:
        # At the last angle, the midplane, where r = R
        return linear_in_log(
            np.stack(self.planes())[:, :, -1], self.lnr_zero, self.lnr_step,
            R)

    def native_range(self) -> tuple[float, ...]:
        return self.lnr_zero, self.lnr_step, 0.0, self.theta_step

    def spherical(self) -> bool:
        return True


def linear_in_log(
        rows: np.ndarray, zero: float, step: float, R: np.ndarray
) -> np.ndarray:
    """
    Return rows of values at ln R = zero + i step at the radii R,
    linearly in ln R between them, and beyond them, their first or last
    values.
    """
    n = rows.shape[1]
    with np.errstate(divide='ignore'):
        p = np.clip(
            (np.log(np.asarray(R, dtype=float)) - zero) / step, 0, n - 1)
    i = np.minimum(np.floor(p).astype(int), n - 2)
    t = p - i
    return (1 - t) * rows[:, i] + t * rows[:, i + 1]


def spherical_groundwork(
        light: SpheroidLight,
        rmax: float,
        field: GravityField,
        kpc_per_arcsec: float
) -> SpectralGroundwork | MarchGroundwork:
    """
    Return the groundwork of the spherical Jeans tables of a spheroid,
    of its light, its rmax (arcsec), in the gravity of its galaxy
    (field), in a galaxy of the given length of an arcsec (kpc): that of
    the spectral solver (see spectral_groundwork) where its light goes
    on at every radius, else that of the integral along the
    characteristics (see march_groundwork).
    """
    solver = march_groundwork if math.isfinite(light.extent()) \
        else spectral_groundwork
    return solver(light, rmax, field, kpc_per_arcsec)


def spherical_tables(
        groundwork: SpectralGroundwork | MarchGroundwork,
        anisotropy: Callable[[np.ndarray, np.ndarray], np.ndarray],
        gamma: float,
        kappa: float,
        incl: float,
        limit: UnsolvedLimit,
        values: str
) -> SphericalTables:
    """
    Return the spherical Jeans tables of a spheroid
    (see SphericalJeans): of its anisotropy (beta at points of r
    (arcsec) and theta (radians)), gamma and kappa (see split_rotation),
    and their groundwork (see spherical_groundwork), by its solver;
    limit is how much of its light, seen at its inclination incl
    (degrees), they may leave without a solution (see unsolved_stars),
    and values names the values of its parameters, for messages (e.g.
    "ratio = 0.8, gamma = 0, kappa = 1").

    Raises
    ------
    ModelEvaluationError
        If beta is not below 1 at a point of the tables, or they leave
        more of its light than the limit without a solution.
    """
    def beta_at(r: np.ndarray, theta: np.ndarray) -> np.ndarray:
        beta = np.broadcast_to(
            np.asarray(anisotropy(r, theta), dtype=float), r.shape)
        if not np.all(beta < 1):
            raise ModelEvaluationError(
                f"the Jeans equations have no solution where beta = 1 - "
                f"sigma_theta^2 / sigma_r^2 is not below 1: it is "
                f"{np.max(beta):g} at {values}")
        return np.ascontiguousarray(beta)
    r, theta = groundwork.r, groundwork.theta * np.ones_like(groundwork.r)
    beta = beta_at(r, theta)
    dbeta = (beta_at(r, theta + _DTHETA) - beta_at(r, theta - _DTHETA)) \
        / (2 * _DTHETA)
    if isinstance(groundwork, SpectralGroundwork):
        nu, beta, sr2, vphi2 = spectral_moments(
            groundwork, beta, dbeta,
            beta_at(groundwork.table_r, groundwork.table_theta))
        table_range = spectral_range(groundwork)
    else:
        nu, beta, sr2, vphi2 = march_moments(groundwork, beta, dbeta)
        table_range = march_range(groundwork)
    lnr_zero, lnr_step, theta_step = table_range
    radii = np.exp(lnr_zero + lnr_step * np.arange(len(nu)))

    def position(R: np.ndarray, z: np.ndarray) -> list[np.ndarray]:
        return [
            (np.log(np.hypot(R, z)) - lnr_zero) / lnr_step,
            np.arctan2(R, z) / theta_step]
    unsolved = unsolved_stars(
        nu, vphi2, np.broadcast_to(radii[:, None], nu.shape), radii[-1],
        position, incl, limit, values)
    vphi, sphi = split_rotation(vphi2, (1 - gamma) * sr2, kappa)
    planes = [
        np.where(nu > 0, value, 0.0)
        for value in (vphi, np.sqrt(np.maximum(sr2, 0)), sphi,
                      np.sqrt(np.maximum((1 - beta) * sr2, 0)))]
    return SphericalTables(unsolved, *table_range, *planes)


class SphericalJeans(JeansMotion):
    """
    The stars of a spheroid in a steady state in the gravity of its
    galaxy, by the Jeans equations with their velocity ellipsoid aligned
    with spheres (those of JAM 9: Cappellari 2026, MNRAS 549, stag420).
    At each point (r, theta: the spherical radius and the polar angle
    from the axis), from the forces of all the mass of the galaxy and
    the density nu of the light of the spheroid (its whole profile), the
    pressure P = nu <v_r^2> of

        -cos(theta) dP/dln r + sin(theta) d[(1 - beta) P]/dtheta
            - 2 beta cos(theta) P = nu r dPhi/dz,
        nu <v_phi^2> = dP/dln r + (1 + beta) P + nu dPhi/dln r,
        sigma_theta^2 = (1 - beta) <v_r^2>,

    of its anisotropy beta(r, theta) = 1 - sigma_theta^2 / sigma_r^2
    (see JeansAnisotropy; 0 without one), solved by the solver its light
    asks (see spherical_groundwork), and the split of <v_phi^2> into its
    rotation and dispersion of the parameters gamma (the azimuthal
    anisotropy 1 - sigma_phi^2 / sigma_r^2 at kappa = 1; 0:
    sigma_phi = sigma_r, C26 eq 26) and kappa (see split_rotation). Each
    point moves with a Gaussian distribution of velocities of that mean
    and the dispersion of that velocity ellipsoid on the line of sight
    (see JeansMotion); its state is its tables (see spherical_tables).

    Parameters
    ----------
    rmax, unsolved_light, solved_radius :
        As those of JeansMotion.
    anisotropy : JeansAnisotropy, optional
        Its anisotropy; by default isotropic.
    """

    def __init__(
            self,
            rmax: float,
            unsolved_light: float = 0.0,
            solved_radius: float | None = None,
            anisotropy: JeansAnisotropy | None = None
    ):
        super().__init__(rmax, unsolved_light, solved_radius)
        self._anisotropy = anisotropy

    @staticmethod
    def table_shape() -> tuple[int, int]:
        return SPHERICAL_TABLE_SHAPE

    @staticmethod
    def spherical() -> bool:
        return True

    def pdescs(self) -> dict[str, ParamDesc]:
        own = dict(
            gamma=ParamScalarDesc(
                title='Azimuthal anisotropy',
                desc="the azimuthal anisotropy 1 - sigma_phi^2 / sigma_r^2 "
                     "that the rotation leaves (0: sigma_phi = sigma_r)",
                max=1, unit='', default=0),
            kappa=ParamScalarDesc(
                title='Rotation factor',
                desc="the rotation, the share of <v_phi^2> - (1 - gamma) "
                     "sigma_r^2 whose square root is the mean rotation",
                unit='', default=1))
        anisotropy = {} if self._anisotropy is None \
            else self._anisotropy.pdescs()
        return anisotropy | own

    def options(self) -> dict[str, Any]:
        if self._anisotropy is None:
            return super().options()
        return super().options() | dict(
            anisotropy=jeans_anisotropy_parser.dump(self._anisotropy))

    def owners(self) -> dict[str, tuple[str | int, ...]]:
        if self._anisotropy is None:
            return {}
        return dict.fromkeys(self._anisotropy.pdescs(), ('anisotropy',))

    def _groundwork(
            self,
            light: SpheroidLight,
            field: GravityField,
            kpc_per_arcsec: float
    ) -> SpectralGroundwork | MarchGroundwork:
        return spherical_groundwork(light, self._rmax, field, kpc_per_arcsec)

    def state(
            self, values: ParamValues, groundwork: object
    ) -> SphericalTables:
        if not isinstance(groundwork, (SpectralGroundwork, MarchGroundwork)):
            raise ValueError(
                "the spherical Jeans kinematics of a spheroid need the "
                "groundwork of its tables (see spherical_groundwork)")
        anisotropy = self._anisotropy

        def beta(r: np.ndarray, theta: np.ndarray) -> np.ndarray:
            if anisotropy is None:
                return np.zeros_like(r)
            return anisotropy.beta(values, r, theta)
        label = ', '.join(
            f"{name} = {float(values[name]):g}" for name in self.pdescs())
        return spherical_tables(
            groundwork, beta, float(values['gamma']),
            float(values['kappa']), float(values['incl']), self._limit,
            label)
