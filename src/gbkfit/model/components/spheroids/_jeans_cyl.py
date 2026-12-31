"""
The Jeans kinematics of a spheroid with its velocity ellipsoid aligned
with cylinders (CylindricalJeans; JAM_cyl, Cappellari 2008): its mean
velocity and dispersions tabled on (R, |z|) in each evaluation
(CylindricalTables, see cylindrical_tables), from what the light and the
gravity alone set of them (CylindricalGroundwork, see
cylindrical_groundwork).

References
----------
Cappellari M., 2008, MNRAS 390, 71
"""

import dataclasses

import numpy as np
import scipy.interpolate

from gbkfit.params import (
    ModelEvaluationError, ParamDesc, ParamScalarDesc, ParamValues)
from ...gravity.gravities import GravityField
from .._profile_light import SpheroidLight
from ._jeans import JeansMotion, JeansTables, split_rotation
from ._jeans_sph import linear_in_log


# The tables (see cylindrical_tables): the number of radii and of
# heights, geometric from rmax / _TABLE_SPAN to rmax, the heights beyond
# rmax up to _TAIL_SPAN rmax that the integrals along z take, and the
# steps of those integrals between two heights (to about 1e-3 of sigma
# within 3 dispersions of a Gaussian tracer, whose tail falls the
# fastest)
_TABLE_SIZE = 64
_TABLE_SPAN = 1e4
_TAIL_SIZE = 32
_TAIL_SPAN = 100.0
_SUBSTEPS = 4
_TABLE_SHAPE = (_TABLE_SIZE, _TABLE_SIZE)


@dataclasses.dataclass(frozen=True)
class CylindricalTables(JeansTables):
    """
    The Jeans tables of a spheroid of a velocity ellipsoid aligned with
    cylinders in one evaluation (see cylindrical_tables): on the radii R
    and heights |z| (arcsec) exp(lnr_zero + i lnr_step) and
    exp(lnz_zero + j lnz_step), arrays of shape (nR, nz): <v_phi>,
    sigma_R, sigma_phi and sigma_z (km/s; see JeansTables).
    """
    lnr_zero: float
    lnr_step: float
    lnz_zero: float
    lnz_step: float
    vphi: np.ndarray
    sigma_r: np.ndarray
    sigma_phi: np.ndarray
    sigma_z: np.ndarray

    def planes(self) -> tuple[np.ndarray, ...]:
        return self.vphi, self.sigma_r, self.sigma_phi, self.sigma_z

    def midplane(self, R: np.ndarray) -> np.ndarray:
        # The row of the lowest height
        return linear_in_log(
            np.stack(self.planes())[:, :, 0], self.lnr_zero, self.lnr_step,
            R)

    def native_range(self) -> tuple[float, ...]:
        return self.lnr_zero, self.lnr_step, self.lnz_zero, self.lnz_step

    def spherical(self) -> bool:
        return False


def _interpolated(
        lnz_nodes: np.ndarray, values: np.ndarray, lnz: np.ndarray
) -> np.ndarray:
    """
    Return the values of a force on rows at the heights lnz (ln z) from
    those at lnz_nodes, by a cubic spline in ln z: of the logarithm of
    its magnitude where its sign holds along a row (a power of z between
    the nodes is then exact), and of the force itself where it does not.
    """
    sign = np.sign(values[:, :1])
    held = np.all(np.sign(values) == sign, axis=1, keepdims=True) \
        & (sign != 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        knots = np.where(held, np.log(sign * values), values)
    spline = scipy.interpolate.CubicSpline(lnz_nodes, knots, axis=1)(lnz)
    return np.where(held, sign * np.exp(spline), spline)


@dataclasses.dataclass(frozen=True)
class CylindricalGroundwork:
    """
    What the light of a spheroid and the gravity of its galaxy alone set
    of its cylindrical Jeans tables in one evaluation
    (see cylindrical_groundwork), the groundwork of the tables, which
    its beta_z and kappa then make (see cylindrical_tables): on the
    radii R and heights |z| of the tables (see CylindricalTables),
    arrays of shape (nR, nz): the density nu of its light, nu sigma_z^2,
    R d(nu sigma_z^2)/dR and R nu (-F_R) (nu times (km/s)^2).
    """
    lnr_zero: float
    lnr_step: float
    nu: np.ndarray
    nu_sz2: np.ndarray
    r_dnu_sz2: np.ndarray
    r_nu_force: np.ndarray


def cylindrical_groundwork(
        light: SpheroidLight,
        rmax: float,
        field: GravityField,
        kpc_per_arcsec: float
) -> CylindricalGroundwork:
    """
    Return the groundwork of the cylindrical Jeans tables of a spheroid
    (see CylindricalGroundwork and CylindricalJeans): of its light, its
    rmax (arcsec), which bounds the tables, in the gravity of its galaxy
    (field), in a galaxy of the given length of an arcsec (kpc).

    The integrals along z are from the heights of the tables up to
    _TAIL_SPAN rmax, in _SUBSTEPS steps between two heights, each exact
    for an integrand that is a power of z between its ends (or by the
    trapezoid rule where it changes sign), with the forces at the
    heights, interpolated between them (see _interpolated); R d(nu
    sigma_z^2)/dR is not differentiated numerically: the forces have no
    curl (dF_z/dR = dF_R/dz), so by parts it is R [int_z^inf (dnu/dR)
    (-F_z) dz' + nu F_R + int_z^inf (dnu/dz') F_R dz'].
    """
    lnr = np.linspace(np.log(rmax / _TABLE_SPAN), np.log(rmax), _TABLE_SIZE)
    # The heights of the tables, every _SUBSTEPS of those of the
    # integrals, which go on beyond rmax at the same step
    step = (lnr[1] - lnr[0]) / _SUBSTEPS
    nz = (_TABLE_SIZE + _TAIL_SIZE - 1) * _SUBSTEPS + 1
    lnz = lnr[0] + step * np.arange(nz)
    heights = slice(0, _TABLE_SIZE * _SUBSTEPS, _SUBSTEPS)
    R, z = np.meshgrid(np.exp(lnr), np.exp(lnz), indexing='ij')
    nu, nu_R, nu_z = light(R, z)
    # In kpc: the forces, at every _SUBSTEPS height and between them by
    # interpolation, smooth where nu can fall steeply; and the
    # derivatives of nu per kpc
    k = kpc_per_arcsec
    nodes = slice(None, None, _SUBSTEPS)
    force_R, force_z = (
        _interpolated(lnz[nodes], force, lnz)
        for force in field.forces(R[:, nodes] * k, z[:, nodes] * k))
    nu_R, nu_z = nu_R / k, nu_z / k

    def from_above(integrand: np.ndarray) -> np.ndarray:
        # int_z^inf of integrand dz (kpc), as int of integrand z d(ln
        # z): each step exactly for a power of z between its ends, or by
        # the trapezoid rule where it changes sign or is flat
        g = integrand * z * k
        g1, g2 = g[:, :-1], g[:, 1:]
        ratio = np.divide(g1, g2, out=np.zeros_like(g1), where=g2 != 0)
        power = (ratio > 0) & (ratio != 1)
        steps = np.where(
            power, (g1 - g2) * step / np.log(np.where(power, ratio, 2.0)),
            (g1 + g2) / 2 * step)
        return np.concatenate(
            (np.cumsum(steps[:, ::-1], axis=1)[:, ::-1],
             np.zeros((len(lnr), 1))), axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        nu_sz2 = from_above(nu * -force_z)
        r_dnu_sz2 = R * k * (
            from_above(nu_R * -force_z) + nu * force_R
            + from_above(nu_z * force_R))
        r_nu_force = R * k * nu * -force_R
    table = slice(None), heights
    return CylindricalGroundwork(
        float(lnr[0]), float(lnr[1] - lnr[0]), nu[table], nu_sz2[table],
        r_dnu_sz2[table], r_nu_force[table])


def cylindrical_tables(
        kinematics_params: ParamValues,
        groundwork: CylindricalGroundwork,
        unsolved_light: float
) -> CylindricalTables:
    """
    Return the cylindrical Jeans tables of a spheroid
    (see CylindricalJeans): of the values of its parameters beta_z and
    kappa, their groundwork (see cylindrical_groundwork), and the
    largest share of its light that they may leave without a solution
    (see split_rotation).

    Raises
    ------
    ModelEvaluationError
        If beta_z is not below 1, or <v_phi^2> is negative for more than
        that share of its light.
    """
    beta_z = float(kinematics_params['beta_z'])
    kappa = float(kinematics_params['kappa'])
    if not beta_z < 1:
        raise ModelEvaluationError(
            f"the Jeans equations have no solution at beta_z = {beta_z}: "
            f"sigma_R^2 = sigma_z^2 / (1 - beta_z)")
    b = 1 / (1 - beta_z)
    nu = groundwork.nu
    with np.errstate(divide='ignore', invalid='ignore'):
        nu_vphi2 = (b * (groundwork.r_dnu_sz2 + groundwork.nu_sz2)
                    + groundwork.r_nu_force)
        sz2 = groundwork.nu_sz2 / nu
        vphi2 = nu_vphi2 / nu
        sr2 = b * sz2
    # The rings of the points, within the sphere of rmax (the last
    # radius and height)
    R = np.exp(
        groundwork.lnr_zero + groundwork.lnr_step * np.arange(len(nu)))
    volume = np.outer(R ** 2, R)
    volume[np.hypot(R[:, None], R) > R[-1]] = 0
    vphi, sphi, unsolved = split_rotation(
        nu, volume, vphi2, sr2, kappa, unsolved_light, f"beta_z = {beta_z}")
    values = [
        np.where(nu > 0, value, 0.0)
        for value in (vphi, np.sqrt(sr2), sphi, np.sqrt(sz2))]
    return CylindricalTables(
        unsolved, groundwork.lnr_zero, groundwork.lnr_step,
        groundwork.lnr_zero, groundwork.lnr_step,
        *values)


class CylindricalJeans(JeansMotion):
    """
    The stars of a spheroid in a steady state in the gravity of its
    galaxy, by the Jeans equations with their velocity ellipsoid aligned
    with cylinders (JAM_cyl, Cappellari 2008): at each (R, z), from the
    forces F_R and F_z of all the mass of the galaxy and the density nu
    of the light of the spheroid (its whole profile),

        nu sigma_z^2 = int_z^inf nu (-F_z) dz'
        nu <v_phi^2> = b [R d(nu sigma_z^2)/dR + nu sigma_z^2]
                       + R nu (-F_R)
        sigma_R^2 = b sigma_z^2,  b = 1 / (1 - beta_z)

    of the anisotropy beta_z = 1 - sigma_z^2 / sigma_R^2, and the split
    of <v_phi^2> into rotation and dispersion of kappa (0: none; 1: that
    of an isotropic rotator where beta_z = 0; of the other sign:
    counter-rotation; see split_rotation, with sigma_phi = sigma_R), two
    parameters. No model (a ModelEvaluationError) if <v_phi^2> is
    negative for more than a share of the light (see split_rotation).
    See JeansMotion.

    It is that of a spheroid of the given rmax (arcsec, which bounds its
    tables) and share: its tables in each evaluation (its state,
    see cylindrical_tables).
    """

    @staticmethod
    def table_shape() -> tuple[int, int]:
        return _TABLE_SHAPE

    @staticmethod
    def spherical() -> bool:
        return False

    def pdescs(self) -> dict[str, ParamDesc]:
        return dict(
            beta_z=ParamScalarDesc(
                title='Anisotropy',
                desc="the anisotropy, 1 - sigma_z^2 / sigma_R^2",
                max=1, max_exclusive=True, unit='', default=0),
            kappa=ParamScalarDesc(
                title='Rotation factor',
                desc="the rotation, the share of <v_phi^2> - sigma_R^2 "
                     "whose square root is the mean rotation",
                unit='', default=1))

    def _groundwork(
            self,
            light: SpheroidLight,
            field: GravityField,
            kpc_per_arcsec: float
    ) -> CylindricalGroundwork:
        return cylindrical_groundwork(
            light, self._rmax, field, kpc_per_arcsec)

    def state(
            self, values: ParamValues, groundwork: object
    ) -> CylindricalTables:
        if not isinstance(groundwork, CylindricalGroundwork):
            raise ValueError(
                "the cylindrical Jeans kinematics of a spheroid need the "
                "groundwork of its tables (see CylindricalGroundwork)")
        return cylindrical_tables(values, groundwork, self._unsolved_light)
