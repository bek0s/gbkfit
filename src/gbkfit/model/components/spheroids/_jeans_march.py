"""
The integral of the pressure of the Jeans equations of a spheroid with
its velocity ellipsoid aligned with spheres along their characteristics
(see march_moments), from what the light and the gravity alone set of it
(MarchGroundwork): for light that ends by design (a profile given at
nodes), whose slope has bumps or cusps, which the spectral solver of C26
cannot take (see _jeans_spectral). It takes the density alone, as the
cylindrical integral (see _jeans_cyl), which it is at beta = 0, where
the characteristics are lines of constant R.
"""

import dataclasses
import math
import types

import numpy as np

from gbkfit.driver import DriverHost
from ...gravity.gravities import GravityField
from .._profile_light import SpheroidLight
from ._jeans import SPHERICAL_TABLE_SHAPE


# The grid of the integral (see march_groundwork): the radii, geometric
# from rmax / _SPAN to rmax, _SUB levels between two radii of the tables
# (see SPHERICAL_TABLE_SHAPE), then beyond rmax, where the light goes
# on, out to _FAR rmax, in steps of _OUTER_STEP in ln r; the polar
# angles of the tables, from 0 to pi / 2; and _SUBSTEPS steps of the
# characteristic between two levels (to about 1e-3 of sigma, as the
# cylindrical tables, against the cylindrical tables where beta = 0, the
# same model, and the exact solution of a flattened power law in a
# Kepler potential, C26 App B; up to 1e-2 of sigma_phi at the midplane
# where the light falls steeply, where the characteristics from it rise
# far between two levels: there, a model that does not rotate shows a
# rotation of up to 0.1 sigma at kappa = 1, the square root of the error
# of <v_phi^2>; an error of the integral, which slopes of ln P by cubic
# splines leave as it is)
TABLE_NR, TABLE_NTHETA = SPHERICAL_TABLE_SHAPE
_SPAN = 1e4
_SUB = 6
_FAR = 100.0
_OUTER_STEP = 0.15
_SUBSTEPS = 6


@dataclasses.dataclass(frozen=True)
class MarchGroundwork:
    """
    What the light of a spheroid and the gravity of its galaxy alone set
    of its spherical Jeans tables in one evaluation, for the integral
    along the characteristics (see march_groundwork), the groundwork of
    the tables, which its anisotropy and rotation then make
    (see march_moments): on the levels ln r (from the centre out, the
    first ninner + 1 those of the tables, at every _SUB of them) and the
    polar angles theta of the grid, arrays of shape (nlevels, ntheta):
    the radius r (arcsec), the density nu of the light, the source
    r dPhi/dz (nu times it is the source of the pressure along the
    characteristics) and dPhi/dln r ((km/s)^2).
    """
    lnr: np.ndarray
    ninner: int
    theta: np.ndarray
    r: np.ndarray
    nu: np.ndarray
    source: np.ndarray
    dphi_dlnr: np.ndarray


def march_groundwork(
        light: SpheroidLight,
        rmax: float,
        field: GravityField,
        kpc_per_arcsec: float
) -> MarchGroundwork:
    """
    Return the groundwork of the spherical Jeans tables of a spheroid
    (see MarchGroundwork and SphericalJeans): of its light, its rmax
    (arcsec), which bounds the tables, in the gravity of its galaxy
    (field), in a galaxy of the given length of an arcsec (kpc). The
    grid goes on beyond rmax to where the light ends
    (see SpheroidLight.extent), or to _FAR rmax, where the pressure of
    the light beyond is 0.
    """
    inner = np.linspace(
        math.log(rmax / _SPAN), math.log(rmax), (TABLE_NR - 1) * _SUB + 1)
    far = math.log(min(light.extent(), _FAR * rmax))
    nouter = max(0, math.ceil((far - inner[-1]) / _OUTER_STEP))
    outer = inner[-1] + (far - inner[-1]) * np.arange(1, nouter + 1) \
        / max(nouter, 1)
    lnr = np.concatenate((inner, outer))
    theta = np.linspace(0, np.pi / 2, TABLE_NTHETA)
    r = np.exp(lnr)[:, None] * np.ones_like(theta)
    R, z = r * np.sin(theta), r * np.cos(theta)
    nu, _, _ = light(R, z)
    k = kpc_per_arcsec
    force_R, force_z = field.forces(R * k, z * k)
    return MarchGroundwork(
        lnr, len(inner) - 1, theta, r, nu, r * k * -force_z,
        -(R * force_R + z * force_z) * k)


def integrate_pressure(
        groundwork: MarchGroundwork, beta: np.ndarray, dbeta_dtheta: np.ndarray
) -> np.ndarray:
    """
    Return the pressure nu <v_r^2> (nu (km/s)^2) on the grid of the
    groundwork of the tables of a spheroid (see MarchGroundwork), of the
    anisotropy beta and its derivative along theta at fixed r there: C26
    eq 7, -cos(theta) dP/dln r + sin(theta) d[(1 - beta) P]/dtheta - 2
    beta cos(theta) P = nu r dPhi/dz, along its characteristics, by the
    native host module, in _SUBSTEPS steps between two levels (see the
    native jeans_spherical_pressure).
    """
    theta = groundwork.theta
    a = np.sin(theta) * dbeta_dtheta + 2 * beta * np.cos(theta)
    with np.errstate(divide='ignore'):
        log_nu = np.log(groundwork.nu)
    pressure = np.empty(groundwork.nu.shape)
    _host_module().jeans_spherical_pressure(
        groundwork.lnr, groundwork.nu, log_nu, groundwork.source,
        np.ascontiguousarray(beta, dtype=float), a, _SUBSTEPS, pressure)
    return pressure


def _host_module() -> types.ModuleType:
    """
    Return the native host module, which integrates the pressure (in
    float64 on the host, whatever the driver of the model).
    """
    return DriverHost().native_module()


def _slope(values: np.ndarray, x: np.ndarray, axis: int) -> np.ndarray:
    """
    Return the derivative of values along an axis of the points x (NaN
    marks no value): by central differences of second order (as
    np.gradient) between two values, one-sided next to one, and NaN
    elsewhere, so that a slope at the end of the light takes the light
    alone.
    """
    values = np.moveaxis(values, axis, 0)
    step = np.diff(x).reshape((-1,) + (1,) * (values.ndim - 1))
    gap = np.full((1,) * values.ndim, np.nan)
    ahead = np.concatenate((
        np.diff(values, axis=0) / step,
        np.broadcast_to(gap, values[:1].shape)))
    behind = np.roll(ahead, 1, axis=0)
    h_ahead = np.concatenate((step, gap))
    h_behind = np.concatenate((gap, step))
    central = (h_ahead * behind + h_behind * ahead) / (h_behind + h_ahead)
    slope = np.where(
        np.isfinite(central), central,
        np.where(np.isfinite(ahead), ahead, behind))
    return np.moveaxis(slope, 0, axis)


def march_moments(
        groundwork: MarchGroundwork,
        beta: np.ndarray,
        dbeta: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Return the density nu of the light, beta, <v_r^2> and <v_phi^2> on
    the points of the tables (every _SUB level within rmax, every angle)
    of the groundwork of the spherical Jeans tables of a spheroid
    (see MarchGroundwork), of beta and its derivative along theta at
    fixed r on its grid: by the integral of the pressure along the
    characteristics (see integrate_pressure).
    """
    pressure = integrate_pressure(groundwork, beta, dbeta)
    # C26 eq 4: <v_phi^2> = <v_r^2> (dln P/dln r + 1 + beta) + dPhi/dln
    # r, of the slope of ln P (about straight in ln r where P falls by
    # orders of magnitude; that of P is not): along ln r, or by eq 7,
    # dln P/dln r = [(1 - beta) sin(theta) dln P/dtheta - a - r dPhi/dz
    # / <v_r^2>] / cos(theta), of the slope along theta; the second
    # weighs cos^2(theta), the first sin^2(theta): near the axis, where
    # the light of a flattened profile given at nodes ends on the way
    # out, slopes along ln r are not to be trusted, and near the
    # midplane, the second is not finite. The slopes are one-sided where
    # the light ends (see _slope)
    theta = groundwork.theta
    sin_t, cos_t = np.sin(theta), np.cos(theta)
    a = sin_t * dbeta + 2 * beta * cos_t
    with np.errstate(divide='ignore', invalid='ignore'):
        lnp = np.log(np.where(pressure > 0, pressure, np.nan))
        along_r = _slope(lnp, groundwork.lnr, axis=0)
        along_theta = _slope(lnp, theta, axis=1)
        sr2 = np.where(groundwork.nu > 0, pressure / groundwork.nu, 0.0)
        by_eq7 = cos_t * sr2 * ((1 - beta) * sin_t * along_theta - a) \
            - cos_t * groundwork.source
        vphi2 = sin_t ** 2 * sr2 * along_r \
            + by_eq7 + sr2 * (1 + beta) + groundwork.dphi_dlnr
    table = slice(0, groundwork.ninner + 1, _SUB), slice(None)
    nu, beta = groundwork.nu[table], beta[table]
    sr2, vphi2 = sr2[table], vphi2[table]
    vphi2 = np.where(nu > 0, vphi2, 0.0)
    return nu, beta, sr2, vphi2


def march_range(groundwork: MarchGroundwork) -> tuple[float, float, float]:
    """
    Return the range of the tables of the groundwork of the spherical
    Jeans tables of a spheroid (see MarchGroundwork): ln r of their
    first radius, the step of ln r, and the step of the angle.
    """
    lnr = groundwork.lnr
    return (float(lnr[0]), float(lnr[_SUB] - lnr[0]),
            float(groundwork.theta[1] - groundwork.theta[0]))
