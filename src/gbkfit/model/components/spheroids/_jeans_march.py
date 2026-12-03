"""
The integral of the pressure of the Jeans equations of a spheroid with
its velocity ellipsoid aligned with spheres along their characteristics
(see march_moments), from what the light and the gravity alone set of it
(MarchForces): for light that ends by design (a profile given at nodes),
whose slope has bumps or cusps, which the spectral solver of C26 cannot
take (see _jeans_spectral). It takes the density alone, as the
cylindrical integral (see _jeans_cyl), which it is at beta = 0, where
the characteristics are lines of constant R.
"""

import dataclasses
import math
import types

import numpy as np

from ...gravity import GravityField
from ._jeans import SPHERICAL_TABLE_SHAPE
from ._light import SpheroidLight


__all__ = [
    'MarchForces',
    'integrate_pressure',
    'march_forces',
    'march_moments',
    'march_range'
]


# The grid of the integral (see march_forces): the radii, geometric from
# rmax / _SPAN to rmax, _SUB levels between two radii of the tables
# (see SPHERICAL_TABLE_SHAPE), then beyond rmax, where the light goes
# on, out to _FAR rmax, in steps of _OUTER_STEP in ln r; the polar
# angles of the tables, from 0 to pi / 2; and _SUBSTEPS steps of the
# characteristic between two levels (to about 1e-3 of sigma, as the
# cylindrical tables, against the cylindrical tables where beta = 0, the
# same model, and the exact solution of a flattened power law in a
# Kepler potential, C26 App B; up to 1e-2 of sigma_phi at the midplane
# where the light falls steeply, where the characteristics from it rise
# far between two levels)
TABLE_NR, TABLE_NTHETA = SPHERICAL_TABLE_SHAPE
_SPAN = 1e4
_SUB = 6
_FAR = 100.0
_OUTER_STEP = 0.15
_SUBSTEPS = 6


@dataclasses.dataclass(frozen=True)
class MarchForces:
    """
    What the light of a spheroid and the gravity of its galaxy alone set
    of its spherical Jeans tables in one evaluation, for the integral
    along the characteristics (see march_forces), the groundwork of the
    tables, which its anisotropy and rotation then make
    (see march_moments): on the levels ln r (from the centre out, the
    first ninner + 1 those of the tables, at every _SUB of them) and the
    polar angles theta of the grid, arrays of shape (nlevels, ntheta):
    the radius r (arcsec), the density nu of the light, r dPhi/dz (nu
    times it is the source of the pressure along the characteristics)
    and dPhi/dln r ((km/s)^2).
    """
    lnr: np.ndarray
    ninner: int
    theta: np.ndarray
    r: np.ndarray
    nu: np.ndarray
    dphi_dz: np.ndarray
    dphi_dlnr: np.ndarray


def march_forces(
        light: SpheroidLight,
        rmax: float,
        field: GravityField,
        kpc_per_arcsec: float
) -> MarchForces:
    """
    Return the groundwork of the spherical Jeans tables of a spheroid
    (see MarchForces and SphericalJeans): of its light, its rmax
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
    return MarchForces(
        lnr, len(inner) - 1, theta, r, nu, r * k * -force_z,
        -(R * force_R + z * force_z) * k)


def integrate_pressure(
        forces: MarchForces, beta: np.ndarray, dbeta_dtheta: np.ndarray
) -> np.ndarray:
    """
    Return the pressure nu <v_r^2> (nu (km/s)^2) on the grid of the
    groundwork of the tables of a spheroid (see MarchForces), of the
    anisotropy beta and its derivative along theta at fixed r there: C26
    eq 7, -cos(theta) dP/dln r + sin(theta) d[(1 - beta) P]/dtheta - 2
    beta cos(theta) P = nu r dPhi/dz, along its characteristics, by the
    native host module, in _SUBSTEPS steps between two levels (see the
    native jeans_spherical_pressure).
    """
    theta = forces.theta
    a = np.sin(theta) * dbeta_dtheta + 2 * beta * np.cos(theta)
    with np.errstate(divide='ignore'):
        log_nu = np.log(forces.nu)
    pressure = np.empty(forces.nu.shape)
    _host_module().jeans_spherical_pressure(
        forces.lnr, forces.nu, log_nu, forces.dphi_dz,
        np.ascontiguousarray(beta, dtype=float), a, _SUBSTEPS, pressure)
    return pressure


def _host_module() -> types.ModuleType:
    """
    Return the native host module, which integrates the pressure (in
    float64 on the host, whatever the driver of the model).
    """
    # Imported here: the host driver needs its native module
    from gbkfit.driver.drivers.host import DriverHost
    return DriverHost().native_module()


def march_moments(
        forces: MarchForces,
        beta: np.ndarray,
        dbeta: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Return the density nu of the light, beta, <v_r^2> and <v_phi^2> on
    the points of the tables (every _SUB level within rmax, every angle)
    of the groundwork of the spherical Jeans tables of a spheroid
    (see MarchForces), of beta and its derivative along theta at fixed r
    on its grid: by the integral of the pressure along the
    characteristics (see integrate_pressure).
    """
    pressure = integrate_pressure(forces, beta, dbeta)
    # C26 eq 4: <v_phi^2> = <v_r^2> (dln P/dln r + 1 + beta) + dPhi/dln
    # r, of the slope of ln P (about straight in ln r where P falls by
    # orders of magnitude; that of P is not): by differences along ln r,
    # or by eq 7, dln P/dln r = [(1 - beta) sin(theta) dln P/dtheta - a
    # - r dPhi/dz / <v_r^2>] / cos(theta), of differences along theta;
    # the second weighs cos^2(theta), the first sin^2(theta): near the
    # axis, where the light of a flattened profile given at nodes ends
    # on the way out, differences along ln r are not to be trusted, and
    # near the midplane, the second is not finite
    theta = forces.theta
    sin_t, cos_t = np.sin(theta), np.cos(theta)
    a = sin_t * dbeta + 2 * beta * cos_t
    with np.errstate(divide='ignore', invalid='ignore'):
        lnp = np.log(np.where(pressure > 0, pressure, np.nan))
        along_r = np.gradient(lnp, forces.lnr, axis=0)
        along_theta = np.gradient(lnp, theta, axis=1)
        sr2 = np.where(forces.nu > 0, pressure / forces.nu, 0.0)
        by_eq7 = cos_t * sr2 * ((1 - beta) * sin_t * along_theta - a) \
            - cos_t * forces.dphi_dz
        vphi2 = sin_t ** 2 * sr2 * along_r \
            + by_eq7 + sr2 * (1 + beta) + forces.dphi_dlnr
    table = slice(0, forces.ninner + 1, _SUB), slice(None)
    nu, beta = forces.nu[table], beta[table]
    sr2, vphi2 = sr2[table], vphi2[table]
    vphi2 = np.where((nu > 0) & np.isfinite(vphi2), vphi2, 0.0)
    return nu, beta, sr2, vphi2


def march_range(forces: MarchForces) -> tuple[float, float, float]:
    """
    Return the range of the tables of the groundwork of the spherical
    Jeans tables of a spheroid (see MarchForces): ln r of their first
    radius, the step of ln r, and the step of the angle.
    """
    lnr = forces.lnr
    return (float(lnr[0]), float(lnr[_SUB] - lnr[0]),
            float(forces.theta[1] - forces.theta[0]))
