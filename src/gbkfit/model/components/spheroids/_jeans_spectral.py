"""
The spectral solver of the Jeans equations of a spheroid with its
velocity ellipsoid aligned with spheres (JAM 9: Cappellari 2026, MNRAS
549, stag420, hereafter C26; as JamPy 9.1, jam_axi_intr): <v_r^2> by
Chebyshev collocation in ln r and the polar angle
(see spectral_moments), from what the light and the gravity alone set of
it (SpectralGroundwork). For light that goes on at every radius, whose
slope changes smoothly (e.g. a Sersic profile, a sum of Gaussians): one
of bumps or cusps, or that ends, gives it tables that zigzag
(see _jeans_march).

References
----------
Cappellari M., 2026, MNRAS 549, stag420 (C26)
Trefethen L. N., 2000, Spectral Methods in MATLAB, SIAM
"""

import dataclasses
import functools
import math

import numpy as np

from gbkfit.params import ModelEvaluationError
from ...gravity.gravities import GravityField
from .._profile_light import SpheroidLight
from ._jeans import SPHERICAL_TABLE_SHAPE


# The collocation grid (see spectral_groundwork): Chebyshev points of
# the second kind, _NRAD in ln r from r_out / _SPAN to r_out and _NANG
# in the polar angle from 0 to pi / 2 (C26 Sec 3.2; the grid of JamPy,
# nrad = nang log10(r_out / r_in)); r_out, the largest radius within
# rmax where the light is above _FAINTEST of its brightest (far from the
# underflow of floats); and the tables (see SPHERICAL_TABLE_SHAPE),
# their radii geometric over the same range
_NRAD = 30
_NANG = 10
_SPAN = 1e4
_FAINTEST = 1e-30
_TABLE_NR, _TABLE_NTHETA = SPHERICAL_TABLE_SHAPE


@functools.cache
def _chebyshev(n: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the n Chebyshev points of the second kind, from -1 to 1, and
    their differentiation matrix (Trefethen 2000, ch 6; C26 eq 15).
    """
    k = np.arange(n)
    x = -np.cos(np.pi * k / (n - 1))
    c = np.where((k == 0) | (k == n - 1), 2.0, 1.0) * (-1.0) ** k
    d = np.outer(c, 1 / c) / (np.subtract.outer(x, x) + np.eye(n))
    return x, d - np.diag(d.sum(axis=1))


@functools.cache
def _barycentric(n: int, npoints: int) -> np.ndarray:
    """
    Return the matrix of the barycentric interpolation (C26 eq 27) from
    the n Chebyshev points of the second kind (see _chebyshev) to
    npoints points evenly spaced over the same interval [-1, 1].
    """
    x, _ = _chebyshev(n)
    w = (-1.0) ** np.arange(n)
    w[[0, -1]] /= 2
    points = np.linspace(-1, 1, npoints)
    diff = np.subtract.outer(points, x)
    exact = np.isclose(diff, 0, atol=1e-14)
    with np.errstate(divide='ignore'):
        terms = np.where(exact, 0.0, w / np.where(exact, 1.0, diff))
    matrix = terms / terms.sum(axis=1, keepdims=True)
    rows = exact.any(axis=1)
    matrix[rows] = exact[rows].astype(float)
    return matrix


@dataclasses.dataclass(frozen=True)
class SpectralGroundwork:
    """
    What the light of a spheroid and the gravity of its galaxy alone set
    of its spherical Jeans tables in one evaluation, for the spectral
    solver (see spectral_groundwork), the groundwork of the tables,
    which its anisotropy and rotation then make (see spectral_moments):
    on the collocation grid of ln r (from lnr_min to lnr_max) and the
    polar angle theta, arrays of shape (nrad, nang): r (arcsec), theta,
    the slopes of ln(nu) of the light along ln r and theta, the source
    r dPhi/dz and dPhi/dln r ((km/s)^2), and at the outer radius, of
    each angle, the parts of the slope mu of <v_r^2> there (C26 eq 21)
    but the anisotropy: delta, gamma and gamma'; and on the tables,
    their radii and angles and the density nu of the light.
    """
    lnr_min: float
    lnr_max: float
    r: np.ndarray
    theta: np.ndarray
    dlnnu_dlnr: np.ndarray
    dlnnu_dtheta: np.ndarray
    source: np.ndarray
    dphi_dlnr: np.ndarray
    delta: np.ndarray
    gamma: np.ndarray
    gamma_slope: np.ndarray
    table_r: np.ndarray
    table_theta: np.ndarray
    table_nu: np.ndarray


def _visible_radius(light: SpheroidLight, rmax: float) -> float:
    """
    Return the largest radius (arcsec) up to rmax where the light of a
    spheroid is above _FAINTEST of its brightest point at every polar
    angle: beyond (e.g. of a Gaussian profile far within a large rmax,
    or on the axis of a flattened one, the faintest side), its density
    can be 0 in floats, which the logarithm of the density of the
    collocation cannot take.
    """
    r = np.geomspace(rmax / _SPAN, rmax, 256)[:, None]
    theta = np.linspace(0, np.pi / 2, 5)
    nu, _, _ = light(r * np.sin(theta), r * np.cos(theta))
    lit = np.all(nu > _FAINTEST * np.max(nu), axis=1)
    return float(r[np.flatnonzero(lit)[-1], 0]) if lit.any() else rmax


def spectral_groundwork(
        light: SpheroidLight,
        rmax: float,
        field: GravityField,
        kpc_per_arcsec: float
) -> SpectralGroundwork:
    """
    Return the groundwork of the spectral solver of the spherical Jeans
    tables of a spheroid (see SpectralGroundwork): of its light (that
    goes on at every radius), its rmax (arcsec), in the gravity of its
    galaxy (field), in a galaxy of the given length of an arcsec (kpc).
    The slopes of ln(nu) are those of the differentiation matrices of
    the grid (as JamPy by default, C26 Sec 4: smooth, where the
    derivatives of the light have steps, e.g. of the table of a Sersic
    profile).
    """
    xi, d_xi = _chebyshev(_NRAD)
    eta, d_eta = _chebyshev(_NANG)
    lnr_max = math.log(_visible_radius(light, rmax))
    lnr_min = lnr_max - math.log(_SPAN)
    lnr = lnr_min + (xi + 1) / 2 * (lnr_max - lnr_min)
    r, theta = np.meshgrid(np.exp(lnr), np.pi / 4 * (eta + 1), indexing='ij')
    R, z = r * np.sin(theta), r * np.cos(theta)
    nu, _, _ = light(R, z)
    if not np.all(nu > 0):
        raise ModelEvaluationError(
            f"the spectral Jeans solver of a spheroid needs light at every "
            f"point of its grid, but the light of the spheroid is 0 at "
            f"points within {math.exp(lnr_max):.3g} arcsec of its centre")
    lnnu = np.log(nu)
    d_lnr = 2 / (lnr_max - lnr_min) * d_xi
    dlnnu_dlnr = d_lnr @ lnnu
    dlnnu_dtheta = 4 / np.pi * (lnnu @ d_eta.T)
    k = kpc_per_arcsec
    force_R, force_z = field.forces(R * k, z * k)
    source = -r * k * force_z
    dphi_dlnr = -(R * force_R + z * force_z) * k
    # The slopes at the outer radius along ln r, C26 eq 21
    with np.errstate(divide='ignore', invalid='ignore'):
        delta = -(d_lnr @ np.log(np.maximum(dphi_dlnr, 1e-300)))[-1]
    gamma = -dlnnu_dlnr[-1]
    gamma_slope = -(d_lnr @ dlnnu_dlnr)[-1]
    # The light on the tables
    tr, tt = np.meshgrid(
        np.exp(np.linspace(lnr_min, lnr_max, _TABLE_NR)),
        np.linspace(0, np.pi / 2, _TABLE_NTHETA), indexing='ij')
    table_nu, _, _ = light(tr * np.sin(tt), tr * np.cos(tt))
    return SpectralGroundwork(
        lnr_min, lnr_max, r, theta, dlnnu_dlnr, dlnnu_dtheta, source,
        dphi_dlnr, delta, gamma, gamma_slope, tr, tt, table_nu)


def solve_radial(
        groundwork: SpectralGroundwork,
        beta: np.ndarray,
        dbeta_dtheta: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return <v_r^2> and <v_phi^2> ((km/s)^2) on the collocation grid of
    the groundwork of a spheroid (see SpectralGroundwork), of the
    anisotropy beta and its derivative along theta there: the solution
    of C26 eq 8,

        -cos(theta) d<v_r^2>/dln r
            + (1 - beta) sin(theta) d<v_r^2>/dtheta
            + C <v_r^2> = r dPhi/dz,
        C = sin(theta) [(1 - beta) dln(nu)/dtheta - dbeta/dtheta]
            - cos(theta) [dln(nu)/dln r + 2 beta],

    by Chebyshev collocation (C26 Sec 3.2), with its outer condition
    (eqs 20-22)

        d<v_r^2>/dln r + mu <v_r^2> = 0,
        mu = delta + gamma' / (gamma - 2 beta + delta),

    and eq 10.
    """
    _, d_xi = _chebyshev(_NRAD)
    _, d_eta = _chebyshev(_NANG)
    d_lnr = 2 / (groundwork.lnr_max - groundwork.lnr_min) * d_xi
    d_theta = 4 / np.pi * d_eta
    theta = groundwork.theta
    sin_t, cos_t = np.sin(theta), np.cos(theta)
    c_rad = -cos_t * np.ones_like(beta)
    c_ang = (1 - beta) * sin_t
    c_dec = sin_t * ((1 - beta) * groundwork.dlnnu_dtheta - dbeta_dtheta) \
        - cos_t * (groundwork.dlnnu_dlnr + 2 * beta)
    rhs = groundwork.source.copy()
    mu = groundwork.delta + groundwork.gamma_slope \
        / (groundwork.gamma - 2 * beta[-1] + groundwork.delta)
    c_rad[-1], c_ang[-1], c_dec[-1], rhs[-1] = 1.0, 0.0, mu, 0.0
    nrad, nang = theta.shape
    operator = np.zeros((nrad, nang, nrad, nang))
    j = np.arange(nang)
    i = np.arange(nrad)
    operator[:, j, :, j] = c_rad.T[:, :, None] * d_lnr
    operator[i, :, i, :] += c_ang[:, :, None] * d_theta
    operator = operator.reshape(nrad * nang, -1)
    operator[np.diag_indices_from(operator)] += c_dec.ravel()
    try:
        vr2 = np.linalg.solve(operator, rhs.ravel()).reshape(nrad, nang)
    except np.linalg.LinAlgError:
        raise ModelEvaluationError(
            "the Jeans equations of the spheroid on spheres have no "
            "solution at these values (their system is singular)") from None
    vphi2 = vr2 * (1 + beta + groundwork.dlnnu_dlnr) + d_lnr @ vr2 \
        + groundwork.dphi_dlnr
    return vr2, vphi2


def spectral_moments(
        groundwork: SpectralGroundwork,
        beta: np.ndarray,
        dbeta: np.ndarray,
        table_beta: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Return the density nu of the light, beta, <v_r^2> and <v_phi^2> on
    the points of the tables of the groundwork of the spectral solver of
    the spherical Jeans tables of a spheroid (see SpectralGroundwork),
    of beta and its derivative along theta at fixed r on its collocation
    grid, and beta on its tables: <v_r^2> and <v_phi^2> solved
    (see solve_radial), then on the tables by the barycentric
    interpolation of the grid (C26 Sec 3.6).
    """
    vr2, vphi2 = solve_radial(groundwork, beta, dbeta)
    rows = _barycentric(_NRAD, _TABLE_NR)
    cols = _barycentric(_NANG, _TABLE_NTHETA)
    sr2 = np.maximum(rows @ vr2 @ cols.T, 0)
    return groundwork.table_nu, table_beta, sr2, rows @ vphi2 @ cols.T


def spectral_range(
        groundwork: SpectralGroundwork
) -> tuple[float, float, float]:
    """
    Return the range of the tables of the groundwork of the spectral
    solver (see SpectralGroundwork): ln r of their first radius, the
    step of ln r, and the step of the angle.
    """
    return (groundwork.lnr_min,
            (groundwork.lnr_max - groundwork.lnr_min) / (_TABLE_NR - 1),
            np.pi / 2 / (_TABLE_NTHETA - 1))
