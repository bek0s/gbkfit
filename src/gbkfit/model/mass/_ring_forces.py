"""
The forces of thin Gaussian rings off their plane
(see surfaces.SurfaceGaussRing): F_R(R, z) and F_z(R, z), per G and the
peak surface density, the integrals over the radii a of the ring of its
profile S(a) = exp(-(a - p)^2 / (2 s^2)) times the kernels of a sheet
(see _disk_forces),

    k_R = -2 a / (R D) [K(m) - E(m) (1 + 2 R d / rho^2)],
    k_z = -4 a zeta E(m) / (rho^2 D) sign(z),

d = a - R, zeta = |z|, rho^2 = d^2 + zeta^2, D^2 = (a + R)^2 + zeta^2
and m = 1 - rho^2 / D^2. One set of Gauss-Legendre nodes serves all the
points; the parts of S k that no fixed nodes resolve near a = R, close
to the plane, are taken out and integrated in closed form:

- Its poles at a = c = R + i zeta and its conjugate: near them, S k_R
  is Re gamma / (a - c) and S k_z is -Im gamma / (a - c), of the
  residue gamma = S(c) 2 c / (R^2 + i R zeta)^(1/2), whose integral is
  gamma ln((hi - c) / (lo - c)).
- Its logarithm lambda(a) ln rho^2, from those of K(m) and E(m) at
  m -> 1 (DLMF 19.12.1-2), with lambda smooth: its Taylor polynomial P
  at R to d^3 times ln((d^2 + zeta^2) / (d^2 + l^2)), l = min(s, R),
  integrated in closed form (see _local_logs). What remains,
  (lambda - P) ln rho^2 + P ln(d^2 + l^2), is smooth on the scale of l.

The nodes: panels of 3 s, of 12 nodes each, within 8.6 s of the peak
(beyond, S is below 1e-16). Beyond 3 s from the plane, the poles are
far enough from the nodes that nothing is taken out. Near the axis
(R < 2 s, where the ring reaches it), the kernels have branch points at
a = -R +- i zeta: there the first 2 s are in 20 panels of widths
halving toward 0, of 8 nodes each.

Accuracy (2026-12-20, against adaptive quadrature of the kernels, at
rings of widths from 0.02 to 0.4 of their peak radius and at the
centre): within about 2e-7 of 2 pi S_0 (the jump of F_z across the
ring), and that of F_R in the plane within 2e-7 of its circular
velocity (see surfaces._ring_vcirc2). The method of the other disks
(see _disk_forces) is to about 2e-6, at 10 to 20 times the cost: its
weights, which change with the width of the ring, are built at each
call (notes/model/ring-force/REPORT.md).
"""

import numpy as np
import numpy.typing as npt
import scipy.special

from . import _quadrature
from ._rings import thick_kernel, vertical_kernel
from .base import Axis


# The nodes (in dispersions of the ring): panels of this width, of this
# many nodes each, within this reach of the peak
_REACH = 8.6
_PANEL_WIDTH = 3.0
_PANEL_NODES = 12

# The nodes of the points within this many dispersions of the axis,
# where the ring is above this fraction of its peak: from 0 to there,
# this many panels of widths halving toward 0, of this many nodes each
_AXIS_ZONE = 2.0
_AXIS_FLOOR = 1e-12
_AXIS_PANELS = 20
_AXIS_NODES = 8

# The poles and the logarithm are taken out within this many
# dispersions of the plane
_NEAR_PLANE = 3.0

# The step of the central differences of the coefficient of the
# logarithm, relative to min(s, R)
_STEP = 1e-2

# The points of one product of arrays of (points, nodes)
_CHUNK = 512


def ring_force(
        axis: Axis,
        R: npt.ArrayLike,
        z: npt.ArrayLike,
        peak: float,
        sigma: float
) -> np.ndarray:
    """
    Return the radial ('R') or the vertical ('z') force, per G and its
    peak surface density, of the thin Gaussian ring of the peak radius
    and the dispersion sigma (kpc) at the points (R, z) (kpc, of arrays
    that broadcast): 0 at the plane (z), and on the axis (R).
    """
    R, z = np.broadcast_arrays(
        np.asarray(R, dtype=float), np.asarray(z, dtype=float))
    radii, zeta = R.ravel(), np.abs(z).ravel()
    out = np.zeros(radii.shape)
    pulled = radii > 0 if axis == 'R' else zeta > 0
    near_axis = (radii < _AXIS_ZONE * sigma) & _reaches_axis(peak, sigma)
    for points, graded in ((pulled & ~near_axis, False),
                           (pulled & near_axis, True)):
        index = np.flatnonzero(points)
        if index.size:
            nodes = _nodes(peak, sigma, graded)
            for start in range(0, index.size, _CHUNK):
                chunk = index[start:start + _CHUNK]
                out[chunk] = _integral(
                    axis, radii[chunk], zeta[chunk], nodes, peak, sigma)
    if axis == 'z':
        out *= np.sign(z.ravel())
    return out.reshape(R.shape)


def _reaches_axis(peak: float, sigma: float) -> bool:
    """
    Return whether the ring is above _AXIS_FLOOR of its peak on the
    axis.
    """
    return peak < np.sqrt(-2 * np.log(_AXIS_FLOOR)) * sigma


def _nodes(
        peak: float, sigma: float, graded: bool
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Return the nodes of the ring (see the module docstring), graded
    toward the axis or not, their weights, and the radii lo and hi
    between which they are.
    """
    lo = 0.0 if graded else max(0.0, peak - _REACH * sigma)
    hi = peak + _REACH * sigma
    parts = []
    first = lo
    if graded:
        first = min(_AXIS_ZONE * sigma, hi)
        edges = first * 2.0 ** -np.arange(_AXIS_PANELS, -1, -1)
        parts.append(_quadrature.panel_nodes(
            np.concatenate(([0.0], edges)), _AXIS_NODES))
    count = max(1, int(np.ceil((hi - first) / (_PANEL_WIDTH * sigma))))
    parts.append(_quadrature.panel_nodes(
        np.linspace(first, hi, count + 1), _PANEL_NODES))
    return (np.concatenate([a for a, _ in parts]),
            np.concatenate([w for _, w in parts]), lo, hi)


def _profile(a: np.ndarray, peak: float, sigma: float) -> np.ndarray:
    """
    Return the profile of the ring, exp(-(a - peak)^2 / (2 sigma^2)),
    at the radii a (real, or complex for its residues).
    """
    return np.exp(-(a - peak) ** 2 / (2 * sigma ** 2))


def _integral(
        axis: Axis,
        R: np.ndarray,
        zeta: np.ndarray,
        nodes: tuple[np.ndarray, np.ndarray, float, float],
        peak: float,
        sigma: float
) -> np.ndarray:
    """
    Return the force (of the axis, for z > 0) at the points (R, zeta) as
    the integral of S k over the nodes, with its poles and its logarithm
    taken out near the plane (see the module docstring).
    """
    a, weights, lo, hi = nodes
    r, h = R[:, None], zeta[:, None]
    d = a - r
    rho2 = d ** 2 + h ** 2
    if axis == 'z':
        kernel = -vertical_kernel(a, d, r, h)
    else:
        kernel = -thick_kernel(r, a, d, h) / (2 * r)
    integrand = _profile(a, peak, sigma) * kernel
    near = (R > 0) & (zeta < _NEAR_PLANE * sigma)
    # The poles: gamma / (a - c) = gamma (d + i zeta) / rho^2
    c = R + 1j * zeta
    gamma = np.zeros_like(c)
    gamma[near] = _profile(c[near], peak, sigma) * 2 * c[near] / np.sqrt(
        R[near] ** 2 + 1j * R[near] * zeta[near])
    g_re, g_im = gamma.real[:, None], gamma.imag[:, None]
    poles = gamma * (np.log(hi - c) - np.log(lo - c))
    # The logarithm: P ln((d^2 + zeta^2) / (d^2 + l^2)), P of the
    # coefficients b (lowest first)
    b = np.zeros((4, R.size))
    ell = np.full(R.size, sigma)
    ell[near] = np.minimum(sigma, R[near])
    b[:, near] = _taylor(axis, R[near], zeta[near], ell[near], peak, sigma)
    poly = b[3][:, None]
    for coefficient in b[2::-1]:
        poly = poly * d + coefficient[:, None]
    l2 = ell[:, None] ** 2
    logs = poly * np.log1p((h ** 2 - l2) / (d ** 2 + l2))
    closed = np.sum(b * _local_logs(R, zeta, ell, lo, hi), axis=0)
    if axis == 'z':
        rest = integrand + (g_re * h + g_im * d) / rho2 - logs
        return rest @ weights - poles.imag + closed
    rest = integrand - (g_re * d - g_im * h) / rho2 - logs
    return rest @ weights + poles.real + closed


def _taylor(
        axis: Axis,
        R: np.ndarray,
        zeta: np.ndarray,
        ell: np.ndarray,
        peak: float,
        sigma: float
) -> np.ndarray:
    """
    Return the coefficients of d^0 to d^3 (rows) of the Taylor
    polynomial of lambda (see _log_coefficient) at R, at the points
    (R, zeta) (R > 0): by central differences of fourth order, of the
    step _STEP times ell = min(s, R).
    """
    step = _STEP * ell
    f = {k: _log_coefficient(axis, R + k * step, R, zeta, peak, sigma)
         for k in (-2, -1, 0, 1, 2)}
    return np.array([
        f[0],
        (f[-2] - 8 * f[-1] + 8 * f[1] - f[2]) / (12 * step),
        (-f[-2] + 16 * f[-1] - 30 * f[0] + 16 * f[1] - f[2])
        / (24 * step ** 2),
        (-f[-2] + 2 * f[-1] - 2 * f[1] + f[2]) / (12 * step ** 3)])


def _log_coefficient(
        axis: Axis,
        a: np.ndarray,
        R: np.ndarray,
        zeta: np.ndarray,
        peak: float,
        sigma: float
) -> np.ndarray:
    """
    Return lambda(a), the coefficient of ln rho^2 in S(a) k(a) (of the
    axis, for z > 0), at the radii a of the points (R, zeta) (R > 0):
    from the terms -K(1 - m) ln(1 - m) / pi of K(m) and -(K(1 - m) -
    E(1 - m)) ln(1 - m) / pi of E(m), 1 - m = rho^2 / D^2.
    """
    d = a - R
    D2 = (a + R) ** 2 + zeta ** 2
    D = np.sqrt(D2)
    q = (d ** 2 + zeta ** 2) / D2
    # (K(q) - E(q)) / (pi rho^2)
    difference = _k_minus_e(q) / D2
    if axis == 'z':
        pull = 4 * a * zeta * difference / D
    else:
        pull = (2 * a / (R * D) * scipy.special.ellipe(q) / np.pi
                - 4 * a * d * difference / D)
    return _profile(a, peak, sigma) * pull


def _k_minus_e(q: np.ndarray) -> np.ndarray:
    """
    Return (K(q) - E(q)) / (pi q): by its series 1/4 + 3 q / 32 below
    q = 1e-5 (where the difference loses its precision).
    """
    small = q < 1e-5
    q_safe = np.where(small, 1.0, q)
    return np.where(
        small, 0.25 + 3 * q / 32,
        (scipy.special.ellipk(q_safe) - scipy.special.ellipe(q_safe))
        / (np.pi * q_safe))


def _local_logs(
        R: np.ndarray,
        zeta: np.ndarray,
        ell: np.ndarray,
        lo: float,
        hi: float
) -> np.ndarray:
    """
    Return int_lo^hi d^k ln((d^2 + zeta^2) / (d^2 + ell^2)) da,
    d = a - R, for k = 0 to 3 (rows), at the points (R, zeta).
    """
    out = np.zeros((4, R.size))
    z2, l2 = zeta ** 2, ell ** 2
    for edge, sign in ((hi, 1), (lo, -1)):
        e = edge - R
        lq = np.log(e ** 2 + l2)
        ratio = np.log1p((z2 - l2) / (e ** 2 + l2))
        atan_z, atan_l = np.arctan2(e, zeta), np.arctan2(e, ell)
        out += sign * np.array([
            e * ratio + 2 * (zeta * atan_z - ell * atan_l),
            ((e ** 2 + z2) * ratio + (z2 - l2) * lq) / 2,
            e ** 3 / 3 * ratio - 2 / 3 * (
                (l2 - z2) * e + zeta ** 3 * atan_z - ell ** 3 * atan_l),
            ((e ** 4 - z2 ** 2) * ratio + (l2 ** 2 - z2 ** 2) * lq
             + (z2 - l2) * e ** 2) / 4])
    return out
