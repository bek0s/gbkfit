"""
The numerics of spherical densities, of mass and light alike: a
projected density given at radial nodes (NodewiseSigma) and its exact
deprojection, the tables of a profile (ProfileTables; those of the
deprojected Sersic profile), the projected mass within circles and the
surface density of a spherical density, its potential, and, of its
enclosed mass, its circular velocity, forces and mass in cells.
"""

import dataclasses
import functools
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import scipy.integrate
import scipy.interpolate
import scipy.special

from gbkfit.constants import G
from gbkfit.math.interpolation import INTERPOLATORS
from gbkfit.params import ModelEvaluationError


__all__ = [
    'NodewiseSigma',
    'ProfileTables',
    'abel_projection',
    'projected_mass',
    'sersic_b',
    'sersic_density_table',
    'sersic_tables',
    'spherical_cell_masses',
    'spherical_forces',
    'spherical_potential',
    'spherical_vcirc2'
]


class NodewiseSigma:
    """
    A projected density S(R) given at radial nodes x_0 = 0 < x_1 < ... <
    x_n (in any unit of length), interpolated between them (a polynomial
    of R of degree 3 at most on each piece [x_i, x_i+1],
    see math.interpolation), 0 at the last node and beyond it; seen as
    the face-on surface density of a sphere. The density of the sphere
    is its Abel deprojection

        rho(r) = -1/pi int_r^inf S'(R) / sqrt(R^2 - r^2) dR,

    with S' a quadratic alpha + beta R + gamma R^2 on each piece: the
    sum over the pieces beyond r of alpha K_0 + beta K_1 + gamma K_2
    between max(a, r) and b, K_n the antiderivative of R^n / sqrt(R^2 -
    r^2) (K_0 = acosh(R / r), K_1 = sqrt(R^2 - r^2), K_n = R^(n-1) K_1 /
    n + (n - 1) / n r^2 K_n-2). It has a logarithmic cusp at the centre
    where S falls there (S'(0) < 0), and its derivative a singularity of
    1 / sqrt(x^2 - r^2) within each node x where S' jumps (between
    linear pieces), which integrals of it take. Its mass within the
    sphere of radius r,

        M(r) = -4 int_0^inf S'(R) I(R, r) dR,

    I(R, r) = int_0^min(r, R) s^2 / sqrt(R^2 - s^2) ds (pi R^2 / 4
    within r, (R^2 asin(r / R) - r sqrt(R^2 - r^2)) / 2 beyond it), and
    the outer part of its potential, 4 pi int_r^inf rho s ds = -4
    int_r^inf S'(R) sqrt(R^2 - r^2) dR, are as exact (see _k_terms). A
    projected density that rises outward too steeply has a negative
    density, of no model; the callers check
    (see mass.profiles.ProfileNodewise).

    Parameters
    ----------
    nodes : array_like
        The radii of the nodes, from 0, increasing; at least two.
    values : array_like
        The projected density at each node, 0 at the last.
    interp : str
        The interpolation between the nodes: 'linear', 'akima' or
        'pchip' (see math.interpolation.INTERPOLATORS).
    """

    def __init__(
            self, nodes: npt.ArrayLike, values: npt.ArrayLike, interp: str
    ):
        nodes = np.asarray(nodes, dtype=float)
        values = np.asarray(values, dtype=float)
        # The coefficients of the powers 3 to 0 of t = R - a on each
        # piece [a, b], and those of the powers of R
        local = INTERPOLATORS[interp](nodes, values).pieces()
        a, b = nodes[:-1], nodes[1:]
        d3, d2, d1, d0 = local
        p3 = d3
        p2 = d2 - 3 * d3 * a
        p1 = d1 - 2 * d2 * a + 3 * d3 * a ** 2
        p0 = d0 - d1 * a + d2 * a ** 2 - d3 * a ** 3
        # S' at the end of each piece, and its jump there, to that of
        # the next piece, or to 0 beyond the last node
        h = b - a
        end_slopes = d1 + 2 * d2 * h + 3 * d3 * h ** 2
        self._nodes = nodes
        self._local = local
        self._a, self._b = a, b
        self._powers = np.stack((p0, p1, p2, p3))
        self._jumps = np.append(d1[1:], 0.0) - end_slopes

    def nodes(self) -> np.ndarray:
        """Return the radii of its nodes."""
        return self._nodes

    def local_pieces(self) -> np.ndarray:
        """
        Return its polynomial on each piece, of shape (4, n) for n
        pieces: the coefficients of the powers 3, 2, 1 and 0 of R minus
        the inner radius of the piece
        (see math.interpolation.Interpolator.pieces).
        """
        return self._local

    def surface_density(self, R: npt.ArrayLike) -> np.ndarray:
        """Return its projected density S at the radii R (broadcast)."""
        R = np.asarray(R, dtype=float)
        last = len(self._a) - 1
        i = np.clip(np.searchsorted(self._nodes, R, side='right') - 1, 0, last)
        t = R - self._a[i]
        d3, d2, d1, d0 = (c[i] for c in self._local)
        value = ((d3 * t + d2) * t + d1) * t + d0
        return np.where((R >= 0) & (R < self._nodes[-1]), value, 0.0)

    def total(self) -> float:
        """Return its total: 2 pi int_0^inf S(R) R dR."""
        a, b = self._a, self._b
        p0, p1, p2, p3 = self._powers
        moments = sum(
            p * (b ** (n + 2) - a ** (n + 2)) / (n + 2)
            for n, p in enumerate((p0, p1, p2, p3)))
        return float(2 * np.pi * np.sum(moments))

    def density(self, r: npt.ArrayLike) -> np.ndarray:
        """
        Return the density of its sphere at the radii r (broadcast):
        infinite at r = 0 where S falls there.
        """
        r, lower, beyond = self._spans(r)
        alpha, beta, gamma = self._slope_powers()
        with np.errstate(divide='ignore', invalid='ignore'):
            k0, k1, k2 = (
                hi - lo for hi, lo in zip(
                    _k_terms(self._b, r, 2), _k_terms(lower, r, 2)))
            terms = np.where(alpha != 0, alpha * k0, 0.0) + beta * k1 \
                + gamma * k2
        return -np.sum(np.where(beyond, terms, 0.0), axis=-1) / np.pi

    def density_derivative(self, r: npt.ArrayLike) -> np.ndarray:
        """
        Return the derivative of the density of its sphere along the
        radius at the radii r (> 0, broadcast): -1/pi times int_r^inf
        S''(R) R / (r sqrt(R^2 - r^2)) dR of the pieces beyond r, with
        S'' = 2 p2 + 6 p3 R, plus J x / (r sqrt(x^2 - r^2)) of each node
        x beyond r where S' jumps by J.
        """
        r, lower, beyond = self._spans(r)
        _, _, p2, p3 = self._powers
        with np.errstate(divide='ignore', invalid='ignore'):
            _, k1, k2 = (
                hi - lo for hi, lo in zip(
                    _k_terms(self._b, r, 2), _k_terms(lower, r, 2)))
            pieces = np.where(beyond, 2 * p2 * k1 + 6 * p3 * k2, 0.0)
            x = self._b
            kinks = np.where(
                (x > r) & (self._jumps != 0),
                self._jumps * x / np.sqrt(np.maximum(x ** 2 - r ** 2, 0)),
                0.0)
            value = np.sum(pieces + kinks, axis=-1) / r[..., 0]
        return -value / np.pi

    def enclosed(self, r: npt.ArrayLike) -> np.ndarray:
        """
        Return the mass of its sphere within the radii r (broadcast): 0
        at r = 0, its total at the last node and beyond.
        """
        r = np.asarray(r, dtype=float)[..., None]
        a, b = self._a, self._b
        alpha, beta, gamma = self._slope_powers()
        # Within r: I = pi R^2 / 4
        top = np.minimum(b, r)
        inner = sum(
            c * (top ** (n + 3) - np.minimum(a, r) ** (n + 3)) / (n + 3)
            for n, c in enumerate((alpha, beta, gamma))) * np.pi / 4
        # Beyond r: the antiderivatives of R^n I(R, r), n = 0, 1, 2
        lower = np.maximum(a, r)
        with np.errstate(divide='ignore', invalid='ignore'):
            outer = sum(
                c * (hi - lo) for c, hi, lo in zip(
                    (alpha, beta, gamma), _mass_terms(b, r),
                    _mass_terms(lower, r)))
        outer = np.where((b > r) & (r > 0), outer, 0.0)
        return -4 * np.sum(inner + outer, axis=-1)

    def outer_potential(self, r: npt.ArrayLike) -> np.ndarray:
        """
        Return 4 pi int_r^inf rho s ds of its sphere at the radii r
        (broadcast): -4 int_r^inf S'(R) sqrt(R^2 - r^2) dR, the integral
        of R^n sqrt(R^2 - r^2) being K_n+2 - r^2 K_n.
        """
        r, lower, beyond = self._spans(r)
        alpha, beta, gamma = self._slope_powers()
        with np.errstate(divide='ignore', invalid='ignore'):
            hi, lo = _k_terms(self._b, r, 4), _k_terms(lower, r, 4)
            k = [h - l_ for h, l_ in zip(hi, lo)]
            terms = sum(
                c * (k[n + 2] - np.where(r > 0, r ** 2 * k[n], 0.0))
                for n, c in enumerate((alpha, beta, gamma)))
        return -4 * np.sum(np.where(beyond, terms, 0.0), axis=-1)

    def _slope_powers(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return alpha, beta and gamma of S' on each piece."""
        _, p1, p2, p3 = self._powers
        return p1, 2 * p2, 3 * p3

    def _spans(
            self, r: npt.ArrayLike
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return the radii r with an axis for the pieces, the inner end of
        the part of each piece beyond r, and which pieces reach beyond
        r.
        """
        r = np.asarray(r, dtype=float)[..., None]
        return r, np.maximum(self._a, r), self._b > r


def _k_terms(
        R: np.ndarray, r: np.ndarray, n: int
) -> list[np.ndarray]:
    """
    Return K_0 to K_n at R >= r (broadcast; see NodewiseSigma), up to
    constants of r, which their differences at one r drop: K_0 as ln(R +
    sqrt(R^2 - r^2)), finite at r = 0 but at R = 0.
    """
    s = np.sqrt(np.maximum(R ** 2 - r ** 2, 0))
    k = [np.log(R + s), s]
    for m in range(2, n + 1):
        # The term of r^2 is 0 at r = 0, where K_0 can be infinite
        k.append(R ** (m - 1) * s / m + np.where(
            r > 0, (m - 1) / m * r ** 2 * k[m - 2], 0.0))
    return k


def _mass_terms(R: np.ndarray, r: np.ndarray) -> list[np.ndarray]:
    """
    Return the antiderivatives of R^n I(R, r) beyond r (R >= r > 0,
    broadcast; see NodewiseSigma), for n = 0, 1 and 2, up to constants
    of r: (A_n+2 - r L_n) / 2, A_m = int R^m asin(r / R) dR = R^(m+1) /
    (m + 1) asin(r / R) + r / (m + 1) K_m (by parts), L_n = int R^n
    sqrt(R^2 - r^2) dR = K_n+2 - r^2 K_n.
    """
    k = _k_terms(R, r, 4)
    angle = np.arcsin(np.minimum(r / R, 1.0))
    terms = []
    for n in range(3):
        m = n + 2
        area = R ** (m + 1) / (m + 1) * angle + r / (m + 1) * k[m]
        terms.append((area - r * (k[n + 2] - r ** 2 * k[n])) / 2)
    return terms


@dataclasses.dataclass(frozen=True)
class ProfileTables:
    """
    The density, enclosed mass and potential of a spherical profile of
    unit total mass and scale radius (and G = 1), as cubic splines in
    ln r of ln(density) and ln(mass) and of the potential, on radii from
    r_min to r_max. Below r_min, the density and the mass follow the
    power law of the innermost radii; beyond r_max, the profile has
    neither mass nor density left (to the precision of the tables).
    """
    r_min: float
    r_max: float
    log_density: scipy.interpolate.CubicSpline
    log_mass: scipy.interpolate.CubicSpline
    potential_spline: scipy.interpolate.CubicSpline
    slope: float          # d ln(density) / d ln r at r_min
    total_mass: float     # the mass within r_max

    def density(self, r: np.ndarray) -> np.ndarray:
        r = np.asarray(r, dtype=float)
        inner = np.exp(self.log_density(np.log(self.r_min))) \
            * (np.maximum(r, 1e-300) / self.r_min) ** self.slope
        middle = np.exp(self.log_density(np.log(np.clip(
            r, self.r_min, self.r_max))))
        return np.where(r < self.r_min, inner,
                        np.where(r > self.r_max, 0.0, middle))

    def mass(self, r: np.ndarray) -> np.ndarray:
        r = np.asarray(r, dtype=float)
        inner = np.exp(self.log_mass(np.log(self.r_min))) \
            * (np.maximum(r, 0) / self.r_min) ** (3 + self.slope)
        middle = np.exp(self.log_mass(np.log(np.clip(
            r, self.r_min, self.r_max))))
        return np.where(r < self.r_min, inner,
                        np.where(r > self.r_max, self.total_mass, middle))

    def potential(self, r: np.ndarray) -> np.ndarray:
        r = np.asarray(r, dtype=float)
        middle = self.potential_spline(np.log(np.clip(
            r, self.r_min, self.r_max)))
        outer = -self.total_mass / np.maximum(r, self.r_max)
        return np.where(r > self.r_max, outer, middle)


def _spherical_tables(r: np.ndarray, density: np.ndarray) -> ProfileTables:
    """
    Return the tables of a spherical profile from its density on radii r
    (geometric), integrated by the trapezoidal rule in ln r.
    """
    log_r = np.log(r)
    slope = (np.log(density[1]) - np.log(density[0])) / (log_r[1] - log_r[0])
    # The mass within r: from the power law within r[0], then the exact
    # integral of a cubic spline in ln r of 4 pi r^3 rho
    mass_inner = 4 * np.pi * density[0] * r[0] ** 3 / (3 + slope)
    shell = scipy.interpolate.CubicSpline(
        log_r, 4 * np.pi * density * r ** 3).antiderivative()
    mass = mass_inner + shell(log_r) - shell(log_r[0])
    # The potential: -(M(<r) / r + 4 pi int_r^inf rho r' dr'), with
    # nothing beyond r[-1]
    outer = scipy.interpolate.CubicSpline(
        log_r, 4 * np.pi * density * r ** 2).antiderivative()
    potential = -(mass / r + outer(log_r[-1]) - outer(log_r))
    return ProfileTables(
        r_min=float(r[0]), r_max=float(r[-1]),
        log_density=scipy.interpolate.CubicSpline(
            log_r, np.log(np.maximum(density, 1e-300))),
        log_mass=scipy.interpolate.CubicSpline(log_r, np.log(mass)),
        potential_spline=scipy.interpolate.CubicSpline(log_r, potential),
        slope=float(slope), total_mass=float(mass[-1]))


# The tables of the deprojected Sersic profile: their radii, and the
# Gauss-Legendre nodes of the integral that deprojects the density
_SERSIC_NRADII = 800
_SERSIC_NNODES = 384
_SERSIC_R_MIN = 1e-6


def sersic_b(n: float) -> float:
    """
    Return b(n) of the Sersic profile exp(-b ((R / Re)^(1/n) - 1)): half
    of its light is within Re, gamma(2n, b) = Gamma(2n) / 2, exactly.
    """
    return float(scipy.special.gammaincinv(2 * n, 0.5))


@functools.lru_cache(maxsize=64)
def sersic_tables(n: float) -> ProfileTables:
    """
    Return the tables of the spherical deprojection of the Sersic
    profile of index n, of unit total mass and effective radius.

    The surface density is S(R) = S_e exp(-b (R^(1/n) - 1)), and the
    density its Abel deprojection, -1/pi int_r^inf S'(R) / sqrt(R^2 -
    r^2) dR; with R = r cosh(t), (b / (n pi)) r^(1/n - 1) int_0^inf
    S(r cosh t) cosh(t)^(1/n - 1) dt, by Gauss-Legendre quadrature up to
    the radius where S falls below e^-40 S_e.
    """
    b = sersic_b(n)
    sigma_e = 1 / (2 * np.pi * n * np.exp(b) * b ** (-2 * n)
                   * scipy.special.gamma(2 * n))
    r_max = (1 + 40 / b) ** n
    r = np.geomspace(_SERSIC_R_MIN, r_max, _SERSIC_NRADII)
    x, w = np.polynomial.legendre.leggauss(_SERSIC_NNODES)
    t_max = np.arccosh(np.maximum(r_max / r, 1))[:, None]
    t = (x + 1) / 2 * t_max
    cosh_t = np.cosh(t)
    sigma = sigma_e * np.exp(-b * ((r[:, None] * cosh_t) ** (1 / n) - 1))
    integral = np.sum(w / 2 * t_max * sigma * cosh_t ** (1 / n - 1), axis=1)
    density = b / (n * np.pi) * r ** (1 / n - 1) * integral
    # Keep the radii where the density has not underflowed
    keep = density > 0
    return _spherical_tables(r[keep], density[keep])


# The tables of the density of Sersic profiles
# (see sersic_density_table): from the radius _SERSIC_R_MIN, with the
# Gauss-Legendre nodes of the integral that deprojects the density (to
# about 1e-7 of the peak, relative, within 1e-8 of it)
_SERSIC_DENSITY_NNODES = 64


def sersic_density_table(
        n: float, size: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the table of the spherical deprojection f of the Sersic
    profile of index n, of the surface density exp(-b (R^(1/n) - 1)) (1
    at the effective radius, 1): ln f at size radii u, geometric from
    _SERSIC_R_MIN to where the surface density falls below e^-40 (as
    sersic_tables, by its integral, with fewer nodes), and its range: ln
    u of the first radius, the step of ln u, and the slope of ln f in ln
    u at the first radius (the power law of f below it).
    """
    b = sersic_b(n)
    u_max = (1 + 40 / b) ** n
    u = np.geomspace(_SERSIC_R_MIN, u_max, size)
    x, w = np.polynomial.legendre.leggauss(_SERSIC_DENSITY_NNODES)
    t_max = np.arccosh(np.maximum(u_max / u, 1))[:, None]
    cosh_t = np.cosh((x + 1) / 2 * t_max)
    surface = np.exp(-b * ((u[:, None] * cosh_t) ** (1 / n) - 1))
    integral = np.sum(
        w / 2 * t_max * surface * cosh_t ** (1 / n - 1), axis=1)
    log_f = np.log(np.maximum(
        b / (n * np.pi) * u ** (1 / n - 1) * integral, 1e-300))
    step = np.log(u[1] / u[0])
    slope = (log_f[1] - log_f[0]) / step
    return log_f, np.array([np.log(u[0]), step, slope])


# The projections of spherical masses (see projected_mass and
# abel_projection): integrated along each line of sight out to the
# radius _END_FACTOR times its own, or _END_RADIUS (kpc) if farther
# (where every profile is its power law), and beyond, of that power law
_END_FACTOR = 1e6
_END_RADIUS = 1e9

# The projected mass within circles (see projected_mass): Gauss-Legendre
# nodes on panels of the angle t of these edges, then on
# _PROJECTED_PANELS panels of ln cos(t), each of this many nodes
_PROJECTED_T_EDGES = np.array([0, 0.25, 0.5, 0.75, 1.0, 1.25])
_PROJECTED_PANELS = 24
_PROJECTED_NODES = 6

# The surface density (see abel_projection): Gauss-Legendre nodes on
# panels of u (R cosh u, the radius of the line of sight) of these
# edges, then on _ABEL_PANELS panels, each of this many nodes
_ABEL_FIRST_EDGES = np.array([0, 0.01, 0.03, 0.1, 0.25])
_ABEL_PANELS = 40
_ABEL_NODES = 6


def _gauss_legendre(
        edges: np.ndarray, count: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the nodes and weights of the composite Gauss-Legendre rules
    of count nodes on the panels between edges (along the last axis),
    flat over the panels of each row.
    """
    x, w = np.polynomial.legendre.leggauss(count)
    lo, hi = edges[..., :-1, None], edges[..., 1:, None]
    shape = edges.shape[:-1] + (-1,)
    return ((((hi - lo) * x + hi + lo) / 2).reshape(shape),
            ((hi - lo) * w / 2).reshape(shape))


def _end(R: np.ndarray) -> np.ndarray:
    """
    Return the radius (kpc) out to which the lines of sight of the radii
    R are integrated (see _END_FACTOR).
    """
    return np.maximum(_END_FACTOR * R, _END_RADIUS)


def _power_slope(f: np.ndarray, r: np.ndarray) -> np.ndarray:
    """
    Return the slope d ln f / d ln r of a function f between its last
    two values, at the last two radii r (along the last axis); 0 where
    its last value is 0.
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        slope = np.log(f[..., -1] / f[..., -2]) \
            / np.log(r[..., -1] / r[..., -2])
    return np.where(f[..., -1] > 0, slope, 0.0)


def projected_mass(
        enclosed_mass: Callable[[np.ndarray], np.ndarray],
        R: np.ndarray
) -> np.ndarray:
    """
    Return the projected mass (Msun) of a spherical mass within the
    circles of the radii R (kpc, positive) about its centre, from its
    mass within spheres M(r) (a function of an array of radii): M2D(<R)
    = int_0^(pi/2) M(R / cos t) cos t dt (the mass within each sphere
    seen through the circle, M(R) plus the share of the shells beyond R
    that the cylinder holds, integrated by parts), by Gauss-Legendre
    quadrature out to the sphere of the radius r_end (see _END_FACTOR),
    and beyond, of the power law M ~ r^p there: M(r_end) c^2 / (2 - p),
    c = R / r_end (to about 1e-9; some 5e-8 at 1e-4 scale radii of a
    cusp, and 2e-8 near the core of a cored profile).

    Raises
    ------
    ModelEvaluationError
        If it is infinite (a mass that grows as r^2 or faster).
    """
    R = np.asarray(R, dtype=float)
    radii = R.ravel()
    n = len(radii)
    # In t near 0, then in s = ln cos(t), where the integrand M(R / c)
    # c^2 / sin(t) ds is smooth (c = cos t), and of no weight, the end
    # and a point before it, of the power law beyond
    t, t_weights = _gauss_legendre(_PROJECTED_T_EDGES, _PROJECTED_NODES)
    log_end = np.log(radii / _end(radii))[:, None]
    log_start = np.log(np.cos(_PROJECTED_T_EDGES[-1]))
    log_cos, s_weights = _gauss_legendre(
        log_end + (log_start - log_end) * np.linspace(
            0, 1, _PROJECTED_PANELS + 1), _PROJECTED_NODES)
    cos = np.concatenate((
        np.broadcast_to(np.cos(t), (n, len(t))), np.exp(log_cos),
        np.exp(log_end + np.log([1.5, 1.0]))), axis=1)
    weights = np.concatenate((
        np.broadcast_to(t_weights * np.cos(t), (n, len(t))),
        s_weights * np.exp(2 * log_cos) / np.sqrt(-np.expm1(2 * log_cos))),
        axis=1)
    r = radii[:, None] / cos
    mass = enclosed_mass(r.ravel()).reshape(r.shape)
    slope = _power_slope(mass, r)
    if np.any(slope >= 2 - 1e-6):
        raise ModelEvaluationError(
            "a spherical mass has an infinite projected mass: its mass "
            "within spheres grows as r^2 or faster")
    tail = mass[:, -1] * np.exp(2 * log_end[:, 0]) / (2 - slope)
    return (np.sum(mass[:, :-2] * weights, axis=1) + tail).reshape(R.shape)


def abel_projection(
        density: Callable[[np.ndarray], np.ndarray],
        R: np.ndarray
) -> np.ndarray:
    """
    Return the surface density (Msun/kpc^2) of a spherical density at
    the projected radii R (kpc, positive), from its density rho(r) (a
    function of an array of radii): Sigma(R) = 2 int_R^inf rho r dr /
    sqrt(r^2 - R^2) = 2 R int_0^inf rho(R cosh u) cosh u du, by
    Gauss-Legendre quadrature out to the radius r_end (see _END_FACTOR),
    and beyond, of the power law rho ~ r^p there: 2 rho(r_end) r_end /
    -(p + 1) (to about 1e-10 for halo profiles; a kink of the density,
    e.g. at a node of a nodewise halo, costs some 1e-6 near it).

    Raises
    ------
    ModelEvaluationError
        If it is infinite (a density that falls as r^-1 or slower).
    """
    R = np.asarray(R, dtype=float)
    radii = R.ravel()
    end = np.arccosh(_end(radii) / radii)[:, None]
    first = _ABEL_FIRST_EDGES[-1]
    edges = np.concatenate((np.broadcast_to(
        _ABEL_FIRST_EDGES[:-1], (len(radii), len(_ABEL_FIRST_EDGES) - 1)),
        first + (end - first) * np.linspace(0, 1, _ABEL_PANELS + 1)), axis=1)
    u, weights = _gauss_legendre(edges, _ABEL_NODES)
    # And of no weight, a point before the end and the end, of the
    # power law beyond
    u = np.concatenate((u, end - 0.4, end), axis=1)
    r = radii[:, None] * np.cosh(u)
    rho = density(r.ravel()).reshape(r.shape)
    slope = _power_slope(rho, r)
    slope = np.where(rho[:, -1] > 0, slope, -2.0)
    if np.any(slope >= -1 - 1e-6):
        raise ModelEvaluationError(
            "a spherical density has an infinite surface density: it falls "
            "as r^-1 or slower")
    tail = rho[:, -1] * np.cosh(end[:, 0]) / -(slope + 1)
    total = np.sum(rho[:, :-2] * weights * np.cosh(u[:, :-2]), axis=1)
    return (2 * radii * (total + tail)).reshape(R.shape)


def spherical_potential(
        density: Callable[[np.ndarray], np.ndarray],
        enclosed_mass: Callable[[np.ndarray], np.ndarray],
        r: np.ndarray,
        zero_at_infinity: bool = True
) -> np.ndarray:
    """
    Return the potential of a spherical density at the radii r, by
    adaptive quadrature: 0 at infinity,

        -G (M(<r) / r + 4 pi int_r^inf rho r' dr'),

    or, of a density that falls as r^-2 or slower, 0 at the centre,

        G (4 pi int_0^r rho r' dr' - M(<r) / r),

    of the same gradient G M(<r) / r^2 (and the limit at r = 0).
    """
    r = np.asarray(r, dtype=float)
    unique, inverse = np.unique(r, return_inverse=True)
    bounds = ((radius, np.inf) if zero_at_infinity else (0.0, radius)
              for radius in unique)
    integral = 4 * np.pi * np.array([
        scipy.integrate.quad(
            lambda x: float(density(np.array(x))) * x, lower, upper,
            limit=200)[0]
        for lower, upper in bounds])
    mass_term = np.divide(
        enclosed_mass(unique), unique, out=np.zeros_like(unique),
        where=unique > 0)
    potential = -G * (mass_term + integral) if zero_at_infinity \
        else G * (integral - mass_term)
    return potential[inverse].reshape(r.shape)


# The enclosed mass (Msun) of a spherical mass at spherical radii (kpc)
EnclosedMass = Callable[[np.ndarray], np.ndarray]


def spherical_vcirc2(
        R: npt.ArrayLike, enclosed_mass: EnclosedMass) -> np.ndarray:
    """
    Return the square of the circular velocity ((km/s)^2) of a spherical
    mass at the radii R (kpc), of its enclosed mass: G M(<R) / R, 0 at
    the centre.
    """
    R = np.asarray(R, dtype=float)
    return G * np.divide(
        enclosed_mass(R), R, out=np.zeros_like(R), where=R > 0)


def spherical_forces(
        R: npt.ArrayLike,
        z: npt.ArrayLike,
        enclosed_mass: EnclosedMass
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the forces ((km/s)^2/kpc) of a spherical mass at the points
    (R, z) (kpc), of its enclosed mass: -G M(<r) / r^3 (R, z), 0 at the
    centre.
    """
    R, z = np.broadcast_arrays(
        np.asarray(R, dtype=float), np.asarray(z, dtype=float))
    r = np.hypot(R, z)
    scale = -G * np.divide(
        enclosed_mass(r), r ** 3, out=np.zeros_like(r), where=r > 0)
    return scale * R, scale * z


def spherical_cell_masses(
        r_edges: np.ndarray,
        b_edges: np.ndarray,
        enclosed_mass: EnclosedMass
) -> np.ndarray:
    """
    Return the masses (Msun) of a spherical mass in the cells between
    spherical radii and latitudes (see MassComponent.cell_masses), of
    its enclosed mass: the share of a shell between the latitudes
    b1 < |b| < b2 is sin(b2) - sin(b1).
    """
    return np.outer(
        np.diff(enclosed_mass(np.asarray(r_edges, dtype=float))),
        np.diff(np.sin(b_edges)))
