"""
A projected density given at radial nodes and interpolated between them
(NodewiseSigma), as the face-on surface density of a sphere: its density
by the exact Abel deprojection, the radial derivative of that, its mass
within spheres and the outer part of its potential, each in closed form
on each piece between two nodes.
"""

from collections.abc import Sequence
from typing import Annotated, TypeAlias

import numpy as np
import numpy.typing as npt
from annotated_types import Ge, Len
from pydantic import FiniteFloat

from gbkfit.config import Unit
from gbkfit.math.interpolation import INTERPOLATORS


__all__ = [
    'Nodes',
    'NodewiseSigma'
]


# The radial nodes of a nodewise mass part (kpc), two at least
Nodes: TypeAlias = Annotated[
    Sequence[Annotated[FiniteFloat, Ge(0)]], Len(2), Unit('kpc')]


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
