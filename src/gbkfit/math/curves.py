"""
Curves of the radius that fall by a formula of several scales, as the
light of galaxies does (see Curve): what the density of a disk and the
face-on light of a spheroid share.

References
----------
Erwin P., Pohlen M., Beckman J. E., 2008, AJ 135, 20
Graham A. W., Erwin P., Trujillo I., Asensio Ramos A., 2003, AJ 125,
2951
"""

import abc
import dataclasses

import numpy as np
import scipy.special


__all__ = [
    'BrokenExponential',
    'CoreSersic',
    'Curve',
    'Sersic',
    'gauss_ring_integral',
    'sersic_b'
]


# How far a curve falls until nothing of it is left to speak of, as a
# power of e
_FALL = 40.0

# The least radius of a CoreSersic, over its break radius: within it,
# the curve stays as it is there (as in the kernels, see the native
# CoreSersic)
_LEAST = 1e-6

# The integral of a curve (see Curve.flux): the panels from the centre
# out, geometric from a small share of its bend, and the Gauss-Legendre
# points of each
_FLUX_PANELS = 60
_FLUX_START = 1e-3
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(32)


def sersic_b(n: float) -> float:
    """
    Return b(n) of the Sersic profile exp(-b ((R / Re)^(1/n) - 1)): half
    of its light is within Re, gamma(2n, b) = Gamma(2n) / 2, exactly.
    """
    return float(scipy.special.gammaincinv(2 * n, 0.5))


def gauss_ring_integral(
        R: float | np.ndarray, peak: float, sigma: float
) -> np.ndarray:
    """
    Return int_0^R exp(-(R' - peak)^2 / (2 sigma^2)) R' dR', in closed
    form:

        sigma^2 (exp(-peak^2 / (2 sigma^2)) - exp(-(R - peak)^2
        / (2 sigma^2))) + peak sigma (pi / 2)^(1/2) (erf((R - peak)
        / (sigma 2^(1/2))) + erf(peak / (sigma 2^(1/2)))).
    """
    t = np.sqrt(2) * sigma
    return sigma ** 2 * (np.exp(-(peak / t) ** 2) - np.exp(
        -((R - peak) / t) ** 2)) + peak * sigma * np.sqrt(np.pi / 2) * (
            scipy.special.erf((R - peak) / t) + scipy.special.erf(peak / t))


def _softplus(x: np.ndarray) -> np.ndarray:
    """Return ln(1 + exp(x))."""
    return np.logaddexp(0, x)


class Curve(abc.ABC):
    """
    A curve of the radius r that falls outwards by a formula, relative
    to its amplitude. Far out, it falls as exp(-c r^p) (see tail).
    """

    @abc.abstractmethod
    def log_value(self, r: np.ndarray) -> np.ndarray:
        """Return the logarithm of its value at the radii r > 0."""

    @abc.abstractmethod
    def log_slope(self, r: np.ndarray) -> np.ndarray:
        """Return d ln(value) / d ln(r) at the radii r > 0."""

    @abc.abstractmethod
    def bend(self) -> float:
        """
        Return the radius around which its fall changes, at which
        integrals and tables of it split; 1 if it has none.
        """

    @abc.abstractmethod
    def tail(self) -> tuple[float, float]:
        """Return c and p of its fall far out, exp(-c r^p)."""

    @abc.abstractmethod
    def extent(self) -> tuple[float, float]:
        """
        Return the radii that its tables span: from where it is a power
        law (or flat) to where nothing of it is left (see _FALL).
        """

    @abc.abstractmethod
    def core(self, change: float) -> float:
        """
        Return the radius within which it changes by a factor
        exp(change), for a small change: 0 if it is infinite at the
        centre.
        """

    def integral(self, start: np.ndarray, stop: np.ndarray) -> np.ndarray:
        """
        Return the integral of 2 pi r times it from start to stop
        (elementwise), split at its bend.
        """
        start, stop = np.asarray(start, float), np.asarray(stop, float)
        bend = np.clip(self.bend(), start, stop)
        total = np.zeros(np.broadcast(start, stop).shape)
        for lo, hi in ((start, bend), (bend, stop)):
            half = (hi - lo)[..., None] / 2
            r = (lo + hi)[..., None] / 2 + half * _NODES
            total += np.sum(
                2 * np.pi * r * np.exp(self.log_value(r)) * half * _WEIGHTS,
                axis=-1)
        return total

    def flux(self) -> float:
        """Return the integral of 2 pi r times it over every radius."""
        edges = np.concatenate(([0.0], np.geomspace(
            _FLUX_START * min(self.bend(), self.extent()[1]),
            self.extent()[1], _FLUX_PANELS)))
        return float(np.sum(self.integral(edges[:-1], edges[1:])))


@dataclasses.dataclass(frozen=True)
class Sersic(Curve):
    """
    The Sersic profile of the index n, exp(-b (r^(1/n) - 1)): 1 at the
    effective radius, 1.
    """
    n: float

    def log_value(self, r: np.ndarray) -> np.ndarray:
        return -sersic_b(self.n) * (r ** (1 / self.n) - 1)

    def log_slope(self, r: np.ndarray) -> np.ndarray:
        return -sersic_b(self.n) / self.n * r ** (1 / self.n)

    def bend(self) -> float:
        return 1.0

    def tail(self) -> tuple[float, float]:
        return sersic_b(self.n), 1 / self.n

    def extent(self) -> tuple[float, float]:
        return 1e-6, (1 + _FALL / sersic_b(self.n)) ** self.n

    def core(self, change: float) -> float:
        return (change / sersic_b(self.n)) ** self.n

    def flux(self) -> float:
        n, b = self.n, sersic_b(self.n)
        return float(2 * np.pi * n * np.exp(b) * b ** (-2 * n)
                     * scipy.special.gamma(2 * n))


@dataclasses.dataclass(frozen=True)
class BrokenExponential(Curve):
    """
    An exponential of the scale s1 that goes over to one of the scale s2
    at the break radius rb, over the width w (Erwin et al. 2008, of
    alpha = 1 / w): 1 at the centre,

        exp(-r / s1) (E(r) / E(0))^(w (1 / s1 - 1 / s2)),
        E(r) = 1 + exp((r - rb) / w).
    """
    s1: float
    s2: float
    rb: float
    w: float

    def _change(self) -> float:
        """Return the change of the slope at the break."""
        return 1 / self.s1 - 1 / self.s2

    def log_value(self, r: np.ndarray) -> np.ndarray:
        return -r / self.s1 + self.w * self._change() * (
            _softplus((r - self.rb) / self.w)
            - _softplus(-self.rb / self.w))

    def log_slope(self, r: np.ndarray) -> np.ndarray:
        return r * (self._change() * scipy.special.expit(
            (r - self.rb) / self.w) - 1 / self.s1)

    def bend(self) -> float:
        return self.rb

    def tail(self) -> tuple[float, float]:
        return 1 / self.s2, 1.0

    def extent(self) -> tuple[float, float]:
        inner = self.rb / self.s1
        end = _FALL * self.s1 if inner > _FALL \
            else self.rb + self.s2 * (_FALL - inner)
        return 1e-5 * min(self.s1, self.rb), end + _FALL * min(self.w, end)

    def core(self, change: float) -> float:
        slope = 1 / self.s1 - self._change() * scipy.special.expit(
            -self.rb / self.w)
        return float(change / slope)


@dataclasses.dataclass(frozen=True)
class CoreSersic(Curve):
    """
    A Sersic profile of the effective radius re and the index n outside
    the break radius rb, and inside it a power law r^-g (g = 0: a flat
    centre), with a change as sharp as b (Graham et al. 2003, of alpha
    = b): 1 at the break radius,

        (1 + (rb / r)^b)^(g / b) exp(-b_n (E(r) / re)^(1 / n)),
        E(r) = (r^b + rb^b)^(1 / b),

    over its value there.
    """
    re: float
    n: float
    rb: float
    g: float
    b: float

    def _outer(self) -> float:
        """Return the exponent of its Sersic profile at rb."""
        return sersic_b(self.n) * (self.rb / self.re) ** (1 / self.n)

    def _log_radii(self, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ln(r / rb) and ln((r^b + rb^b)^(1 / b) / rb)."""
        inner = np.log(np.maximum(r / self.rb, _LEAST))
        return inner, _softplus(self.b * inner) / self.b

    def log_value(self, r: np.ndarray) -> np.ndarray:
        inner, outer = self._log_radii(r)
        at_break = np.log(2) / self.b
        return self.g * (outer - inner - at_break) - self._outer() * (
            np.exp(outer / self.n) - np.exp(at_break / self.n))

    def log_slope(self, r: np.ndarray) -> np.ndarray:
        inner, outer = self._log_radii(r)
        outside = scipy.special.expit(self.b * inner)
        return self.g * (outside - 1) \
            - self._outer() / self.n * np.exp(outer / self.n) * outside

    def bend(self) -> float:
        return self.rb

    def tail(self) -> tuple[float, float]:
        return sersic_b(self.n) * self.re ** (-1 / self.n), 1 / self.n

    def extent(self) -> tuple[float, float]:
        end = self.re * Sersic(self.n).extent()[1]
        return 1e-5 * min(self.re, self.rb), max(end, 10 * self.rb)

    def core(self, change: float) -> float:
        if self.g > 0:
            return 0.0
        return float(self.rb * np.expm1(self.n * self.b * np.log1p(
            change / self._outer())) ** (1 / self.b))
