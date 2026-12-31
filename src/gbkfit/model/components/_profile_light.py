"""
The light of a spheroid as the motion of its stars takes it
(SpheroidLight): its density and the derivatives of that along R and z,
of the terms of its profile (TermsLight, or EndingLight of those that
end) or of its profile given at nodes (NodewiseLight).
"""

import abc
import math

import numpy as np

from gbkfit.model.mass.spherical import NodewiseSigma


class SpheroidLight(abc.ABC):
    """
    The light of a spheroid (see Spheroid.light_density), as its motion
    takes it (see SpheroidMotion.groundwork).
    """

    @abc.abstractmethod
    def __call__(
            self, R: np.ndarray, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return its density and the derivatives of that along R and z at
        the points (R, z) (arcsec, broadcast: R the distance from the
        axis of the spheroid, z the height along it), as the kernels
        take it.
        """

    @abc.abstractmethod
    def extent(self) -> float:
        """
        Return the largest spherical radius (arcsec) where it has light:
        where it ends by design (that of a profile given at nodes, at
        its last node); infinite where it has light at any radius.
        """


class TermsLight(SpheroidLight):
    """
    The light of the terms of the profile of a spheroid, their function
    and its table (see LightProfile): the sum over its terms of
    a f(m / s), m^2 = R^2 + z^2 / q^2, f(u) = exp(T(ln u) - c u^p),
    f'(u) = f(u) (T'(ln u) / u - c p u^(p - 1)), T linear between the
    points of its table, along its slope below them, and f 0 beyond them
    (as the kernels take it).

    Parameters
    ----------
    terms : np.ndarray
        The amplitude, the scale and the axis ratio of each term, of
        shape (nterms, 3).
    function : tuple of float
        c and p.
    table : tuple of np.ndarray, optional
        The table T and its range (see LightProfile.table); none for
        T = 0.
    """

    def __init__(
            self,
            terms: np.ndarray,
            function: tuple[float, float],
            table: tuple[np.ndarray, np.ndarray] | None
    ):
        self._terms = terms
        self._function = function
        self._table = table

    def extent(self) -> float:
        # Its terms have light at any radius: the end of a table, where
        # f is 0, is at e^-40 of the surface density at the effective
        # radius of a Sersic profile (no light to speak of)
        return math.inf

    def __call__(
            self, R: np.ndarray, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c, p = self._function
        density = np.zeros(np.broadcast(R, z).shape)
        d_R = np.zeros_like(density)
        d_z = np.zeros_like(density)
        for amplitude, scale, q in self._terms:
            m = np.sqrt(R ** 2 + z ** 2 / q ** 2)
            u = m / scale
            with np.errstate(divide='ignore', invalid='ignore'):
                lnu = np.log(u)
                t, slope = _table(lnu, self._table) \
                    if self._table is not None \
                    else (np.zeros_like(u), np.zeros_like(u))
                f = np.exp(t - c * u ** p)
                df = f * (slope / u - c * p * u ** (p - 1))
                dm_R = np.where(m > 0, R / m, 0.0)
                dm_z = np.where(m > 0, z / (q ** 2 * m), 0.0)
            density += amplitude * f
            d_R += amplitude * df / scale * dm_R
            d_z += amplitude * df / scale * dm_z
        return density, d_R, d_z


def _table(
        lnu: np.ndarray, table: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the table T of a function (see TermsLight) at ln u, and its
    slope dT / d ln u: -infinity beyond its last point.
    """
    values, (zero, step, slope) = table
    p = (lnu - zero) / step
    last = len(values) - 1
    i = np.clip(np.floor(p).astype(int), 0, last - 1)
    slopes = np.diff(values) / step
    inner = p < 0
    t = np.where(
        inner, values[0] + slope * p * step,
        values[i] + (p - i) * step * slopes[i])
    t = np.where(p > last, -np.inf, t)
    return t, np.where(inner, slope, slopes[i])


class EndingLight(SpheroidLight):
    """
    The light of a profile whose terms end (see LightProfile.ends): the
    sum over its terms of a (1 - (m / s)^2)^e within m = s, m^2 = R^2 +
    z^2 / q^2, and 0 beyond it.

    Parameters
    ----------
    terms : np.ndarray
        The amplitude, the scale and the axis ratio of each term, of
        shape (nterms, 3).
    exponent : float
        The exponent e.
    """

    def __init__(self, terms: np.ndarray, exponent: float):
        self._terms = terms
        self._exponent = exponent

    def extent(self) -> float:
        # At the end of its terms on their midplanes, or q times it on
        # the axis
        return float(np.max(
            self._terms[:, 1] * np.maximum(self._terms[:, 2], 1)))

    def __call__(
            self, R: np.ndarray, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        e = self._exponent
        density = np.zeros(np.broadcast(R, z).shape)
        d_R = np.zeros_like(density)
        d_z = np.zeros_like(density)
        for amplitude, scale, q in self._terms:
            left = 1 - (R ** 2 + z ** 2 / q ** 2) / scale ** 2
            within = left > 0
            left = np.where(within, left, 1.0)
            density += amplitude * np.where(within, left ** e, 0.0)
            slope = amplitude * np.where(
                within, -2 * e * left ** (e - 1) / scale ** 2, 0.0)
            d_R += slope * R
            d_z += slope * z / q ** 2
        return density, d_R, d_z


class NodewiseLight(SpheroidLight):
    """
    The light of a profile given at nodes (see LightNodewise): the
    density rho(m) of the sphere of its projected density (see
    NodewiseSigma) divided by the axis ratio q of its shape,
    m^2 = R^2 + z^2 / q^2 (the face-on projection of rho_sph(m) / q is
    that of the sphere).

    Parameters
    ----------
    sigma : NodewiseSigma
        Its face-on projected density (arcsec).
    q : float
        The axis ratio of its shape.
    """

    def __init__(self, sigma: NodewiseSigma, q: float):
        self._sigma = sigma
        self._q = float(q)

    def extent(self) -> float:
        # At its last node on its midplane, or q times it on its axis
        return float(self._sigma.nodes()[-1]) * max(1.0, self._q)

    def __call__(
            self, R: np.ndarray, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q = self._q
        m = np.sqrt(R ** 2 + z ** 2 / q ** 2)
        density = self._sigma.density(m) / q
        with np.errstate(divide='ignore', invalid='ignore'):
            d_m = self._sigma.density_derivative(m) / q
            d_R = np.where(m > 0, d_m * R / m, 0.0)
            d_z = np.where(m > 0, d_m * z / (q ** 2 * m), 0.0)
        return density, d_R, d_z
