"""
The density polar traits (rpt): the density per unit area of the surface
of a component (see RPTrait), but the maps (see images).
"""

import abc
from collections.abc import Callable
from typing import Annotated

import numpy as np
from pydantic import PositiveInt
import scipy.special
from annotated_types import Ge

from gbkfit.config import check_options
from gbkfit.math.curves import gauss_ring_integral
from gbkfit.params.pdescs import ParamDesc
from .base import RPTrait
from .options import (
    SAMPLING_DEFAULT, Blobs, Harmonic, Sampling, SamplingChoice)
from .shapes import (
    BrokenExponentialShape, CoreSersicShape, CurveShape, ExponentialShape,
    FerrersShape, GaussRingShape, GaussShape, GGaussShape, LorentzShape,
    MixtureExponentialShape, MixtureGaussShape, MixtureGGaussShape,
    MixtureMoffatShape, MoffatShape, NWDistortionShape, NWHarmonicShape,
    NWUniformShape, Sech2Shape, UniformShape)


__all__ = [
    'RPTraitBrokenExponential',
    'RPTraitCoreSersic',
    'RPTraitExponential',
    'RPTraitFerrers',
    'RPTraitGGauss',
    'RPTraitGauss',
    'RPTraitGaussRing',
    'RPTraitLorentz',
    'RPTraitMixtureExponential',
    'RPTraitMixtureGGauss',
    'RPTraitMixtureGauss',
    'RPTraitMixtureMoffat',
    'RPTraitMoffat',
    'RPTraitNWDistortion',
    'RPTraitNWHarmonic',
    'RPTraitNWUniform',
    'RPTraitSech2',
    'RPTraitUniform'
]


def _rings(subrnodes: np.ndarray) -> tuple[np.ndarray, ...]:
    """
    Return the inner edges, the middles and the outer edges of the rings
    of a disk whose clouds are drawn ring by ring, as the kernels draw
    them: around its subnodes but the first and the last (its edges), of
    the half width of its first step.
    """
    subrnodes = np.asarray(subrnodes, dtype=float)
    half = subrnodes[1] - subrnodes[0]
    middles = subrnodes[1:-1]
    return middles - half, middles, middles + half


def _ring_flux(
        cumulative: Callable[..., np.ndarray],
        subrnodes: np.ndarray,
        *params: np.ndarray
) -> np.ndarray:
    """
    Return the flux of each ring of a radial profile: its cumulative
    flux within the radius (cumulative, of the radius and the
    parameters) at the outer edge, minus that at the inner one.
    """
    inner, _, outer = _rings(subrnodes)
    return cumulative(outer, *params) - cumulative(inner, *params)


def _with_tail(
        fluxes: np.ndarray,
        trait: RPTrait,
        params: dict[str, np.ndarray],
        subrnodes: np.ndarray,
        edge: float,
        mean: np.ndarray
) -> np.ndarray:
    """
    Return the fluxes of the pools of the clouds of a trait within its
    last subnode rl, with that of its tail beyond, of the edge of its
    component (see RPTrait.cloud_flux and tail_scale) appended: of its
    azimuthal mean at rl (signed, or of |B|; see cloud_flux), the
    integral of 2 pi r mean exp(-(r - rl) / h) beyond rl,
    2 pi mean h (rl + h).
    """
    rl = float(subrnodes[-1])
    h = trait.tail_scale(params, subrnodes, edge)
    return np.append(fluxes, 2 * np.pi * mean * h * (rl + h))


def nodewise_log_slope(
        values: np.ndarray, subrnodes: np.ndarray
) -> float:
    """
    Return the log-slope of a node-wise value (its values at the
    subnodes) at the last subnode: that of its last interval, as the
    native nodewise_log_slope (infinite or NaN for a value of 0 there).
    """
    v = np.asarray(values, dtype=float)
    r = np.asarray(subrnodes, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return float((v[-1] - v[-2]) / ((r[-1] - r[-2]) * v[-1]))


def _cumulative_exponential(
        r: np.ndarray, a: np.ndarray, s: np.ndarray
) -> np.ndarray:
    x = r / s
    return 2 * np.pi * a * s * s * (1 - (1 + x) * np.exp(-x))


def _cumulative_gauss(
        r: np.ndarray, a: np.ndarray, s: np.ndarray
) -> np.ndarray:
    x = r / s
    return 2 * np.pi * a * s * s * -np.expm1(-x * x / 2)


def _cumulative_gauss_ring(
        r: np.ndarray, a: np.ndarray, peak: np.ndarray, s: np.ndarray
) -> np.ndarray:
    return 2 * np.pi * a * gauss_ring_integral(r, peak, s)


def _cumulative_ggauss(
        r: np.ndarray, a: np.ndarray, s: np.ndarray, b: np.ndarray
) -> np.ndarray:
    x = np.abs(r / s)
    return 2 * np.pi * a * s * s * scipy.special.gamma(2 / b) / b \
        * scipy.special.gammainc(2 / b, x ** b)


def _cumulative_lorentz(
        r: np.ndarray, a: np.ndarray, s: np.ndarray
) -> np.ndarray:
    x = r / s
    return np.pi * a * s * s * np.log1p(x * x)


def _cumulative_moffat(
        r: np.ndarray, a: np.ndarray, s: np.ndarray, b: np.ndarray
) -> np.ndarray:
    # ((1 + x^2)^(1 - b) - 1) / (1 - b), log(1 + x^2) at b = 1
    u = np.log1p((r / s) ** 2)
    c = 1 - b
    scaled = np.expm1(c * u) / np.where(c != 0, c, 1)
    return np.pi * a * s * s * np.where(c != 0, scaled, u)


def _cumulative_sech2(
        r: np.ndarray, a: np.ndarray, s: np.ndarray
) -> np.ndarray:
    x = np.abs(r / s)
    log_cosh = x + np.log1p(np.exp(-2 * x)) - np.log(2)
    return 2 * np.pi * a * s * s * (x * np.tanh(x) - log_cosh)


def _ptrait_integrate_uniform(
        params: dict[str, np.ndarray], subrnodes: np.ndarray
) -> np.ndarray:
    rl = subrnodes[-1]
    return np.pi * params['a'] * rl * rl


def _linear_moment(
        r0: np.ndarray, r1: np.ndarray, v0: np.ndarray, v1: np.ndarray
) -> np.ndarray:
    """
    Return the integral of r v(r) from r0 to r1, v linear from v0 at r0
    to v1 at r1 (elementwise).
    """
    return (r1 - r0) * (r0 * (2 * v0 + v1) + r1 * (v0 + 2 * v1)) / 6


def _linear_abs_moment(
        r0: np.ndarray, r1: np.ndarray, v0: np.ndarray, v1: np.ndarray
) -> np.ndarray:
    """
    Return the integral of r |v(r)| (see _linear_moment): that of r v,
    apart where v crosses 0.
    """
    crosses = v0 * v1 < 0
    rz = np.where(
        crosses, r0 + v0 * (r1 - r0) / np.where(crosses, v0 - v1, 1), r1)
    vz = np.where(crosses, 0, v1)
    return np.abs(_linear_moment(r0, rz, v0, vz)) \
        + np.abs(_linear_moment(rz, r1, vz, v1))


def _nodewise_moments(
        values: np.ndarray, subrnodes: np.ndarray
) -> np.ndarray:
    """
    Return the integral of r |v(r)| over each ring (see _rings) of a
    node-wise value v (linear between the subnodes, values at them).
    """
    values = np.asarray(values, dtype=float)
    inner, middles, outer = _rings(subrnodes)
    at_inner = np.interp(inner, subrnodes, values)
    at_outer = np.interp(outer, subrnodes, values)
    return _linear_abs_moment(inner, middles, at_inner, values[1:-1]) \
        + _linear_abs_moment(middles, outer, values[1:-1], at_outer)


def _ptrait_cloud_flux_nw_uniform(
        trait: RPTrait, params: dict[str, np.ndarray], subrnodes: np.ndarray,
        edge: float
) -> np.ndarray:
    # |a| over each ring and the tail; the kernel gives each cloud the
    # sign of a
    a = np.asarray(params['a'], dtype=float)
    return _with_tail(
        2 * np.pi * _nodewise_moments(a, subrnodes), trait, params,
        subrnodes, edge, np.abs(a[-1]))


def nodewise_flux(
        trait: RPTrait, params: dict[str, np.ndarray], subrnodes: np.ndarray,
        edge: float
) -> float:
    """
    Return the integral of a node-wise density a(r) over the whole
    surface of its component (see RPTrait.flux).
    """
    a = np.asarray(params['a'], dtype=float)
    r = np.asarray(subrnodes, dtype=float)
    rings = 2 * np.pi * _linear_moment(r[:-1], r[1:], a[:-1], a[1:])
    return float(np.sum(
        _with_tail(rings, trait, params, subrnodes, edge, a[-1])))


def harmonic_cloud_flux(
        trait: RPTrait, params: dict[str, np.ndarray], subrnodes: np.ndarray,
        edge: float, order: int
) -> np.ndarray:
    # The integral of |a cos(m (t - p))| around a ring is 4 |a| for m >
    # 0, whatever p (the kernel gives each cloud the sign of the
    # harmonic)
    a = np.asarray(params['a'], dtype=float)
    factor = 4 if order else 2 * np.pi
    return _with_tail(
        factor * _nodewise_moments(a, subrnodes), trait, params, subrnodes,
        edge, factor / (2 * np.pi) * np.abs(a[-1]))


# The points of the Gauss-Legendre quadrature of the flux of the rings
# of a distortion, and of the Gauss-Laguerre one of its tail (the
# integrands are smooth between its subnodes, and where a is not 0, and
# beyond the last: far below the error of any data)
_DISTORTION_NODES, _DISTORTION_WEIGHTS = np.polynomial.legendre.leggauss(32)
_TAIL_NODES, _TAIL_WEIGHTS = np.polynomial.laguerre.laggauss(32)


def _ptrait_integrate_nw_distortion(
        trait: RPTrait, params: dict[str, np.ndarray], subrnodes: np.ndarray,
        edge: float, signed: bool
) -> np.ndarray:
    """
    Return the integral over each ring (see _rings) of a distortion and
    over its tail (of the edge of its component), of a or, unless
    signed, of |a| (the flux of its clouds: the kernel gives each the
    sign of a): that of r a exp(-(t r)^2 / (2 s^2)) over the azimuths t
    within half a turn of its centre and the radii of the ring,
    sqrt(2 pi) a |s| erf(pi r / (sqrt(2) |s|)), of a and s linear
    between the subnodes, and beyond the last, of s there and a there
    times its tail.
    """
    subrnodes = np.asarray(subrnodes, dtype=float)
    a = np.asarray(params['a'], dtype=float)
    s = np.abs(np.asarray(params['s'], dtype=float))
    inner, middles, outer = _rings(subrnodes)

    def integrand(r: np.ndarray) -> np.ndarray:
        sr = np.interp(r, subrnodes, s)
        erf = scipy.special.erf(
            np.pi * r / (np.sqrt(2) * np.maximum(sr, 1e-300)))
        ar = np.interp(r, subrnodes, a)
        return np.sqrt(2 * np.pi) * (ar if signed else np.abs(ar)) \
            * np.where(sr > 0, sr * erf, 0)

    def integral(r0: np.ndarray, r1: np.ndarray) -> np.ndarray:
        # Split where a crosses 0, at its kink
        a0 = np.interp(r0, subrnodes, a)
        a1 = np.interp(r1, subrnodes, a)
        crosses = a0 * a1 < 0
        rz = np.where(
            crosses, r0 + a0 * (r1 - r0) / np.where(crosses, a0 - a1, 1), r1)
        total = 0
        for lo, hi in ((r0, rz), (rz, r1)):
            r = (lo + hi)[:, None] / 2 \
                + (hi - lo)[:, None] / 2 * _DISTORTION_NODES
            total = total + (hi - lo) / 2 * (
                integrand(r) @ _DISTORTION_WEIGHTS)
        return total
    rl = subrnodes[-1]
    h = trait.tail_scale(params, subrnodes, edge)
    # Of x = h y beyond rl: h times the integral of exp(-y)
    # integrand(rl + h y)
    tail = h * _TAIL_WEIGHTS @ integrand(rl + h * _TAIL_NODES) \
        if h > 0 else 0.0
    return np.append(
        integral(inner, middles) + integral(middles, outer), tail)


class RPTraitUniform(UniformShape, RPTrait):
    """
    A uniform surface density, mainly for tests: its use is discouraged
    (a warning says so). It is a within the last node of its component,
    and beyond, its tail of the scale of the edge of its component (it
    is flat there, see RPTrait.tail_scale). Its parameter: a, the
    density.

    Parameters
    ----------
    name : str, optional
        Its name, which prefixes its parameters (see Trait).
    """

    def has_analytical_integral(self) -> bool:
        return True

    def cloud_flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> np.ndarray:
        return _with_tail(
            _ptrait_integrate_uniform(params, subrnodes), self, params,
            subrnodes, edge, params['a'])


class RPTraitExponential(ExponentialShape, RPTrait):
    """
    An exponential surface density: a exp(-r / s). Its parameters: a,
    the density at the centre, and s, the scale length.

    Parameters
    ----------
    name : str, optional
        Its name, which prefixes its parameters (see Trait).
    """

    def has_analytical_integral(self) -> bool:
        return False

    def cloud_flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> np.ndarray:
        a, s = params['a'], params['s']
        rl = subrnodes[-1]
        return _with_tail(
            _ring_flux(_cumulative_exponential, subrnodes, a, s), self, params,
            subrnodes, edge, a * np.exp(-rl / s))

    def _falls_by_formula(self) -> bool:
        return True

    def _log_slope(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray
    ) -> float:
        return float(-1 / params['s'])


class RPTraitGauss(GaussShape, RPTrait):
    """
    A Gaussian surface density: a exp(-r^2 / (2 s^2)). Its parameters:
    a, the density at the centre, and s, the dispersion of the
    Gaussian.

    Parameters
    ----------
    name : str, optional
        Its name, which prefixes its parameters (see Trait).
    """

    def has_analytical_integral(self) -> bool:
        return False

    def cloud_flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> np.ndarray:
        a, s = params['a'], params['s']
        rl = subrnodes[-1]
        return _with_tail(
            _ring_flux(_cumulative_gauss, subrnodes, a, s), self, params,
            subrnodes, edge, a * np.exp(-rl * rl / (2 * s * s)))

    def _falls_by_formula(self) -> bool:
        return True

    def _log_slope(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray
    ) -> float:
        s = params['s']
        rl = subrnodes[-1]
        return float(-rl / (s * s))


class RPTraitGGauss(GGaussShape, RPTrait):
    """
    A generalised Gaussian surface density: a exp(-(r / s)^b). Its
    parameters: a, the density at the centre, s, the scale length, and
    b, the shape (1 is the exponential, and 2 a Gaussian of dispersion
    s / sqrt(2)).

    Parameters
    ----------
    name : str, optional
        Its name, which prefixes its parameters (see Trait).
    """

    def has_analytical_integral(self) -> bool:
        return False

    def cloud_flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> np.ndarray:
        a, s, b = params['a'], params['s'], params['b']
        rl = subrnodes[-1]
        return _with_tail(
            _ring_flux(_cumulative_ggauss, subrnodes, a, s, b), self, params,
            subrnodes, edge, a * np.exp(-(rl / s) ** b))

    def _falls_by_formula(self) -> bool:
        return True

    def _log_slope(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray
    ) -> float:
        s, b = params['s'], params['b']
        rl = subrnodes[-1]
        return float(-b / s * (rl / s) ** (b - 1))


class RPTraitLorentz(LorentzShape, RPTrait):
    """
    A Lorentzian surface density: a s^2 / (r^2 + s^2). Its parameters:
    a, the density at the centre, and s, the half width at half
    maximum.

    Parameters
    ----------
    name : str, optional
        Its name, which prefixes its parameters (see Trait).
    """

    def has_analytical_integral(self) -> bool:
        return False

    def cloud_flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> np.ndarray:
        a, s = params['a'], params['s']
        rl = subrnodes[-1]
        return _with_tail(
            _ring_flux(_cumulative_lorentz, subrnodes, a, s), self, params,
            subrnodes, edge, a * s * s / (rl * rl + s * s))

    def _falls_by_formula(self) -> bool:
        return True

    def _log_slope(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray
    ) -> float:
        s = params['s']
        rl = subrnodes[-1]
        return float(-2 * rl / (rl * rl + s * s))


class RPTraitMoffat(MoffatShape, RPTrait):
    """
    A Moffat surface density: a (1 + (r / s)^2)^-b. Its parameters: a,
    the density at the centre, s, the core radius, and b, the power of
    the fall.

    Parameters
    ----------
    name : str, optional
        Its name, which prefixes its parameters (see Trait).
    """

    def has_analytical_integral(self) -> bool:
        return False

    def cloud_flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> np.ndarray:
        a, s, b = params['a'], params['s'], params['b']
        rl = subrnodes[-1]
        return _with_tail(
            _ring_flux(_cumulative_moffat, subrnodes, a, s, b), self, params,
            subrnodes, edge, a / (1 + (rl / s) ** 2) ** b)

    def _falls_by_formula(self) -> bool:
        return True

    def _log_slope(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray
    ) -> float:
        s, b = params['s'], params['b']
        rl = subrnodes[-1]
        return float(-2 * b * rl / (rl * rl + s * s))


class RPTraitSech2(Sech2Shape, RPTrait):
    """
    A sech^2 surface density: a sech^2(r / s). Its parameters: a, the
    density at the centre, and s, the scale length.

    Parameters
    ----------
    name : str, optional
        Its name, which prefixes its parameters (see Trait).
    """

    def has_analytical_integral(self) -> bool:
        return False

    def cloud_flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> np.ndarray:
        a, s = params['a'], params['s']
        rl = subrnodes[-1]
        return _with_tail(
            _ring_flux(_cumulative_sech2, subrnodes, a, s), self, params,
            subrnodes, edge, a / np.cosh(rl / s) ** 2)

    def _falls_by_formula(self) -> bool:
        return True

    def _log_slope(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray
    ) -> float:
        s = params['s']
        rl = subrnodes[-1]
        return float(-2 * np.tanh(rl / s) / s)


class _RPTraitCurve(CurveShape, RPTrait, abc.ABC):
    """
    A density polar trait whose shape is a curve of the radius
    (see CurveShape).
    """

    def has_analytical_integral(self) -> bool:
        return False

    def cloud_flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> np.ndarray:
        a, curve = params['a'], self.curve(params)
        inner, _, outer = _rings(subrnodes)
        return _with_tail(
            a * curve.integral(inner, outer), self, params, subrnodes, edge,
            a * np.exp(curve.log_value(subrnodes[-1])))

    def _falls_by_formula(self) -> bool:
        return True

    def _log_slope(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray
    ) -> float:
        rl = subrnodes[-1]
        return float(self.curve(params).log_slope(rl) / rl)


class RPTraitBrokenExponential(BrokenExponentialShape, _RPTraitCurve):
    """
    An exponential surface density with a break (Erwin et al. 2008): of
    the scale length s1 out to the break radius rb, and of s2 beyond it.
    Its parameters: a, the density at the centre, s1, s2, rb, and w, the
    width over which one changes to the other.

    Parameters
    ----------
    name : str, optional
        Its name, which prefixes its parameters (see Trait).
    """


class RPTraitCoreSersic(CoreSersicShape, _RPTraitCurve):
    """
    A Sersic surface density with a core (Graham et al. 2003): of the
    effective radius re and the index n outside the break radius rb, and
    r^-g within it (flat for g = 0). Its parameters: a, the density at
    rb, re, n, rb, g, and b, how sharply one changes to the other.

    Parameters
    ----------
    name : str, optional
        Its name, which prefixes its parameters (see Trait).
    """


class RPTraitFerrers(FerrersShape, _RPTraitCurve):
    """
    A Ferrers surface density (e.g. of a lens, or a bar seen as a round
    one): flat at the centre, which ends at the radius rout,
    a (1 - (r / rout)^2)^b. Its parameters: a, the density at the
    centre, rout, and b, the smaller the sharper its edge.

    Parameters
    ----------
    name : str, optional
        Its name, which prefixes its parameters (see Trait).
    """


class RPTraitGaussRing(GaussRingShape, RPTrait):
    """
    A Gaussian ring of surface density: a exp(-(r - r0)^2 / (2 s^2)).
    Its parameters: a, the density at its peak, r, the radius r0 of the
    peak, and s, the dispersion of the Gaussian across the ring.

    Parameters
    ----------
    name : str, optional
        Its name, which prefixes its parameters (see Trait).
    """

    def has_analytical_integral(self) -> bool:
        return False

    def cloud_flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> np.ndarray:
        a, r, s = params['a'], params['r'], params['s']
        rl = subrnodes[-1]
        return _with_tail(
            _ring_flux(_cumulative_gauss_ring, subrnodes, a, r, s), self,
            params, subrnodes, edge,
            a * np.exp(-(rl - r) ** 2 / (2 * s * s)))

    def _falls_by_formula(self) -> bool:
        return True

    def _log_slope(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray
    ) -> float:
        s = params['s']
        return float(-(subrnodes[-1] - params['r']) / (s * s))


class _RPTraitMixture(RPTrait, abc.ABC):
    """
    A surface density made of blobs: the base of the mixtures. It is
    whole as it is, without a tail.
    """

    @abc.abstractmethod
    def _blob_integrals(self, params: dict[str, np.ndarray]) -> np.ndarray:
        """
        Return the integral over the plane of a round blob of amplitude
        1 of the scale and the shape of each blob.
        """

    def _blob_fluxes(self, params: dict[str, np.ndarray]) -> np.ndarray:
        """Return the flux of each blob, with its sign."""
        return np.asarray(params['a']) * np.asarray(params['q']) \
            * self._blob_integrals(params)

    def has_analytical_integral(self) -> bool:
        return True

    def has_tail(self) -> bool:
        return False

    def amplitude_nonlinear(self) -> str:
        # Where blobs overlap, the pixels around a narrow one take the
        # means of the light of all only if it has light (see cores)
        return (
            f"the pixels around the blobs of its trait {self.type()!r} are "
            f"drawn finer only where a blob has light")

    def cloud_flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> np.ndarray:
        # The kernel gives each cloud the sign of the amplitude of its
        # blob (see the native rp_trait_mixture_rnd)
        return np.sum(np.abs(self._blob_fluxes(params)))

    def flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> float:
        return float(np.sum(self._blob_fluxes(params)))


class RPTraitMixtureExponential(MixtureExponentialShape, _RPTraitMixture):
    """
    A surface density made of elliptical blobs, each an exponential of
    the elliptical distance rho from its centre: a exp(-rho / s). It has
    nblobs blobs (see the package docstring). Its parameters, vectors of
    a value for each blob: r and t, the radius and the azimuth of its
    centre, a, its amplitude, s, its scale along its major axis, q, its
    axis ratio (minor over major), and p, the angle of its major axis.

    Parameters
    ----------
    nblobs : int
        The number of blobs.
    name : str, optional
        Its name, which prefixes its parameters (see Trait).

    Raises
    ------
    ValueError
        If an option is not valid.
    """

    def __init__(self, nblobs: PositiveInt, name: str | None = None):
        check_options(RPTraitMixtureExponential.__init__, locals())
        super().__init__(Blobs(nblobs), name=name)

    def _blob_integrals(self, params: dict[str, np.ndarray]) -> np.ndarray:
        return 2 * np.pi * np.asarray(params['s']) ** 2


class RPTraitMixtureGauss(MixtureGaussShape, _RPTraitMixture):
    """
    A surface density made of elliptical blobs, each a Gaussian of the
    elliptical distance rho from its centre: a exp(-rho^2 / (2 s^2)). It
    has nblobs blobs (see the package docstring). Its parameters,
    vectors of a value for each blob: r and t, the radius and the
    azimuth of its centre, a, its amplitude, s, its scale along its
    major axis, q, its axis ratio (minor over major), and p, the angle
    of its major axis.

    Parameters
    ----------
    nblobs : int
        The number of blobs.
    name : str, optional
        Its name, which prefixes its parameters (see Trait).

    Raises
    ------
    ValueError
        If an option is not valid.
    """

    def __init__(self, nblobs: PositiveInt, name: str | None = None):
        check_options(RPTraitMixtureGauss.__init__, locals())
        super().__init__(Blobs(nblobs), name=name)

    def _blob_integrals(self, params: dict[str, np.ndarray]) -> np.ndarray:
        return 2 * np.pi * np.asarray(params['s']) ** 2


class RPTraitMixtureGGauss(MixtureGGaussShape, _RPTraitMixture):
    """
    A surface density made of elliptical blobs, each a generalised
    Gaussian of the elliptical distance rho from its centre:
    a exp(-(rho / s)^b). It has nblobs blobs (see the package
    docstring). Its parameters, vectors of a value for each blob: r and
    t, the radius and the azimuth of its centre, a, its amplitude, s,
    its scale along its major axis, b, its shape, q, its axis ratio
    (minor over major), and p, the angle of its major axis.

    Parameters
    ----------
    nblobs : int
        The number of blobs.
    name : str, optional
        Its name, which prefixes its parameters (see Trait).

    Raises
    ------
    ValueError
        If an option is not valid.
    """

    def __init__(self, nblobs: PositiveInt, name: str | None = None):
        check_options(RPTraitMixtureGGauss.__init__, locals())
        super().__init__(Blobs(nblobs), name=name)

    def _blob_integrals(self, params: dict[str, np.ndarray]) -> np.ndarray:
        s, b = np.asarray(params['s']), np.asarray(params['b'])
        return 2 * np.pi * s * s * scipy.special.gamma(2 / b) / b


class RPTraitMixtureMoffat(MixtureMoffatShape, _RPTraitMixture):
    """
    A surface density made of elliptical blobs, each a Moffat of the
    elliptical distance rho from its centre: a (1 + (rho / s)^2)^-b. It
    has nblobs blobs (see the package docstring). Its parameters,
    vectors of a value for each blob: r and t, the radius and the
    azimuth of its centre, a, its amplitude, s, its scale along its
    major axis, b, its shape, above 1 (a blob has a finite flux), q, its
    axis ratio (minor over major), and p, the angle of its major axis.

    Parameters
    ----------
    nblobs : int
        The number of blobs.
    name : str, optional
        Its name, which prefixes its parameters (see Trait).

    Raises
    ------
    ValueError
        If an option is not valid.
    """

    def __init__(self, nblobs: PositiveInt, name: str | None = None):
        check_options(RPTraitMixtureMoffat.__init__, locals())
        super().__init__(Blobs(nblobs), name=name)

    def params_sm(self) -> dict[str, ParamDesc]:
        # b > 1: the flux of a blob is infinite otherwise
        return self._option(Blobs).params(
            shape=dict(min=1, min_exclusive=True), unit=None)

    def _blob_integrals(self, params: dict[str, np.ndarray]) -> np.ndarray:
        # b > 1 (see params_sm)
        s, b = np.asarray(params['s']), np.asarray(params['b'])
        return np.pi * s * s / (b - 1)


class RPTraitNWUniform(NWUniformShape, RPTrait):
    """
    A surface density given at each ring: a(r). Its parameter: a,
    node-wise.

    Parameters
    ----------
    sampling : str, optional
        Where the values of its node-wise parameters are given: 'rings',
        at the radii of the rings, or 'subrings', at the rings it is
        evaluated on (see the package docstring).
    name : str, optional
        Its name, which prefixes its parameters (see Trait).

    Raises
    ------
    ValueError
        If an option is not valid.
    """

    def __init__(
            self,
            sampling: SamplingChoice = SAMPLING_DEFAULT,
            name: str | None = None
    ):
        check_options(RPTraitNWUniform.__init__, locals())
        super().__init__(Sampling(sampling), name=name)

    def has_analytical_integral(self) -> bool:
        return False

    def cloud_flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> np.ndarray:
        return _ptrait_cloud_flux_nw_uniform(
            self, params, subrnodes, edge)

    def flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> float:
        return nodewise_flux(self, params, subrnodes, edge)

    def _log_slope(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray
    ) -> float:
        return nodewise_log_slope(params['a'], subrnodes)


class RPTraitNWHarmonic(NWHarmonicShape, RPTrait):
    """
    A harmonic density: a(r) cos(m (theta - p(r))), of the order m. Its
    parameters, node-wise: a, the amplitude, and p (but for order 0),
    the azimuth of a maximum; a p that changes with r winds it into a
    spiral. It is negative in parts: it is meant to perturb an
    axisymmetric trait.

    Parameters
    ----------
    order : int
        The order m of the harmonic: the pattern repeats every 360 / m
        degrees, and order 0 is an axisymmetric a(r).
    sampling : str, optional
        Where the values of its node-wise parameters are given: 'rings',
        at the radii of the rings, or 'subrings', at the rings it is
        evaluated on (see the package docstring).
    name : str, optional
        Its name, which prefixes its parameters (see Trait).

    Raises
    ------
    ValueError
        If an option is not valid.
    """

    config_start = dict(order=2)

    def __init__(
            self,
            order: Annotated[int, Ge(0)],
            sampling: SamplingChoice = SAMPLING_DEFAULT,
            name: str | None = None
    ):
        check_options(RPTraitNWHarmonic.__init__, locals())
        super().__init__(Harmonic(order), Sampling(sampling), name=name)

    def has_analytical_integral(self) -> bool:
        return False

    def cloud_flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> np.ndarray:
        return harmonic_cloud_flux(
            self, params, subrnodes, edge, self._option(Harmonic).order)

    def flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> float:
        # Its crests and troughs cancel around each circle
        return 0.0 if self._option(Harmonic).order \
            else nodewise_flux(self, params, subrnodes, edge)

    def _log_slope(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray
    ) -> float:
        return nodewise_log_slope(params['a'], subrnodes)


class RPTraitNWDistortion(NWDistortionShape, RPTrait):
    """
    A surface density around one azimuth at each ring: a(r) exp(-(dtheta
    r)^2 / (2 s(r)^2)). Here dtheta is the azimuth from p(r) (radians,
    within half a turn). Its parameters, node-wise: a, the peak, p, its
    azimuth, and s, its width along the ring. A p that changes with r
    winds it into a spiral arm.

    Parameters
    ----------
    sampling : str, optional
        Where the values of its node-wise parameters are given: 'rings',
        at the radii of the rings, or 'subrings', at the rings it is
        evaluated on (see the package docstring).
    name : str, optional
        Its name, which prefixes its parameters (see Trait).

    Raises
    ------
    ValueError
        If an option is not valid.
    """

    def __init__(
            self,
            sampling: SamplingChoice = SAMPLING_DEFAULT,
            name: str | None = None
    ):
        check_options(RPTraitNWDistortion.__init__, locals())
        super().__init__(Sampling(sampling), name=name)

    def has_analytical_integral(self) -> bool:
        return False

    def cloud_flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> np.ndarray:
        return _ptrait_integrate_nw_distortion(
            self, params, subrnodes, edge, False)

    def flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> float:
        return float(np.sum(_ptrait_integrate_nw_distortion(
            self, params, subrnodes, edge, True)))

    def _log_slope(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray
    ) -> float:
        return nodewise_log_slope(params['a'], subrnodes)
