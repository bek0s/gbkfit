"""
The light profiles of spheroids and bars (see LightProfile and
light_profile_parser): a curve of the radius (a Sersic profile, one with
a core, an exponential with a break, or a Ferrers profile, which ends),
a sum of Gaussians (MGE), or a profile given at the nodes of its
component, which lays it out in its shape (see ProfiledComponent).
"""

import abc
import dataclasses
import functools
from typing import Any

import numpy as np
from pydantic import PositiveInt
import scipy.special

from gbkfit.config import (
    TypedParser, TypedSerializable, check_options)
from gbkfit.math.curves import Curve, Ferrers, Sersic, sersic_b
from gbkfit.params import (
    ModelEvaluationError, ParamDesc, ParamScalarDesc, ParamValues,
    ParamVectorDesc)
from ..mass.placement import projected_ratio
from ..mass.spherical import NodewiseSigma, curve_sphere, deprojected
from ..mass.profiles import (
    ProfileCurve, ProfileGauss, ProfileNodewise, SpheroidProfile)
from ..mass.shapes import ShapeFlattened, SpheroidShape
from .curves import (
    broken_exponential, broken_exponential_pdescs, core_sersic,
    core_sersic_pdescs, ferrers, ferrers_pdescs)
from .peaks import PEAK_CHANGE
from ._profile_light import (
    EndingLight, NodewiseLight, SpheroidLight, TermsLight)


__all__ = [
    'LightBrokenExponential',
    'LightCoreSersic',
    'LightFerrers',
    'LightMGE',
    'LightNodewise',
    'LightProfile',
    'LightSersic',
    'light_profile_parser'
]


class LightProfile(TypedSerializable, abc.ABC):
    """
    The light profile of a spheroid (see Spheroid): its density as a sum
    of terms, each a function of its own spheroidal radius m,
    m^2 = R^2 + z^2 / q^2 (R the distance from the axis of the spheroid
    and z the height along it, arcsec; q the axis ratio of the term, its
    height over its width): an amplitude times f(m / s), of the scale s,
    f(u) = exp(T(ln u) - c u^p), with c and p of the profile
    (see function) and T its table (see table), or 0 without one. Seen
    on the sky, a term projects to a term of the axis ratio q'
    (see projected_terms) of the function exp(-c u^p), a Sersic profile,
    or of that and a table of its own (see tabulates_projection). The
    terms of a profile that ends (see ends), and those of its
    projection, are of f(u) = (1 - u^2)^e within u = 1 instead, and 0
    beyond it, each of an exponent e of its own (see edge).

    A profile given at the nodes of its spheroid (see takes_nodes, e.g.
    LightNodewise) has one term instead, of the scale 1, whose function
    is the exact deprojection of its face-on surface density, a
    polynomial between each two nodes (see pieces); seen on the sky,
    that surface density, of the projected axis ratio.
    """

    def dump(self) -> dict[str, Any]:
        return dict(type=self.type())

    @abc.abstractmethod
    def pdescs(
            self, quantity: str = 'surface brightness'
    ) -> dict[str, ParamDesc]:
        """
        Return its parameters, by name, with what its amplitudes are of
        (a noun) in their titles and descriptions: e.g. the optical
        depth of dust.
        """

    @abc.abstractmethod
    def amplitudes(self) -> tuple[str, ...]:
        """
        Return its parameters whose elements are the amplitudes of its
        terms: its light is linear in them
        (see Component.linear_params).
        """

    def amplitudes_nonlinear(self) -> str | None:
        """
        Return why its light is not linear in its amplitudes
        (see amplitudes), if it is not: e.g. an interpolation between
        nodes that is not linear in the values at them. None by default.
        """
        return None

    @abc.abstractmethod
    def takes_shape(self) -> bool:
        """
        Check whether it is laid out in a shape (see Spheroid), or has
        the axis ratios of its terms itself.
        """

    @abc.abstractmethod
    def nterms(self) -> int:
        """Return the number of its terms."""

    @abc.abstractmethod
    def ntable(self) -> int:
        """
        Return the number of points of the table of its function
        (see table); 0 without one.
        """

    def tabulates_projection(self) -> bool:
        """
        Check whether the function of its projection has a table too
        (see table), of as many points; not by default.
        """
        return False

    @abc.abstractmethod
    def function(self, params: ParamValues) -> tuple[float, float]:
        """
        Return c and p of the function of its terms at the values of its
        parameters (see LightProfile).
        """

    @abc.abstractmethod
    def terms(self, params: ParamValues, q: float) -> np.ndarray:
        """
        Return its terms at the values of its parameters, laid out in a
        shape of the axis ratio q (1 for a sphere; ignored by a profile
        that does not take a shape): the amplitude (the density, in the
        unit of the light per arcsec), the scale (arcsec) and the axis
        ratio of each, an array of shape (nterms, 3).

        Raises
        ------
        ModelEvaluationError
            If a scale or an axis ratio is not greater than zero.
        """

    @abc.abstractmethod
    def projected_terms(
            self, params: ParamValues, q: float, incl: float
    ) -> np.ndarray:
        """
        Return the terms of its projection on the sky at the inclination
        incl (degrees; see terms): the amplitude (the surface density,
        in the unit of the light), the scale and the projected axis
        ratio q' of each, q'^2 = cos^2(incl) + q^2 sin^2(incl), of the
        function exp(-c u^p), times exp(T) if that has a table
        (see tabulates_projection).
        """

    @abc.abstractmethod
    def core(
            self, params: ParamValues, q: float, incl: float | None
    ) -> float:
        """
        Return the distance from its centre, along its short axis, over
        which its light changes by a factor exp(PEAK_CHANGE) (arcsec;
        see peaks.Peak): that of its projection at the inclination incl
        (degrees; see projected_terms), or of its density (None; see
        terms), 0 if that can be infinite at the centre.
        """

    @abc.abstractmethod
    def flux(self, params: ParamValues) -> float:
        """
        Return its flux at the values of its parameters: the integral of
        its surface density to any radius (the unit of the light times
        arcsec^2), the same in any shape and from any side.
        """

    @abc.abstractmethod
    def cut(self, params: ParamValues, q: float, rmax: float) -> float:
        """
        Return the share of its light that the sphere of radius rmax
        (arcsec) around its centre cuts (see Spheroid), at the values of
        its parameters, laid out in a shape of axis ratio q (see terms):
        that of each term beyond its spheroidal radius rmax / max(1, q).
        """

    @abc.abstractmethod
    def mass_terms(
            self,
            params: ParamValues,
            shape: SpheroidShape | None,
            kpc_per_arcsec: float
    ) -> list[tuple[SpheroidShape, SpheroidProfile, ParamValues]]:
        """
        Return the terms of its density that the mass of the galaxy
        follows (see mass.base.SpheroidDensity), at the values of its
        parameters, laid out in the given shape (none for a profile that
        takes none), in a galaxy of the given length of an arcsec (kpc):
        the shape, the profile and the values of their parameters of
        each, of the total mass of its light (that times kpc^2), to any
        radius.
        """

    def table(
            self, params: ParamValues, projected: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Return the table T of its function, or of that of its projection
        (projected; see tabulates_projection), at the values of its
        parameters (see the native LightProfileArgs::table): T at
        ln u = zero + i * step for the ntable points i, and the range
        (zero, step, slope), where slope is that of T in ln u below the
        first point.

        Raises
        ------
        NotImplementedError
            If it has no table (see ntable).
        """
        raise NotImplementedError(
            f"the light profile '{self.type()}' has no table")

    def ends(self) -> bool:
        """
        Check whether its terms end, at their scale: whether their
        function is (1 - u^2)^e (see edge); not by default.
        """
        return False

    def edge(self, params: ParamValues, projected: bool) -> float:
        """
        Return the exponent e of the function of its terms, or of those
        of its projection (projected), at the values of its parameters.

        Raises
        ------
        NotImplementedError
            If its terms do not end (see ends).
        """
        raise NotImplementedError(
            f"the light profile '{self.type()}' does not end")

    def takes_nodes(self) -> bool:
        """
        Check whether it is given at the nodes of its spheroid
        (see on_nodes); not by default.
        """
        return False

    def on_nodes(self, radii: np.ndarray, interp: str) -> LightProfile:
        """
        Return it on the nodes of its spheroid (see Spheroid): their
        radii (arcsec, from 0) and the interpolation between them;
        itself unless it is given at nodes (see takes_nodes).
        """
        return self

    def npieces(self) -> int:
        """
        Return the number of the pieces of its surface density
        (see pieces); 0 without them.
        """
        return 0

    def pieces(self, params: ParamValues) -> np.ndarray:
        """
        Return the pieces of its face-on surface density at the values
        of its parameters (see the native LightProfileArgs::pieces): of
        each, its inner and outer radius (arcsec) and the coefficients
        of the powers 3, 2, 1 and 0 of the radius minus the inner one,
        one piece after the other.

        Raises
        ------
        NotImplementedError
            If it has none (see npieces).
        """
        raise NotImplementedError(
            f"the light profile '{self.type()}' has no pieces")

    def light(self, params: ParamValues, q: float) -> SpheroidLight:
        """
        Return its light at the values of its parameters, laid out in a
        shape of the axis ratio q (see terms), as the motion of the
        stars of its spheroid takes it (see SpheroidLight): that of its
        terms, their function and its table.
        """
        return TermsLight(
            self.terms(params, q), self.function(params),
            self.table(params) if self.ntable() else None)

    def projected_density(
            self,
            params: ParamValues,
            q: float,
            incl: float,
            major: np.ndarray,
            minor: np.ndarray
    ) -> np.ndarray:
        """
        Return the surface density of its projection at the inclination
        incl (degrees; see projected_terms), at the values of its
        parameters, laid out in a shape of the axis ratio q, at the
        points of the sky (major, minor) along the major and the minor
        axis of the projection (arcsec from its centre), as its images
        have it: the sum of the terms of the projection.
        """
        c, power = self.function(params)
        density = np.zeros(np.broadcast(major, minor).shape)
        for amplitude, scale, qp in self.projected_terms(params, q, incl):
            m = np.sqrt(major ** 2 + (minor / qp) ** 2)
            density += amplitude * np.exp(-c * (m / scale) ** power)
        return density


class LightCurve(LightProfile, abc.ABC):
    """
    A profile whose surface brightness, seen face-on, is an amplitude
    times a curve of the radius (see math.curves.Curve): it is the
    spherical deprojection of that, laid out in a shape (see Spheroid).
    Its density can be infinite at the centre and is computed
    numerically (see mass.spherical.deprojected): f(u) = exp(T(ln u) -
    c u^p), with c and p of the fall of the curve far out, so that T,
    the table of ln f + c u^p, is smooth. Its projection is the curve,
    by a table too.
    """

    @abc.abstractmethod
    def _curve(self, params: ParamValues) -> tuple[Curve, float]:
        """
        Return its curve at the values of its parameters, of the bend 1,
        and the unit of its radius (arcsec).
        """

    def takes_shape(self) -> bool:
        return True

    def nterms(self) -> int:
        return 1

    def ntable(self) -> int:
        return _CURVE_TABLE_SIZE

    def tabulates_projection(self) -> bool:
        return True

    def table(
            self, params: ParamValues, projected: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        return _curve_table(self._curve(params)[0], projected)

    def function(self, params: ParamValues) -> tuple[float, float]:
        return self._curve(params)[0].tail()

    def terms(self, params: ParamValues, q: float) -> np.ndarray:
        # The density of the sphere is that of the curve over its unit;
        # squashed into the axis ratio q, it is that / q
        amplitude, scale = self._amplitude(params), self._curve(params)[1]
        with np.errstate(divide='ignore', invalid='ignore'):
            return _checked_terms(np.array(
                [[amplitude / np.float64(scale * q), scale, q]]))

    def projected_terms(
            self, params: ParamValues, q: float, incl: float
    ) -> np.ndarray:
        # The projection of rho_sph(m) / q is Sigma_sph(m') / q'
        amplitude, scale = self._amplitude(params), self._curve(params)[1]
        qp = projected_ratio(q, incl)
        with np.errstate(divide='ignore', invalid='ignore'):
            return _checked_terms(np.array(
                [[amplitude / np.float64(qp), scale, qp]]))

    def projected_density(
            self,
            params: ParamValues,
            q: float,
            incl: float,
            major: np.ndarray,
            minor: np.ndarray
    ) -> np.ndarray:
        curve, scale = self._curve(params)
        qp = projected_ratio(q, incl)
        m = np.sqrt(major ** 2 + (minor / qp) ** 2)
        return self._amplitude(params) / qp * np.exp(
            curve.log_value(m / scale))

    def core(
            self, params: ParamValues, q: float, incl: float | None
    ) -> float:
        if incl is None:
            return 0.0
        curve, scale = self._curve(params)
        return float(scale * curve.core(PEAK_CHANGE)
                     * min(projected_ratio(q, incl), 1))

    def flux(self, params: ParamValues) -> float:
        curve, scale = self._curve(params)
        return float(self._amplitude(params) * scale ** 2 * curve.flux())

    def cut(self, params: ParamValues, q: float, rmax: float) -> float:
        curve, scale = self._curve(params)
        with np.errstate(divide='ignore', invalid='ignore'):
            return float(1 - curve_sphere(curve).mass(
                rmax / np.float64(max(1.0, q) * scale)))

    def mass_terms(
            self,
            params: ParamValues,
            shape: SpheroidShape | None,
            kpc_per_arcsec: float
    ) -> list[tuple[SpheroidShape, SpheroidProfile, ParamValues]]:
        # The same curve, of the mass of its light, in kpc
        curve, scale = self._curve(params)
        with np.errstate(divide='ignore', invalid='ignore'):
            log_m = np.log10(self.flux(params) * kpc_per_arcsec ** 2)
        values = dict(log_m=log_m, s=scale * kpc_per_arcsec) \
            | {name: params[name] for name in shape.pdescs()}
        return [(shape, ProfileCurve(curve), values)]

    def _amplitude(self, params: ParamValues) -> float:
        """Return its amplitude, that of its curve."""
        return params[self.amplitudes()[0]]


# The number of points of the tables of the curves (see LightCurve), and
# the Gauss-Legendre nodes of each part of the integral that deprojects
# them
_CURVE_TABLE_SIZE = 512
_CURVE_TABLE_NNODES = 32


@functools.lru_cache(maxsize=64)
def _curve_table(
        curve: Curve, projected: bool
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the table of a curve of the bend 1 (see LightCurve): of its
    deprojection, or of itself (projected), with a point at the bend.
    """
    start, stop = np.log(curve.extent())
    step = (stop - start) / (_CURVE_TABLE_SIZE - 1)
    zero = step * np.round(start / step)
    u = np.exp(zero + step * np.arange(_CURVE_TABLE_SIZE))
    log_f = curve.log_value(u) if projected else np.log(np.maximum(
        deprojected(curve, u, _CURVE_TABLE_NNODES), 1e-300))
    c, p = curve.tail()
    table = log_f + c * u ** p
    return table, np.array([zero, step, (table[1] - table[0]) / step])


class LightSersic(LightCurve):
    """
    A Sersic profile, deprojected and laid out in a shape: seen face-on,
    its surface brightness is ie exp(-b ((R / re)^(1/n) - 1)), of its
    brightness ie at the effective radius re (arcsec; within which half
    of its light is) and the index n in [0.3, 12], with b(n) exact. Its
    density is infinite at the centre for n > 1 (see LightCurve). Its
    projection is exact, without a table.
    """

    @staticmethod
    def type() -> str:
        return 'sersic'

    @staticmethod
    def type_title() -> str:
        return 'Sersic'

    def pdescs(
            self, quantity: str = 'surface brightness'
    ) -> dict[str, ParamDesc]:
        return dict(
            ie=ParamScalarDesc(
                title=f'Effective {quantity}',
                desc=f"the {quantity} at the effective radius, face-on",
                default=1),
            re=ParamScalarDesc(
                title='Effective radius', desc="the effective radius",
                min=0, min_exclusive=True, unit='arcsec', default=1),
            n=ParamScalarDesc(
                title='Sersic index', desc="the Sersic index", min=0.3,
                max=12, unit='', default=4))

    def amplitudes(self) -> tuple[str, ...]:
        return ('ie',)

    def tabulates_projection(self) -> bool:
        return False

    def projected_terms(
            self, params: ParamValues, q: float, incl: float
    ) -> np.ndarray:
        # ie exp(-b (u^(1/n) - 1)) = ie e^b exp(-b u^(1/n))
        terms = super().projected_terms(params, q, incl)
        terms[:, 0] *= np.exp(sersic_b(float(params['n'])))
        return terms

    def _curve(self, params: ParamValues) -> tuple[Curve, float]:
        return Sersic(float(params['n'])), params['re']


class LightBrokenExponential(LightCurve):
    """
    An exponential with a break, deprojected and laid out in a shape:
    seen face-on, its surface brightness is i0 at the centre and falls
    as an exponential of the scale length s1 out to the break radius rb,
    and as one of the scale length s2 beyond it, changing over the width
    w (arcsec; see math.curves.BrokenExponential).
    """

    @staticmethod
    def type() -> str:
        return 'broken_exponential'

    @staticmethod
    def type_title() -> str:
        return 'Broken exponential'

    def pdescs(
            self, quantity: str = 'surface brightness'
    ) -> dict[str, ParamDesc]:
        return dict(i0=ParamScalarDesc(
            title=f'Central {quantity}',
            desc=f"the {quantity} at the centre, face-on", default=1)
        ) | broken_exponential_pdescs()

    def amplitudes(self) -> tuple[str, ...]:
        return ('i0',)

    def _curve(self, params: ParamValues) -> tuple[Curve, float]:
        rb = float(params['rb'])
        return broken_exponential(params, unit=rb), rb


class LightCoreSersic(LightCurve):
    """
    A Sersic profile with a core, deprojected and laid out in a shape:
    seen face-on, its surface brightness is a Sersic profile of the
    effective radius re and the index n outside the break radius rb
    (arcsec), where it is ib, and within it the power law r^-g, flat for
    g = 0; b is how sharply one changes to the other
    (see math.curves.CoreSersic).
    """

    @staticmethod
    def type() -> str:
        return 'core_sersic'

    @staticmethod
    def type_title() -> str:
        return 'Core-Sersic'

    def pdescs(
            self, quantity: str = 'surface brightness'
    ) -> dict[str, ParamDesc]:
        return dict(ib=ParamScalarDesc(
            title=f'{quantity[0].upper()}{quantity[1:]} at the break',
            desc=f"the {quantity} at the break radius, face-on", default=1)
        ) | core_sersic_pdescs()

    def amplitudes(self) -> tuple[str, ...]:
        return ('ib',)

    def _curve(self, params: ParamValues) -> tuple[Curve, float]:
        rb = float(params['rb'])
        return core_sersic(params, unit=rb), rb


class LightFerrers(LightCurve):
    """
    A Ferrers profile, deprojected and laid out in a shape: seen
    face-on, its surface brightness is i0 at the centre, flat there, and
    ends at the radius rout (arcsec): i0 (1 - (R / rout)^2)^b, of the
    exponent b >= 1/2, the smaller the sharper its edge (see
    math.curves.Ferrers). The profile of bars: 2 is usual. Its density,
    which goes as (1 - (m / rout)^2)^(b - 1/2) and ends there too, and
    its projection are exact, without tables.
    """

    @staticmethod
    def type() -> str:
        return 'ferrers'

    @staticmethod
    def type_title() -> str:
        return 'Ferrers'

    def pdescs(
            self, quantity: str = 'surface brightness'
    ) -> dict[str, ParamDesc]:
        return dict(i0=ParamScalarDesc(
            title=f'Central {quantity}',
            desc=f"the {quantity} at the centre, face-on", default=1)
        ) | ferrers_pdescs()

    def amplitudes(self) -> tuple[str, ...]:
        return ('i0',)

    def ntable(self) -> int:
        return 0

    def tabulates_projection(self) -> bool:
        return False

    def ends(self) -> bool:
        return True

    def edge(self, params: ParamValues, projected: bool) -> float:
        return float(params['b']) - (0.0 if projected else 0.5)

    def terms(self, params: ParamValues, q: float) -> np.ndarray:
        terms = super().terms(params, q)
        terms[:, 0] *= self._curve(params)[0].sphere().central_density()
        return terms

    def core(
            self, params: ParamValues, q: float, incl: float | None
    ) -> float:
        # Its density is flat at the centre too, of another exponent
        projected = incl is not None
        ratio = projected_ratio(q, incl) if projected else q
        curve, scale = self._curve(params)
        curve = dataclasses.replace(curve, b=self.edge(params, projected))
        return float(scale * curve.core(PEAK_CHANGE) * min(ratio, 1))

    def light(self, params: ParamValues, q: float) -> SpheroidLight:
        return EndingLight(self.terms(params, q), self.edge(params, False))

    def _curve(self, params: ParamValues) -> tuple[Ferrers, float]:
        rout = float(params['rout'])
        return ferrers(params, unit=rout), rout


class LightMGE(LightProfile):
    """
    A multi-Gaussian expansion (MGE): a sum of ngauss flattened
    Gaussians, each of its own axis ratio. Gaussian k is, seen face-on,
    of the peak surface brightness i0[k] and the dispersion sigma[k]
    (arcsec), with the intrinsic axis ratio q[k] (its height over its
    width, flattened for q < 1): the density i0 / (sqrt(2 pi) sigma q)
    exp(-m^2 / (2 sigma^2)), m^2 = R^2 + z^2 / q^2, of the total light 2
    pi i0 sigma^2, exactly (the voxels sample it, see Spheroid: a
    Gaussian much thinner than a voxel needs finer ones). It has its own
    axis ratios: it takes no shape. Its parameters are vectors of ngauss
    elements.

    Parameters
    ----------
    ngauss : int
        The number of its Gaussians.

    Raises
    ------
    ValueError
        If ngauss is not a positive integer.
    """

    config_titles = dict(ngauss='Gaussians')
    config_start = dict(ngauss=3)

    @staticmethod
    def type() -> str:
        return 'mge'

    @staticmethod
    def type_title() -> str:
        return 'Multi-Gaussian expansion'

    def dump(self) -> dict[str, Any]:
        return super().dump() | dict(ngauss=self._ngauss)

    def __init__(self, ngauss: PositiveInt):
        check_options(LightMGE.__init__, locals())
        self._ngauss = ngauss

    def ngauss(self) -> int:
        """Return the number of its Gaussians."""
        return self._ngauss

    def pdescs(
            self, quantity: str = 'surface brightness'
    ) -> dict[str, ParamDesc]:
        n = self._ngauss
        return dict(
            i0=ParamVectorDesc(
                n, title=f'Peak {quantity}',
                desc=f"the peak {quantity} of each Gaussian, face-on",
                default=1),
            sigma=ParamVectorDesc(
                n, title='Width', desc="the dispersion of each Gaussian",
                min=0, min_exclusive=True, unit='arcsec', default=1),
            q=ParamVectorDesc(
                n, title='Axis ratio',
                desc="the intrinsic axis ratio of each Gaussian (height "
                     "over width)", min=0, min_exclusive=True, unit='',
                default=0.8))

    def amplitudes(self) -> tuple[str, ...]:
        return ('i0',)

    def takes_shape(self) -> bool:
        return False

    def nterms(self) -> int:
        return self._ngauss

    def ntable(self) -> int:
        return 0

    def function(self, params: ParamValues) -> tuple[float, float]:
        return 0.5, 2.0

    def terms(self, params: ParamValues, q: float) -> np.ndarray:
        i0, sigma, ratio = (
            np.asarray(params[name], dtype=float)
            for name in ('i0', 'sigma', 'q'))
        with np.errstate(divide='ignore', invalid='ignore'):
            return _checked_terms(np.stack(
                (i0 / (np.sqrt(2 * np.pi) * sigma * ratio), sigma, ratio),
                axis=-1))

    def projected_terms(
            self, params: ParamValues, q: float, incl: float
    ) -> np.ndarray:
        i0, sigma, ratio = (
            np.asarray(params[name], dtype=float)
            for name in ('i0', 'sigma', 'q'))
        qp = projected_ratio(ratio, incl)
        with np.errstate(divide='ignore', invalid='ignore'):
            return _checked_terms(
                np.stack((i0 / qp, sigma, qp), axis=-1))

    def core(
            self, params: ParamValues, q: float, incl: float | None
    ) -> float:
        # That of its narrowest Gaussian with light
        ratio = np.asarray(params['q'], dtype=float)
        if incl is not None:
            ratio = projected_ratio(ratio, incl)
        widths = np.asarray(params['sigma']) * np.sqrt(2 * PEAK_CHANGE) \
            * np.minimum(ratio, 1)
        return float(np.min(
            widths, where=np.asarray(params['i0']) != 0, initial=np.inf))

    def flux(self, params: ParamValues) -> float:
        i0, sigma = (
            np.asarray(params[name], dtype=float) for name in ('i0', 'sigma'))
        return float(np.sum(2 * np.pi * i0 * sigma ** 2))

    def cut(self, params: ParamValues, q: float, rmax: float) -> float:
        # The share of the light of a 3d Gaussian beyond x dispersions,
        # 1 - erf(x / sqrt(2)) + sqrt(2 / pi) x exp(-x^2 / 2), of each
        # Gaussian, weighted by its light
        i0, sigma, ratio = (
            np.asarray(params[name], dtype=float)
            for name in ('i0', 'sigma', 'q'))
        with np.errstate(divide='ignore', invalid='ignore'):
            x = rmax / (np.maximum(1, ratio) * sigma)
            beyond = scipy.special.erfc(x / np.sqrt(2)) \
                + np.sqrt(2 / np.pi) * x * np.exp(-x ** 2 / 2)
            light = i0 * sigma ** 2
            return float(np.sum(light * beyond) / np.sum(light))

    def mass_terms(
            self,
            params: ParamValues,
            shape: SpheroidShape | None,
            kpc_per_arcsec: float
    ) -> list[tuple[SpheroidShape, SpheroidProfile, ParamValues]]:
        # A flattened spherical Gaussian of the mass of its light, 2 pi
        # i0 sigma^2, in kpc, of each
        flattened, gaussian = ShapeFlattened(), ProfileGauss()
        terms = []
        for i0, sigma, q in zip(*(
                np.asarray(params[name], dtype=float)
                for name in ('i0', 'sigma', 'q'))):
            with np.errstate(divide='ignore', invalid='ignore'):
                log_m = np.log10(
                    2 * np.pi * i0 * (sigma * kpc_per_arcsec) ** 2)
            terms.append((flattened, gaussian, dict(
                log_m=log_m, sigma=sigma * kpc_per_arcsec, q=q)))
        return terms


class LightNodewise(LightProfile):
    """
    A profile given at the nodes of its spheroid, e.g. the measured
    profile of a bulge, or a free one. Laid out in a shape and seen
    face-on, its surface brightness is the parameter i at each node (its
    rnodes, see Spheroid) but the last, where it is 0, interpolated
    between them as the spheroid says (its interp: linear, or a cubic,
    akima or pchip), and 0 beyond the last node. Its density is the
    exact spherical deprojection of that, laid out in the shape (see
    mass.spherical.NodewiseSigma; a logarithmic cusp at the centre,
    where the brightness falls), and its projection is exact. A
    brightness that rises outward too steeply has a negative density, of
    no model: an error (ModelEvaluationError).
    """

    @staticmethod
    def type() -> str:
        return 'nodewise'

    @staticmethod
    def type_title() -> str:
        return 'Nodewise'

    def __init__(self):
        check_options(LightNodewise.__init__, locals())
        self._radii: np.ndarray | None = None
        self._interp = 'linear'

    def takes_nodes(self) -> bool:
        return True

    def on_nodes(self, radii: np.ndarray, interp: str) -> LightNodewise:
        profile = LightNodewise()
        profile._radii = np.asarray(radii, dtype=float)
        profile._interp = interp
        return profile

    def pdescs(
            self, quantity: str = 'surface brightness'
    ) -> dict[str, ParamDesc]:
        return dict(i=ParamVectorDesc(
            len(self._placed_radii()) - 1,
            title=f'{quantity[0].upper()}{quantity[1:]}',
            desc=f"the {quantity} at each node but the last, face-on",
            default=1))

    def amplitudes(self) -> tuple[str, ...]:
        return ('i',)

    def amplitudes_nonlinear(self) -> str | None:
        # A cubic between the nodes is not linear in the values at
        # them
        if self._interp == 'linear':
            return None
        return (f"its interpolation '{self._interp}' between its nodes is "
                f"not linear in the values at them")

    def takes_shape(self) -> bool:
        return True

    def nterms(self) -> int:
        return 1

    def ntable(self) -> int:
        return 0

    def npieces(self) -> int:
        return len(self._placed_radii()) - 1

    def function(self, params: ParamValues) -> tuple[float, float]:
        # Unused: its pieces are its function
        return 0.0, 1.0

    def terms(self, params: ParamValues, q: float) -> np.ndarray:
        # The density of the sphere, of its pieces, squashed into the
        # axis ratio q: that / q
        q = np.float64(q)
        with np.errstate(divide='ignore', invalid='ignore'):
            return _checked_terms(np.array([[1 / q, 1.0, q]]))

    def projected_terms(
            self, params: ParamValues, q: float, incl: float
    ) -> np.ndarray:
        # The projection of rho_sph(m) / q is Sigma_sph(m') / q'
        qp = projected_ratio(q, incl)
        with np.errstate(divide='ignore', invalid='ignore'):
            return _checked_terms(np.array([[1 / qp, 1.0, qp]]))

    def core(
            self, params: ParamValues, q: float, incl: float | None
    ) -> float:
        if incl is None:
            return 0.0
        # By the change of its brightness to its second node
        first, second = np.abs(np.append(params['i'], 0.0)[:2])
        with np.errstate(divide='ignore', invalid='ignore'):
            change = np.abs(np.log(first / second))
        if not change > 0:
            return np.inf
        return float(self._placed_radii()[1] * PEAK_CHANGE / change
                     * min(projected_ratio(q, incl), 1))

    def pieces(self, params: ParamValues) -> np.ndarray:
        sigma = self._sigma(params)
        nodes = sigma.nodes()
        return np.column_stack(
            (nodes[:-1], nodes[1:], sigma.local_pieces().T)).ravel()

    def light(self, params: ParamValues, q: float) -> SpheroidLight:
        return NodewiseLight(self._sigma(params), q)

    def projected_density(
            self,
            params: ParamValues,
            q: float,
            incl: float,
            major: np.ndarray,
            minor: np.ndarray
    ) -> np.ndarray:
        amplitude, _, qp = self.projected_terms(params, q, incl)[0]
        m = np.sqrt(major ** 2 + (minor / qp) ** 2)
        return amplitude * self._sigma(params).surface_density(m)

    def flux(self, params: ParamValues) -> float:
        return self._sigma(params).total()

    def cut(self, params: ParamValues, q: float, rmax: float) -> float:
        sigma = self._sigma(params)
        total = sigma.total()
        if not total > 0:
            return 0.0
        return float(1 - sigma.enclosed(rmax / max(1.0, q)) / total)

    def mass_terms(
            self,
            params: ParamValues,
            shape: SpheroidShape | None,
            kpc_per_arcsec: float
    ) -> list[tuple[SpheroidShape, SpheroidProfile, ParamValues]]:
        # The nodewise profile of the mass of its light, in kpc: its
        # surface brightness per arcsec^2, of the radii in arcsec, is
        # the projected density per kpc^2 of the mass of the light times
        # kpc^2, of the radii in kpc
        radii = self._placed_radii()
        with np.errstate(divide='ignore', invalid='ignore'):
            log_sigma = np.log10(np.asarray(params['i'], dtype=float))
        values = dict(log_sigma=log_sigma) \
            | {name: params[name] for name in shape.pdescs()}
        return [(shape, ProfileNodewise(
            (radii * kpc_per_arcsec).tolist(), self._interp), values)]

    def _placed_radii(self) -> np.ndarray:
        """
        Return the radii of its nodes (arcsec), those of its spheroid.

        Raises
        ------
        RuntimeError
            If it is not on the nodes of a spheroid (see on_nodes).
        """
        if self._radii is None:
            raise RuntimeError(
                "a nodewise light profile is on the nodes of its spheroid: "
                "see LightProfile.on_nodes")
        return self._radii

    def _sigma(self, params: ParamValues) -> NodewiseSigma:
        """
        Return its face-on surface brightness at the values of its
        parameters, with an error where its density is negative.

        Raises
        ------
        ModelEvaluationError
            If its density is negative somewhere.
        """
        radii = self._placed_radii()
        values = np.append(np.asarray(params['i'], dtype=float), 0.0)
        sigma = NodewiseSigma(radii, values, self._interp)
        # Where the brightness rises, its density can be negative:
        # checked at the nodes and at points between them
        check = np.union1d(radii[1:-1], np.linspace(
            0, radii[-1], 8 * len(radii) + 1)[1:-1])
        with np.errstate(divide='ignore', invalid='ignore'):
            density = sigma.density(check)
        if np.any(density < 0):
            raise ModelEvaluationError(
                f"the nodewise light profile has a negative density: its "
                f"surface brightness (i {np.round(values[:-1], 4).tolist()}) "
                f"rises outward too steeply")
        return sigma


def _checked_terms(terms: np.ndarray) -> np.ndarray:
    """
    Return the terms of a light profile (see LightProfile.terms),
    checked: a scale or an axis ratio that is not greater than zero
    (e.g. of a tie, since their parameters are) has no light.

    Raises
    ------
    ModelEvaluationError
        If a scale or an axis ratio is not greater than zero.
    """
    # An error, not NaN light: a comparison would score a model of NaN
    # as one without values there, a flat chi-square that can beat a
    # real fit; a fitter takes the error as a point it cannot evaluate
    invalid = ~((terms[:, 1] > 0) & (terms[:, 2] > 0))
    if invalid.any():
        scale, ratio = terms[invalid][0, 1:]
        raise ModelEvaluationError(
            f"the light of the spheroid needs scales and axis ratios above "
            f"0; one is {scale:g} with the axis ratio {ratio:g}")
    return terms


light_profile_parser = TypedParser(LightProfile, [
    LightSersic,
    LightCoreSersic,
    LightBrokenExponential,
    LightFerrers,
    LightMGE,
    LightNodewise], family='light_profile', family_title='Light profile')
