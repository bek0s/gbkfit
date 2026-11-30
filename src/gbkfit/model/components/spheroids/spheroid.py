"""
The spheroid components: the light of a spheroid of stars (e.g. a bulge,
or an elliptical galaxy), a light profile (LightProfile) laid out in a
shape, whose type says how its stars move: as traits give, or not at all
(TraitSpheroid), by the Jeans equations in the gravity of its galaxy
(JeansSpheroid), or as a superposition of orbits in it (OrbitSpheroid).
"""

import abc
import functools
from collections.abc import Callable, Sequence
from typing import Annotated, Any, Literal, TypeAlias

from annotated_types import Ge, Gt
from pydantic import FiniteFloat

import astropy.units
import numpy as np
import numpy.typing as npt
import scipy.special

from gbkfit.config import (
    Choices, Seed, TypedParser, TypedSerializable, Unit, check_options)
from gbkfit.driver import DeviceArray, Driver
from gbkfit.params import (
    ModelEvaluationError, ParamDesc, ParamScalarDesc, ParamValues,
    ParamVectorDesc, pdescs_with_units)
from ...mass._numerics import (
    sersic_b, sersic_density_table, sersic_tables)
from ...mass import FollowedDensity, SpheroidDensity, projected_ratio
from ...mass._nodewise import NodewiseSigma
from ...mass.profiles import (
    ProfileGauss, ProfileNodewise, ProfileSersic, SpheroidProfile)
from ...mass.shapes import (
    ShapeFlattened, ShapeSphere, SpheroidShape, spheroid_shape_parser)
from .. import traits
from .._common import Interp, RNodes, RStep, dump_name
from .._needs import Need
from .._line_opacity import LineOpacity, line_opacity_traits
from .._native import (
    NativeComponentPlan, NativePlan, ParamBuffer, light_setup,
    evaluate_native, light_pdescs)
from .._nodal import NodalTraits, evaluate_native_traits, native_traits
from .._units import density_unit, line_opacity_unit, mass_per_unit
from ..base import (
    Component, ComponentLinks, ComponentPart, ComponentState, FieldsLayout,
    FrameParams, NativeGrid, SceneTarget)
from ...geometries import geometry_pdesc
from ...linearity import Additive, Orbits
from ..extinction import ExtinctionLaw
from ..lines import Band, Line
from ..nodes import Nodes, as_nodes
from ..parts import kinematic_traits
from ..roles import (
    ContinuumRole, DustRole, Light, LineRole, Opacity, SelfAbsorbingRole,
    role_options)
from ..tracers import View
from ._anisotropy import (
    AnisotropyFormula, JeansAnisotropy, jeans_anisotropy_parser)
from ._jeans_cyl import CylindricalJeans
from ._jeans_sph import SphericalJeans
from ._light import NodewiseLight, SpheroidLight, TermsLight
from ._motion import TRAIT_KINDS, SpheroidMotion, TraitsMotion
from ._profiles import (
    JeansSpheroidProfiles, SpheroidProfiles, TraitSpheroidProfiles,
    spheroid_families)
from ._schwarzschild import SchwarzschildMotion
from ._stage import SpheroidStage


__all__ = [
    'AnisotropyFormula',
    'ContinuumJeansSpheroid',
    'ContinuumOrbitSpheroid',
    'ContinuumSpheroid',
    'DustSpheroid',
    'JEANS_ALIGNMENTS',
    'JeansAnisotropy',
    'JeansSpheroid',
    'LightMGE',
    'LightNodewise',
    'LightProfile',
    'LightSersic',
    'LineJeansSpheroid',
    'LineSpheroid',
    'OrbitSpheroid',
    'Spheroid',
    'TraitSpheroid',
    'jeans_anisotropy_parser',
    'light_profile_parser'
]


# The largest radius of a spheroid
RMax: TypeAlias = Annotated[FiniteFloat, Gt(0), Unit('arcsec')]


class LightProfile(TypedSerializable, abc.ABC):
    """
    The light profile of a spheroid (see Spheroid): its density as a sum
    of terms, each a function of its own spheroidal radius m, m^2 = R^2 +
    z^2 / q^2 (R the distance from the axis of the spheroid and z the
    height along it, arcsec; q the axis ratio of the term, its height over
    its width): an amplitude times f(m / s), of the scale s, f(u) =
    exp(T(ln u) - c u^p), with c and p of the profile (see function) and
    T its table (see table), or 0 without one. Seen on the sky, a term
    projects to a term of the axis ratio q' (see projected_terms) of the
    function exp(-c u^p): its profile is a sum of Sersic profiles.

    A profile given at the nodes of its spheroid (see takes_nodes, e.g.
    LightNodewise) has one term instead, of the scale 1, whose function
    is the exact deprojection of its face-on surface density, a
    polynomial between each two nodes (see pieces); seen on the sky, that
    surface density, of the projected axis ratio.
    """

    def dump(self) -> dict[str, Any]:
        return dict(type=self.type())

    @abc.abstractmethod
    def pdescs(self) -> dict[str, ParamDesc]:
        """Return its parameters, by name."""
        pass

    @abc.abstractmethod
    def amplitudes(self) -> tuple[str, ...]:
        """
        Return its parameters whose elements are the amplitudes of its
        terms: its light is linear in them (see Component.linear_params).
        """
        pass

    def amplitudes_nonlinear(self) -> str | None:
        """
        Return why its light is not linear in its amplitudes (see
        amplitudes), if it is not: e.g. an interpolation between nodes
        that is not linear in the values at them. None by default.
        """
        return None

    @abc.abstractmethod
    def takes_shape(self) -> bool:
        """
        Check whether it is laid out in a shape (see Spheroid), or has the
        axis ratios of its terms itself.
        """
        pass

    @abc.abstractmethod
    def nterms(self) -> int:
        """Return the number of its terms."""
        pass

    @abc.abstractmethod
    def ntable(self) -> int:
        """
        Return the number of points of the table of its function (see
        table); 0 without one.
        """
        pass

    @abc.abstractmethod
    def function(self, params: ParamValues) -> tuple[float, float]:
        """
        Return c and p of the function of its terms at the values of its
        parameters (see LightProfile).
        """
        pass

    @abc.abstractmethod
    def terms(self, params: ParamValues, q: float) -> np.ndarray:
        """
        Return its terms at the values of its parameters, laid out in a
        shape of the axis ratio q (1 for a sphere; ignored by a profile
        that does not take a shape): the amplitude (the density, in the
        unit of the light per arcsec), the scale (arcsec) and the axis
        ratio of each, an array of shape (nterms, 3); NaN for a term of a
        scale or an axis ratio that is not greater than zero.
        """
        pass

    @abc.abstractmethod
    def projected_terms(
            self, params: ParamValues, q: float, incl: float
    ) -> np.ndarray:
        """
        Return the terms of its projection on the sky at the inclination
        incl (degrees; see terms): the amplitude (the surface density, in
        the unit of the light), the scale and the projected axis ratio
        q' of each, q'^2 = cos^2(incl) + q^2 sin^2(incl), of the function
        exp(-c u^p) (without the table).
        """
        pass

    @abc.abstractmethod
    def cut(self, params: ParamValues, q: float, rmax: float) -> float:
        """
        Return the share of its light that the sphere of radius rmax
        (arcsec) around its centre cuts (see Spheroid), at the values of
        its parameters, laid out in a shape of axis ratio q (see terms):
        that of each term beyond its spheroidal radius rmax / max(1, q).
        """
        pass

    @abc.abstractmethod
    def mass_terms(
            self,
            params: ParamValues,
            shape: SpheroidShape | None,
            kpc_per_arcsec: float
    ) -> list[tuple[SpheroidShape, SpheroidProfile, ParamValues]]:
        """
        Return the terms of its density that the mass of the galaxy
        follows (see mass.SpheroidDensity), at the values of its
        parameters, laid out in the given shape (none for a profile that
        takes none), in a galaxy of the given length of an arcsec (kpc):
        the shape, the profile and the values of their parameters of each,
        of the total mass of its light (that times kpc^2), to any radius.
        """
        pass

    def table(self, params: ParamValues) -> tuple[np.ndarray, np.ndarray]:
        """
        Return the table T of its function at the values of its
        parameters (see the native SpheroidArgs::table): T at ln u = zero
        + i * step for the ntable points i, and the range (zero, step,
        slope), where slope is that of T in ln u below the first point.

        Raises
        ------
        NotImplementedError
            If it has no table (see ntable).
        """
        raise NotImplementedError(
            f"the light profile '{self.type()}' has no table")

    def takes_nodes(self) -> bool:
        """
        Check whether it is given at the nodes of its spheroid (see
        on_nodes); not by default.
        """
        return False

    def on_nodes(self, radii: np.ndarray, interp: str) -> 'LightProfile':
        """
        Return it on the nodes of its spheroid (see Spheroid): their radii
        (arcsec, from 0) and the interpolation between them; itself unless
        it is given at nodes (see takes_nodes).
        """
        return self

    def npieces(self) -> int:
        """
        Return the number of the pieces of its surface density (see
        pieces); 0 without them.
        """
        return 0

    def pieces(self, params: ParamValues) -> np.ndarray:
        """
        Return the pieces of its face-on surface density at the values of
        its parameters (see the native SpheroidArgs::pieces): of each, its
        inner and outer radius (arcsec) and the coefficients of the powers
        3, 2, 1 and 0 of the radius minus the inner one, one piece after
        the other.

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
        shape of the axis ratio q (see terms), as the motion of the stars
        of its spheroid takes it (see SpheroidLight): that of its terms,
        their function and its table.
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
        parameters, laid out in a shape of the axis ratio q, at the points
        of the sky (major, minor) along the major and the minor axis of
        the projection (arcsec from its centre), as its images have it:
        the sum of the terms of the projection.
        """
        c, power = self.function(params)
        density = np.zeros(np.broadcast(major, minor).shape)
        for amplitude, scale, qp in self.projected_terms(params, q, incl):
            m = np.sqrt(major ** 2 + (minor / qp) ** 2)
            density += amplitude * np.exp(-c * (m / scale) ** power)
        return density


class LightSersic(LightProfile):
    """
    A Sersic profile, deprojected and laid out in a shape: seen face-on,
    its surface brightness is a Sersic profile. It is the spherical
    deprojection of the surface brightness ie exp(-b ((R / re)^(1/n) - 1))
    of a sphere, of its brightness ie at the effective radius re (arcsec;
    within which half of its light is) and the index n, with b(n) exact,
    laid out in a shape (see Spheroid). Its density, infinite at the
    centre for n > 1, is computed numerically (see
    mass._numerics.sersic_density_table), for n in [0.3, 12]: f(u) =
    exp(T(ln u) - b u^(1/n)), the table T of ln f + b u^(1/n) is smooth.
    Its projection is exact.
    """

    @staticmethod
    def type() -> str:
        return 'sersic'

    @staticmethod
    def type_title() -> str:
        return 'Sersic'

    def pdescs(self) -> dict[str, ParamDesc]:
        return dict(
            ie=ParamScalarDesc(
                title='Effective surface brightness',
                desc="the surface brightness at the effective radius, "
                     "face-on", default=1),
            re=ParamScalarDesc(
                title='Effective radius', desc="the effective radius",
                min=0, min_exclusive=True, unit='arcsec', default=1),
            n=ParamScalarDesc(
                title='Sersic index', desc="the Sersic index", min=0.3,
                max=12, unit='', default=4))

    def amplitudes(self) -> tuple[str, ...]:
        return ('ie',)

    def takes_shape(self) -> bool:
        return True

    def nterms(self) -> int:
        return 1

    def ntable(self) -> int:
        return _SERSIC_TABLE_SIZE

    def function(self, params: ParamValues) -> tuple[float, float]:
        n = float(params['n'])
        return sersic_b(n), 1 / n

    def terms(self, params: ParamValues, q: float) -> np.ndarray:
        # The face-on surface brightness ie at re is that of the density
        # ie / re f(r / re), with f the deprojection of exp(-b (u^(1/n) -
        # 1)); squashed into the axis ratio q, its density is that / q
        re, q = np.float64(params['re']), np.float64(q)
        with np.errstate(divide='ignore', invalid='ignore'):
            return _checked_terms(
                np.array([[params['ie'] / (re * q), re, q]]))

    def projected_terms(
            self, params: ParamValues, q: float, incl: float
    ) -> np.ndarray:
        # ie exp(-b (u^(1/n) - 1)) = ie e^b exp(-b u^(1/n)), of q' (the
        # projection of rho_sph(m) / q is Sigma_sph(m') / q')
        b = sersic_b(float(params['n']))
        qp = projected_ratio(q, incl)
        with np.errstate(divide='ignore', invalid='ignore'):
            return _checked_terms(np.array([[
                params['ie'] * np.exp(b) / qp, params['re'], qp]]))

    def cut(self, params: ParamValues, q: float, rmax: float) -> float:
        tables = sersic_tables(float(params['n']))
        scale = max(1.0, q) * np.float64(params['re'])
        with np.errstate(divide='ignore', invalid='ignore'):
            return float(1 - tables.mass(rmax / scale))

    def mass_terms(
            self,
            params: ParamValues,
            shape: SpheroidShape | None,
            kpc_per_arcsec: float
    ) -> list[tuple[SpheroidShape, SpheroidProfile, ParamValues]]:
        # (a Sersic profile of the mass of its light, 2 pi n re^2 ie e^b
        # b^-2n Gamma(2n), in kpc)
        n, re = float(params['n']), params['re']
        b = sersic_b(n)
        light = 2 * np.pi * n * re ** 2 * params['ie'] * np.exp(b) \
            * b ** (-2 * n) * scipy.special.gamma(2 * n)
        with np.errstate(divide='ignore', invalid='ignore'):
            log_m = np.log10(light * kpc_per_arcsec ** 2)
        values = dict(log_m=log_m, re=re * kpc_per_arcsec, n=n) \
            | {name: params[name] for name in shape.pdescs()}
        return [(shape, ProfileSersic(), values)]

    def table(self, params: ParamValues) -> tuple[np.ndarray, np.ndarray]:
        return _sersic_table(float(params['n']))


# The number of points of the tables of the Sersic profiles (see
# mass._numerics.sersic_density_table)
_SERSIC_TABLE_SIZE = 512


@functools.lru_cache(maxsize=64)
def _sersic_table(n: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the table of the Sersic profile of index n (see table): ln f
    + b u^(1/n), of f its deprojection (see
    mass._numerics.sersic_density_table).
    """
    log_f, (zero, step, _) = sersic_density_table(n, _SERSIC_TABLE_SIZE)
    u = np.exp(zero + step * np.arange(len(log_f)))
    table = log_f + sersic_b(n) * u ** (1 / n)
    return table, np.array([zero, step, (table[1] - table[0]) / step])


class LightMGE(LightProfile):
    """
    A multi-Gaussian expansion (MGE): a sum of ngauss flattened Gaussians,
    each of its own axis ratio. Gaussian k is, seen face-on, of the peak
    surface brightness i0[k] and the dispersion sigma[k] (arcsec), with
    the intrinsic axis ratio q[k] (its height over its width, flattened
    for q < 1): the density i0 / (sqrt(2 pi) sigma q) exp(-m^2 / (2
    sigma^2)), m^2 = R^2 + z^2 / q^2, of the total light 2 pi i0 sigma^2,
    exactly (the voxels sample it, see Spheroid: a Gaussian much thinner
    than a voxel needs finer ones). It has its own axis ratios: it takes
    no shape. Its parameters are vectors of ngauss elements.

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

    def __init__(self, ngauss: Annotated[int, Ge(1)]):
        check_options(LightMGE.__init__, locals())
        self._ngauss = ngauss

    def ngauss(self) -> int:
        """Return the number of its Gaussians."""
        return self._ngauss

    def pdescs(self) -> dict[str, ParamDesc]:
        n = self._ngauss
        return dict(
            i0=ParamVectorDesc(
                n, title='Peak surface brightness',
                desc="the peak surface brightness of each Gaussian, "
                     "face-on", default=1),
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
        # (a flattened spherical Gaussian of the mass of its light, 2 pi i0
        # sigma^2, in kpc, of each)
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
    A profile given at the nodes of its spheroid (its rnodes, see
    Spheroid), laid out in a shape: seen face-on, its surface brightness
    is the parameter i at each node but the last, where it is 0,
    interpolated between them as the spheroid says (its interp: linear,
    or a cubic, akima or pchip), and 0 beyond the last node; e.g. the
    measured profile of a bulge, or a free one. Its density is the exact
    spherical deprojection of that, laid out in the shape (see
    mass._nodewise.NodewiseSigma; a logarithmic cusp at the centre, where
    the brightness falls), and its projection is exact. A brightness that
    rises outward too steeply has a negative density, of no model: an
    error (ModelEvaluationError).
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

    def on_nodes(self, radii: np.ndarray, interp: str) -> 'LightNodewise':
        profile = LightNodewise()
        profile._radii = np.asarray(radii, dtype=float)
        profile._interp = interp
        return profile

    def pdescs(self) -> dict[str, ParamDesc]:
        return dict(i=ParamVectorDesc(
            len(self._placed_radii()) - 1, title='Surface brightness',
            desc="the surface brightness at each node but the last, "
                 "face-on", default=1))

    def amplitudes(self) -> tuple[str, ...]:
        return ('i',)

    def amplitudes_nonlinear(self) -> str | None:
        # (a cubic between the nodes is not linear in the values at them)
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
        # (unused: its pieces are its function)
        return 0.0, 1.0

    def terms(self, params: ParamValues, q: float) -> np.ndarray:
        # (the density of the sphere, of its pieces, squashed into the
        # axis ratio q: that / q)
        q = np.float64(q)
        with np.errstate(divide='ignore', invalid='ignore'):
            return _checked_terms(np.array([[1 / q, 1.0, q]]))

    def projected_terms(
            self, params: ParamValues, q: float, incl: float
    ) -> np.ndarray:
        # (the projection of rho_sph(m) / q is Sigma_sph(m') / q')
        qp = projected_ratio(q, incl)
        with np.errstate(divide='ignore', invalid='ignore'):
            return _checked_terms(np.array([[1 / qp, 1.0, qp]]))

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
        # (the nodewise profile of the mass of its light, in kpc: its
        # surface brightness per arcsec^2, of the radii in arcsec, is the
        # projected density per kpc^2 of the mass of the light times kpc^2,
        # of the radii in kpc)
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
        # (where the brightness rises, its density can be negative: checked
        # at the nodes and at points between them)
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
    Return the terms of a light profile (see LightProfile.terms), checked:
    a scale or an axis ratio that is not greater than zero (e.g. of a tie,
    since their parameters are) gives no light.

    Raises
    ------
    ModelEvaluationError
        If a scale or an axis ratio is not greater than zero.
    """
    # (an error, not NaN light: a comparison would score a model of NaN
    # as one without values there, a flat chi-square that can beat a real
    # fit; a fitter takes the error as a point it cannot evaluate: audit
    # 2026-10-31 #8)
    invalid = ~((terms[:, 1] > 0) & (terms[:, 2] > 0))
    if invalid.any():
        scale, ratio = terms[invalid][0, 1:]
        raise ModelEvaluationError(
            f"the light of the spheroid needs scales and axis ratios above "
            f"0; one is {scale:g} with the axis ratio {ratio:g}")
    return terms


light_profile_parser = TypedParser(LightProfile, [
    LightSersic,
    LightMGE,
    LightNodewise], family='light_profile')

# The geometric parameters of a spheroid: its centre, the orientation of
# its axis unless it is a sphere without kinematics, and with kinematics,
# its systemic velocity
GEOMETRY_PDESCS = {
    name: geometry_pdesc(name)
    for name in ('xpos', 'ypos', 'posa', 'incl', 'vsys')}


class Spheroid(Component, abc.ABC):
    """
    A spheroid of stars (e.g. a bulge, or an elliptical galaxy): a light
    profile laid out in a shape, whose stars move as its type says (see
    TraitSpheroid, JeansSpheroid and OrbitSpheroid). It is the density of
    its light profile, laid out in its shape (unless the profile has its
    own axis ratios, see LightMGE), and the motion of its stars, if they
    move (its kinematics, see SpheroidMotion; with a systemic velocity
    vsys). Its axis is the spin axis of a disk of its posa and incl; a
    sphere without kinematics has none (no posa or incl). Its light is a
    continuum (its stars: seen in images, and with kinematics, by the
    tracer losvd, the velocities of the stars), or with kinematics,
    emission lines (e.g. a halo of gas, or planetary nebulae of the stars
    of the Jeans equations; not of stars on orbits, which are recorded
    for the tracer losvd only).

    The stars of a spheroid of traits or of the Jeans equations move, at
    each point, with a Gaussian distribution of velocities, of a mean and
    a dispersion on the line of sight: the systemic velocity vsys and a
    rotation around its axis, and a velocity ellipsoid, aligned with
    spheres (of traits; see TraitSpheroid) or with cylinders (of the
    Jeans equations), its radial, tangential and vertical dispersions
    those of the cylinder at the midplane. The mean and the dispersion of
    the velocities of a line
    of sight (or of a bin) are then those of its stars, but not the shape
    of their distribution, which a Gaussian at each point does not give:
    its h3, h4 and the sigma of a Gauss-Hermite series fitted to it (e.g.
    by pPXF) are not those of the stars (a sigma 5% low, in a test of an
    isotropic Hernquist sphere). Fit their mean and dispersion:
    observations of moments of the method 'moments', with the data of
    pPXF converted (see gbkfit.moments.gauss_hermite_moments). The orbits
    of an OrbitSpheroid give the shape of the distribution as well (see
    SchwarzschildMotion).

    On a grid without a depth axis (e.g. the line of sight flat), it is
    its projection on the sky, exactly, to any radius; its kinematics need
    one. On a grid with a depth axis (where dust can dim it, or for its
    kinematics), it is evaluated at every voxel,
    within the sphere of radius rmax around its centre: each term of the
    profile (see LightProfile) up to its spheroidal radius m = rmax /
    max(1, q), the largest spheroid of its axis ratio q in the sphere; a
    warning says when that cuts more than 1% of its light. The voxels
    (or pixels) near its centre hold the mean of its density over them
    (where it can be infinite, e.g. a Sersic profile of n > 1), the
    others the density at their centre.

    The options that every spheroid takes:

    Parameters
    ----------
    profile : LightProfile
        Its light profile (of the optical depth of a spheroid of dust).
    rmax : float
        How far it is drawn on a grid with a depth axis: the radius
        (arcsec) of the sphere around its centre that holds its light
        there, which sets the depth axis (see Bounded).
    shape : SpheroidShape, optional
        Its shape (see mass.shapes): a sphere (the default), or flattened
        of the axis ratio q (a parameter), with the face-on projection of
        the sphere; none for a profile with its own axis ratios.
    rnodes : Nodes or Sequence of float, optional
        The radii of its nodes (arcsec), from 0 to rmax at least; by
        default 0 and rmax. They are radii on its midplane, where the
        distance from the axis and the spheroidal radius are one: each of
        its parts given at nodes takes them along its own radius, a
        profile given at nodes (see LightNodewise) along the spheroidal
        radius m (its shells), and its traits along the distance from the
        axis R (cylinders; see TraitSpheroid).
    interp : str, optional
        How the values at its nodes are interpolated between them:
        'linear', 'akima' or 'pchip'.
    name : str, optional
        Its name (see Component).

    Raises
    ------
    ValueError
        If rmax is not a finite number greater than zero, the light is
        not in bands, the profile has its own axis ratios and a shape is
        given, the nodes are not valid or not from 0 to rmax at least, or
        nodes are given and none of its parts are given at nodes.
    """

    config_titles = dict(
        profile='Profile', shape='Shape', rmax='Largest radius',
        rnodes='Nodes', interp='Interpolation')
    config_start = dict(profile=dict(type='sersic'), rmax=10)

    shape_parts = (
        ComponentPart('profile'), ComponentPart('shape'),
        ComponentPart('light'))

    def dump(self) -> dict[str, Any]:
        info = dict(type=self.type()) | dump_name(self) | dict(
            profile=light_profile_parser.dump(self._profile),
            rmax=self._rmax)
        if self._profile.takes_shape():
            info.update(shape=spheroid_shape_parser.dump(self._shape))
        info.update(self._motion_options())
        if self._rnodes is not None:
            info.update(rnodes=self._rnodes.dump())
        if self._takes_nodes:
            info.update(interp=self._interp)
        info.update(role_options(self.light(), self.opacity()))
        return info

    def _motion_options(self) -> dict[str, Any]:
        """
        Return the options of how its stars move, those of its type, for
        its configuration (see dump); none by default.
        """
        return {}

    def __init__(
            self,
            *,
            profile: LightProfile,
            rmax: RMax,
            light: Light | None,
            shape: SpheroidShape | None,
            motion: SpheroidMotion | None,
            name: str | None,
            opacity: Opacity | None = None,
            rnodes: Nodes | None = None,
            interp: Interp = 'linear'
    ):
        """
        motion is how its stars move, if they do, of its rmax: that of its
        type, which the constructor of the subclass makes, once it has
        checked the options (rmax among them; with its nodes, for its
        traits); opacity its dust or its line opacity, if any (see
        TraitSpheroid).
        """
        if not profile.takes_shape() and shape is not None:
            raise ValueError(
                f"the light profile '{profile.type()}' has the axis ratios "
                f"of its terms: it takes no shape")
        takes_nodes = profile.takes_nodes() \
            or (motion is not None and motion.takes_nodes())
        if not takes_nodes and (rnodes is not None or interp != 'linear'):
            raise ValueError(
                "rnodes and interp are the nodes of the parts of a spheroid "
                "given at nodes (a nodewise profile, or its traits): it has "
                "none")
        radii = np.asarray(
            (Nodes((0.0, float(rmax))) if rnodes is None else rnodes)
            .radii(), dtype=float)
        if radii[-1] < rmax:
            raise ValueError(
                f"the nodes of a spheroid go to its rmax ({rmax}) at least, "
                f"where its light is; they go to {radii[-1]:g}")
        super().__init__(name=name, light=light, opacity=opacity)
        if shape is None and profile.takes_shape():
            shape = ShapeSphere()
        profile = profile.on_nodes(radii, interp)
        self._rnodes = rnodes
        self._interp = interp
        self._takes_nodes = takes_nodes
        self._profile = profile
        self._rmax = float(rmax)
        self._shape = shape
        self._motion = motion
        axis = motion is not None \
            or not (shape is not None and shape.spherical())
        self._geometry_pdescs = {
            name: pdesc for name, pdesc in GEOMETRY_PDESCS.items()
            if name in ('xpos', 'ypos')
            or (name in ('posa', 'incl') and axis)
            or (name == 'vsys' and motion is not None)}
        # (the amplitudes of the profile in the unit of its light, or of
        # the optical depth of its dust)
        amplitudes = pdescs_with_units(
            profile.pdescs(),
            dict.fromkeys(profile.amplitudes(), density_unit(light)))
        others = self._geometry_pdescs | amplitudes \
            | (shape.pdescs() if shape is not None else {})
        motion_pdescs = motion.pdescs() if motion is not None else {}
        if clashes := sorted(set(motion_pdescs) & set(others)):
            raise ValueError(
                f"the parameters of the motion of a spheroid have the names "
                f"of others of it: {', '.join(clashes)}")
        own = others | motion_pdescs
        self._pdescs = own | light_pdescs(own, light)

    def profile(self) -> LightProfile:
        """Return its light profile."""
        return self._profile

    def shape(self) -> SpheroidShape | None:
        """Return its shape; none for a profile with its axis ratios."""
        return self._shape

    def motion(self) -> SpheroidMotion | None:
        """Return how its stars move (its kinematics), if they do."""
        return self._motion

    def opacity_traits(self) -> NodalTraits | None:
        """
        Return the coefficient traits of its line opacity, on its nodes
        (kind 'opt', see LineOpacity), if it has line opacity; none by
        default.
        """
        return None

    def opacity_lines(self) -> tuple[int, ...]:
        """
        Return the line of each trait of its line opacity (see
        opacity_traits): its index among the lines of its light.
        """
        return ()

    def rmax(self) -> float:
        """Return the radius (arcsec) beyond which it has no light."""
        return self._rmax

    def axis_ratio(self, params: ParamValues) -> float:
        """
        Return the axis ratio of its shape at the values of its parameters
        (1 for a sphere, or a profile with its own axis ratios).
        """
        shape = self._shape
        return params['q'] if shape is not None and not shape.spherical() \
            else 1.0

    def light_params(self) -> tuple[str, ...]:
        """
        Return the names of its parameters that the terms of its light
        read (see light_density): those of its profile and its shape.
        """
        shape = {} if self._shape is None else self._shape.pdescs()
        return (*self._profile.pdescs(), *shape)

    def light_density(self, params: ParamValues) -> SpheroidLight:
        """
        Return its light at the values of its parameters, as its motion
        takes it (see SpheroidLight): that of its profile, laid out in its
        shape.
        """
        return self._profile.light(params, self.axis_ratio(params))

    def surface_density(
            self, params: ParamValues, x: np.ndarray, y: np.ndarray
    ) -> np.ndarray:
        """
        Return its surface density (its projection on the sky, in the unit
        of its light, itself per area of the sky) at the values of its
        parameters, at the points (x, y) of the sky from its centre
        (arcsec, as xpos and ypos): that of its profile (see
        LightProfile.projected_density), as its images have it.
        """
        p = np.radians(params.get('posa', 0.0))
        major = -x * np.sin(p) + y * np.cos(p)
        minor = -x * np.cos(p) - y * np.sin(p)
        return self._profile.projected_density(
            params, self.axis_ratio(params), params.get('incl', 0.0),
            major, minor)

    def linear_params(self) -> dict[str, Additive | Orbits | str]:
        # (the amplitudes of the terms of its profile; its motion can take
        # its light, e.g. the density of the Jeans equations; and the
        # weights of the orbits of its stars, if they move on orbits whose
        # weights are solved)
        reason = self._profile.amplitudes_nonlinear()
        if self._motion is not None and self._motion.takes_light():
            reason = f"its {self._motion.kind()} kinematics take its light"
        params: dict[str, Additive | Orbits | str] = dict.fromkeys(
            self._profile.amplitudes(), reason or Additive())
        if self._motion is not None \
                and (weights := self._motion.orbit_weights()) is not None:
            params[weights] = Orbits()
        return params

    def profile_families(self) -> dict[str, tuple[float, float]]:
        return spheroid_families(self, False)

    def profiles(self, driver: Driver) -> SpheroidProfiles:
        return SpheroidProfiles(self)

    def needs_depth(self, view: View) -> bool:
        # (an image is its projection; in a spectral view, its velocities
        # change along the line of sight)
        return view.spectral

    def moves(self) -> bool:
        return self._motion is not None

    def frame_params(self) -> FrameParams:
        names = [
            name if name in self._geometry_pdescs else None
            for name in ('vsys', 'posa', 'incl')]
        return FrameParams('xpos', 'ypos', *names)

    def needs(
            self, links: ComponentLinks = ComponentLinks()
    ) -> tuple[Need, ...]:
        if self._motion is None:
            return ()
        return self._motion.needs(
            f"the {self._motion.kind()} kinematics of the spheroid "
            f"{self.name()!r}")

    def pdescs(self) -> dict[str, ParamDesc]:
        return self._pdescs

    def param_owners(self) -> dict[str, tuple[str | int, ...]]:
        # Its profile and its shape; those of its motion are its own (see
        # TraitSpheroid)
        owners = super().param_owners()
        parts = [(('profile',), self._profile.pdescs())]
        if self._shape is not None:
            parts.append((('shape',), self._shape.pdescs()))
        for option, pdescs in parts:
            owners.update(dict.fromkeys(pdescs, option))
        return owners

    def bounding_radius(self) -> float:
        """Return its rmax: the radius of its sphere (see Bounded)."""
        return self._rmax

    def extent_cut(self, params: ParamValues) -> tuple[str, float]:
        """
        Return its rmax, which sets its sphere, and the share of its light
        that it cuts at the values of its parameters (see Bounded).
        """
        return 'rmax', self._profile.cut(
            params, self.axis_ratio(params), self._rmax)

    def followed_density(self) -> FollowedDensity:
        """
        Return what the mass can follow of its density (see Followable): a
        spheroid, which has a height.
        """
        return FollowedDensity(SpheroidDensity, thick=True)

    def plan_stage(
            self,
            driver: Driver,
            sky_origin: tuple[float, float] | None,
            links: ComponentLinks,
            label: str
    ) -> SpheroidStage | None:
        # (it has a part when the mass follows it, or for its kinematics in
        # the gravity)
        if not links.followed and not self.needs(links):
            return None
        return SpheroidStage(self, mass_per_unit(self.light()))

    def plan(
            self,
            target: SceneTarget,
            emits: bool,
            opacity_ratios: np.ndarray | None,
            redshift: float
    ) -> NativeComponentPlan:
        driver, spectral, dtype = target.driver, target.spectral, target.dtype
        setup = light_setup(
            self.light(), target.view, spectral, emits,
            target.data_unit, redshift, self.opacity_lines())
        return NativeComponentPlan(
            driver,
            SpheroidPlan(
                self, driver, setup.nlines, dtype, setup.opacity_rows),
            setup, opacity_ratios)


class TraitSpheroid(Spheroid, abc.ABC):
    """
    A spheroid whose stars move as traits give, or do not move (without
    traits; e.g. a bulge seen only by images; see TraitsMotion): the base
    of the spheroids of lines (LineSpheroid), of a continuum
    (ContinuumSpheroid) and of dust (DustSpheroid). Its stars
    rotate around its axis, as velocity traits of the distance from the
    axis give, times height traits (cylinders, as the rotation of a boxy
    bulge), with a velocity ellipsoid aligned with spheres, as dispersion
    traits of the spherical radius give. Its traits take its nodes, radii
    on its midplane. Its stars take neither the mass of their galaxy nor
    its gravity. See Spheroid for the options it shares.

    Parameters
    ----------
    profile, rmax, shape, name :
        As those of Spheroid.
    vptraits : VPTrait or Sequence of VPTrait, optional
        The velocity polar traits (parameters 'vpt_*'), around the axis
        ('tan'). A spheroid with vptraits and dptraits moves.
    dptraits : DPTrait or Sequence of DPTrait, optional
        The velocity dispersion polar traits (parameters 'dpt_*'), of the
        spherical radius and the azimuth: isotropic, or each along a
        direction of the sphere ('rad' along the radius, 'tan' along the
        azimuth, 'ver' along the polar angle: the directions of the
        cylinder at the midplane).
    vhtraits : optional
        The velocity height traits, one for each velocity polar trait (of
        the factor one where none are given).
    rnodes, interp :
        As those of Spheroid: its velocity traits take its nodes along the
        distance from the axis, its dispersion traits along the spherical
        radius.
    rstep : float, optional
        The width of the rings its traits are evaluated on, at most half
        the smallest separation of its radii; by default that, or 1 if
        less.

    Raises
    ------
    ValueError
        As Spheroid, or if the traits are not valid (see
        parts.KinematicTraits) or a spheroid does not take one of them
        (see SPHEROID_TRAITS), or rstep is given without traits.
    """

    shape_name = 'spheroid'
    shape_title = 'Spheroid'

    config_titles = dict(rnodes='Nodes')
    config_start = dict(
        vptraits=dict(type='uniform', direction='tan'),
        dptraits=dict(type='uniform'))

    shape_parts = (
        ComponentPart('profile'), ComponentPart('shape'),
        ComponentPart('vptraits', 'vhtraits'), ComponentPart('dptraits'),
        ComponentPart('light'), ComponentPart('opacity'))

    def __init__(
            self,
            *,
            profile: LightProfile,
            rmax: RMax,
            light: Light | None = None,
            shape: SpheroidShape | None,
            vptraits: traits.VPTrait | Sequence[traits.VPTrait] | None = None,
            dptraits: traits.DPTrait | Sequence[traits.DPTrait] | None = None,
            vhtraits:
            traits.VHTrait | Sequence[traits.VHTrait | None] | None = None,
            rnodes: Nodes | RNodes | None,
            rstep: RStep | None = None,
            interp: Interp,
            opacity: Opacity | None = None,
            name: str | None
    ):
        # (the options are checked by the constructor of the subclass, which
        # passes those of its type by name: the others are those of other
        # spheroids, e.g. the kinematics of one that emits)
        kinematics = kinematic_traits(vptraits, dptraits, vhtraits, None)
        # (the nodes in the form they were given in, for its configuration)
        nodes = None if rnodes is None else as_nodes(rnodes)
        motion = None
        if kinematics is not None:
            motion = TraitsMotion(
                kinematics, float(rmax), nodes, rstep, interp)
        elif rstep is not None:
            raise ValueError(
                "rstep is the step of the traits of a spheroid: give it "
                "vptraits and dptraits")
        super().__init__(
            profile=profile, rmax=rmax, light=light, shape=shape,
            motion=motion, name=name, opacity=opacity, rnodes=nodes,
            interp=interp)
        self._kinematics = kinematics
        self._traits_motion = motion
        self._rstep = rstep
        # Its line opacity, if any: the coefficient traits of each line, on
        # the nodes of its traits (it emits lines, so it moves)
        opacity_traits, prefixes, lines, places = line_opacity_traits(
            opacity, light)
        self._opacity_traits = None
        self._opacity_lines = lines
        if opacity_traits:
            self._opacity_traits = motion.other_traits(
                'opt', opacity_traits, prefixes, line_opacity_unit(light),
                places)
            self._pdescs = self._pdescs | self._opacity_traits.pdescs()

    def opacity_traits(self) -> NodalTraits | None:
        return self._opacity_traits

    def opacity_lines(self) -> tuple[int, ...]:
        return self._opacity_lines

    def _motion_options(self) -> dict[str, Any]:
        if self._kinematics is None:
            return {}
        info = self._kinematics.dump()
        if self._rstep is not None:
            info.update(rstep=self._rstep)
        return info

    def param_owners(self) -> dict[str, tuple[str | int, ...]]:
        # (those of its traits, as those of a disk)
        owners = super().param_owners()
        if self._traits_motion is not None:
            owners.update(self._traits_motion.trait_owners())
        if self._opacity_traits is not None:
            owners.update(self._opacity_traits.owners())
        return owners

    def profile_families(self) -> dict[str, tuple[float, float]]:
        return spheroid_families(self, self._moving_traits() is not None)

    def profiles(self, driver: Driver) -> SpheroidProfiles:
        if (motion := self._moving_traits()) is None:
            return super().profiles(driver)
        return TraitSpheroidProfiles(
            self, motion, TraitSpheroidPlan(self, motion, driver, np.float64))

    def _moving_traits(self) -> TraitsMotion | None:
        """
        Return the motion of its traits, if they move it (it has velocity
        or dispersion traits).
        """
        motion = self._traits_motion
        moves = motion is not None \
            and bool(motion.traits('vpt') or motion.traits('dpt'))
        return motion if moves else None


# The alignments of the velocity ellipsoid of a JeansSpheroid
JEANS_ALIGNMENTS = ('spherical', 'cylindrical')
JeansAlignment: TypeAlias = Annotated[
    Literal[JEANS_ALIGNMENTS],
    Choices(spherical='Spheres', cylindrical='Cylinders')]


class JeansSpheroid(Spheroid, abc.ABC):
    """
    A spheroid whose stars are in a steady state in the gravity of its
    galaxy (the base of the Jeans spheroids of lines, LineJeansSpheroid,
    e.g. planetary nebulae, and of a continuum, ContinuumJeansSpheroid),
    by the Jeans equations, of their velocity ellipsoid aligned
    with spheres (see SphericalJeans: JAM 9, Cappellari 2026; of its
    anisotropy, any beta(r, theta), and the parameters gamma and kappa of
    its rotation) or with cylinders (see CylindricalJeans: JAM_cyl,
    Cappellari 2008; of the parameters beta_z, its anisotropy, and kappa).
    See Spheroid for the other options.

    Parameters
    ----------
    profile, rmax, shape, rnodes, interp, name :
        As those of Spheroid.
    alignment : str, optional
        What its velocity ellipsoid is aligned with: 'spherical' (the
        default) or 'cylindrical'.
    anisotropy : JeansAnisotropy, optional
        Its anisotropy beta(r, theta) = 1 - sigma_theta^2 / sigma_r^2, of
        a velocity ellipsoid aligned with spheres (see AnisotropyFormula):
        isotropic (0) by default.

    Raises
    ------
    ValueError
        As Spheroid, or if an anisotropy is given with cylinders, or its
        parameters have the names of others of the spheroid.
    """

    shape_name = 'jeans_spheroid'
    shape_title = 'Jeans spheroid'

    config_titles = dict(alignment='Alignment', anisotropy='Anisotropy')

    shape_parts = Spheroid.shape_parts + (ComponentPart('anisotropy'),)

    def __init__(
            self,
            *,
            profile: LightProfile,
            rmax: RMax,
            light: Light,
            shape: SpheroidShape | None,
            alignment: JeansAlignment,
            anisotropy: JeansAnisotropy | None,
            rnodes: Nodes | RNodes | None,
            interp: Interp,
            name: str | None
    ):
        # (the options are checked by the constructor of the subclass)
        if alignment == 'spherical':
            motion = SphericalJeans(float(rmax), anisotropy)
        elif anisotropy is not None:
            raise ValueError(
                "anisotropy is that of a velocity ellipsoid aligned with "
                "spheres; on cylinders, it is the parameter beta_z")
        else:
            motion = CylindricalJeans(float(rmax))
        super().__init__(
            profile=profile, rmax=rmax, light=light, shape=shape,
            motion=motion, name=name,
            rnodes=None if rnodes is None else as_nodes(rnodes),
            interp=interp)
        self._alignment = alignment
        self._anisotropy = anisotropy

    def _motion_options(self) -> dict[str, Any]:
        info: dict[str, Any] = dict(alignment=self._alignment)
        if self._anisotropy is not None:
            info.update(
                anisotropy=jeans_anisotropy_parser.dump(self._anisotropy))
        return info

    def param_owners(self) -> dict[str, tuple[str | int, ...]]:
        owners = super().param_owners()
        if self._anisotropy is not None:
            owners.update(dict.fromkeys(
                self._anisotropy.pdescs(), ('anisotropy',)))
        return owners

    def profile_families(self) -> dict[str, tuple[float, float]]:
        return spheroid_families(self, True)

    def profiles(self, driver: Driver) -> SpheroidProfiles:
        return JeansSpheroidProfiles(self)


# The number of the orbits of an OrbitSpheroid, and how long each is
# integrated (in periods of the circular orbit of its energy)
Norbits: TypeAlias = Annotated[int, Gt(0)]
Turns: TypeAlias = Annotated[FiniteFloat, Gt(0)]


class OrbitSpheroid(Spheroid, abc.ABC):
    """
    A spheroid whose stars are in a steady state in the gravity of its
    galaxy (the base of ContinuumOrbitSpheroid), as a superposition of
    orbits (Schwarzschild 1979; see
    SchwarzschildMotion), whose weights (the parameter 'weights') an
    objective solves. See Spheroid for the options it shares.

    Parameters
    ----------
    profile, rmax, shape, rnodes, interp, name :
        As those of Spheroid.
    norbits : int, optional
        The number of the orbits (each with its twin).
    turns : float, optional
        How long each orbit is integrated, in periods of the circular
        orbit of its energy.
    seed : int, optional
        The seed of the random numbers of the starts.

    Raises
    ------
    ValueError
        As Spheroid, or if norbits is not a positive integer, turns not a
        positive number, or seed not a non-negative integer.
    """

    shape_name = 'orbit_spheroid'
    shape_title = 'Orbit spheroid'

    config_titles = dict(norbits='Orbits', turns='Turns', seed='Seed')

    def __init__(
            self,
            *,
            profile: LightProfile,
            rmax: RMax,
            light: Light,
            shape: SpheroidShape | None,
            norbits: Norbits,
            turns: Turns,
            seed: Seed,
            rnodes: Nodes | RNodes | None,
            interp: Interp,
            name: str | None
    ):
        # (the options are checked by the constructor of the subclass)
        motion = SchwarzschildMotion(norbits, float(turns), seed, float(rmax))
        super().__init__(
            profile=profile, rmax=rmax, light=light, shape=shape,
            motion=motion, name=name,
            rnodes=None if rnodes is None else as_nodes(rnodes),
            interp=interp)
        self._orbits = motion

    def _motion_options(self) -> dict[str, Any]:
        orbits = self._orbits
        return dict(
            norbits=orbits.norbits(), turns=orbits.turns(),
            seed=orbits.seed())


class LineSpheroid(SelfAbsorbingRole, TraitSpheroid):
    """
    A spheroid that emits lines, and can absorb them (e.g. a halo of gas,
    of HI; the coefficients of its self-absorption are traits of the
    spherical radius and the azimuth on its nodes, as its dispersion
    traits). It moves as its velocity and dispersion traits give, as a
    spectral axis and its self-absorption need; still, images see it.

    See TraitSpheroid and SelfAbsorbingRole.
    """

    @staticmethod
    def type() -> str:
        return 'line_spheroid'

    @staticmethod
    def type_title() -> str:
        return 'Spheroid of lines'

    def __init__(
            self,
            profile: LightProfile,
            rmax: RMax,
            shape: SpheroidShape | None = None,
            vptraits: traits.VPTrait | Sequence[traits.VPTrait] | None = None,
            dptraits: traits.DPTrait | Sequence[traits.DPTrait] | None = None,
            vhtraits:
            traits.VHTrait | Sequence[traits.VHTrait | None] | None = None,
            lines: str | Line | Sequence[str | Line] | None = None,
            unit: str | astropy.units.UnitBase | None = None,
            self_absorption: LineOpacity | None = None,
            rnodes: Nodes | RNodes | None = None,
            rstep: RStep | None = None,
            interp: Interp = 'linear',
            name: str | None = None
    ):
        check_options(LineSpheroid.__init__, locals())
        self.check_absorption(
            self_absorption is not None, vptraits is not None)
        super().__init__(
            profile=profile, rmax=rmax, light=self.make_light(lines, unit),
            shape=shape, vptraits=vptraits, dptraits=dptraits,
            vhtraits=vhtraits, rnodes=rnodes, rstep=rstep, interp=interp,
            opacity=self_absorption, name=name)


class ContinuumSpheroid(ContinuumRole, TraitSpheroid):
    """
    A spheroid that emits a continuum (e.g. a bulge of stars, seen in a
    band). Still, or moving as its velocity and dispersion traits give.

    See TraitSpheroid and ContinuumRole.
    """

    @staticmethod
    def type() -> str:
        return 'continuum_spheroid'

    @staticmethod
    def type_title() -> str:
        return 'Spheroid of continuum'

    def __init__(
            self,
            profile: LightProfile,
            rmax: RMax,
            shape: SpheroidShape | None = None,
            vptraits: traits.VPTrait | Sequence[traits.VPTrait] | None = None,
            dptraits: traits.DPTrait | Sequence[traits.DPTrait] | None = None,
            vhtraits:
            traits.VHTrait | Sequence[traits.VHTrait | None] | None = None,
            bands: str | Band | Sequence[str | Band] | None = None,
            unit: str | astropy.units.UnitBase | None = None,
            rnodes: Nodes | RNodes | None = None,
            rstep: RStep | None = None,
            interp: Interp = 'linear',
            name: str | None = None
    ):
        check_options(ContinuumSpheroid.__init__, locals())
        super().__init__(
            profile=profile, rmax=rmax, light=self.make_light(bands, unit),
            shape=shape, vptraits=vptraits, dptraits=dptraits,
            vhtraits=vhtraits, rnodes=rnodes, rstep=rstep, interp=interp,
            name=name)


class DustSpheroid(DustRole, TraitSpheroid):
    """
    A spheroid of dust (e.g. a dusty halo): its profile is that of the
    optical depth at V, which dims the light behind it and within it.

    See TraitSpheroid and DustRole.
    """

    @staticmethod
    def type() -> str:
        return 'dust_spheroid'

    @staticmethod
    def type_title() -> str:
        return 'Spheroid of dust'

    def __init__(
            self,
            profile: LightProfile,
            rmax: RMax,
            shape: SpheroidShape | None = None,
            law: ExtinctionLaw | None = None,
            rnodes: Nodes | RNodes | None = None,
            interp: Interp = 'linear',
            name: str | None = None
    ):
        check_options(DustSpheroid.__init__, locals())
        super().__init__(
            profile=profile, rmax=rmax, shape=shape, rnodes=rnodes,
            interp=interp, opacity=self.make_opacity(law), name=name)


class LineJeansSpheroid(LineRole, JeansSpheroid):
    """
    A spheroid that emits lines and moves in the gravity of its galaxy by
    the Jeans equations (e.g. the planetary nebulae of its stars).

    See JeansSpheroid and LineRole.
    """

    @staticmethod
    def type() -> str:
        return 'line_jeans_spheroid'

    @staticmethod
    def type_title() -> str:
        return 'Jeans spheroid of lines'

    def __init__(
            self,
            profile: LightProfile,
            rmax: RMax,
            shape: SpheroidShape | None = None,
            alignment: JeansAlignment = 'spherical',
            anisotropy: JeansAnisotropy | None = None,
            lines: str | Line | Sequence[str | Line] | None = None,
            unit: str | astropy.units.UnitBase | None = None,
            rnodes: Nodes | RNodes | None = None,
            interp: Interp = 'linear',
            name: str | None = None
    ):
        check_options(LineJeansSpheroid.__init__, locals())
        super().__init__(
            profile=profile, rmax=rmax, light=self.make_light(lines, unit),
            shape=shape, alignment=alignment, anisotropy=anisotropy,
            rnodes=rnodes, interp=interp, name=name)


class ContinuumJeansSpheroid(ContinuumRole, JeansSpheroid):
    """
    A spheroid of stars, seen in a continuum, that move in the gravity of
    its galaxy by the Jeans equations.

    See JeansSpheroid and ContinuumRole.
    """

    @staticmethod
    def type() -> str:
        return 'continuum_jeans_spheroid'

    @staticmethod
    def type_title() -> str:
        return 'Jeans spheroid of continuum'

    def __init__(
            self,
            profile: LightProfile,
            rmax: RMax,
            shape: SpheroidShape | None = None,
            alignment: JeansAlignment = 'spherical',
            anisotropy: JeansAnisotropy | None = None,
            bands: str | Band | Sequence[str | Band] | None = None,
            unit: str | astropy.units.UnitBase | None = None,
            rnodes: Nodes | RNodes | None = None,
            interp: Interp = 'linear',
            name: str | None = None
    ):
        check_options(ContinuumJeansSpheroid.__init__, locals())
        super().__init__(
            profile=profile, rmax=rmax, light=self.make_light(bands, unit),
            shape=shape, alignment=alignment, anisotropy=anisotropy,
            rnodes=rnodes, interp=interp, name=name)


class ContinuumOrbitSpheroid(ContinuumRole, OrbitSpheroid):
    """
    A spheroid of stars, seen in a continuum, on orbits in the gravity of
    its galaxy (Schwarzschild), whose weights a fit solves; its orbits are
    recorded with the velocities of its continuum (the tracer losvd).

    See OrbitSpheroid and ContinuumRole.
    """

    @staticmethod
    def type() -> str:
        return 'continuum_orbit_spheroid'

    @staticmethod
    def type_title() -> str:
        return 'Orbit spheroid of continuum'

    def __init__(
            self,
            profile: LightProfile,
            rmax: RMax,
            shape: SpheroidShape | None = None,
            norbits: Norbits = 3000,
            turns: Turns = 100,
            seed: Seed = 0,
            bands: str | Band | Sequence[str | Band] | None = None,
            unit: str | astropy.units.UnitBase | None = None,
            rnodes: Nodes | RNodes | None = None,
            interp: Interp = 'linear',
            name: str | None = None
    ):
        check_options(ContinuumOrbitSpheroid.__init__, locals())
        super().__init__(
            profile=profile, rmax=rmax, light=self.make_light(bands, unit),
            shape=shape, norbits=norbits, turns=turns, seed=seed,
            rnodes=rnodes, interp=interp, name=name)


class SpheroidPlan(NativePlan):
    """
    The evaluation of a Spheroid on a driver and dtype: its native
    description, and the values of its geometric parameters, of the terms
    of its profile and their function (and table or pieces, if any), and
    of the motion of its kinematics, if any (see SpheroidMotion), in one
    buffer (see ParamBuffer), written at each evaluation: those of its
    density on a grid with a depth axis, and those of its projection on a
    grid without one.
    """

    def __init__(
            self, spheroid: Spheroid, driver: Driver, nlines: int,
            dtype: np.dtype, opacity_rows: Sequence[int] | None = None
    ):
        """
        nlines is the number of the lines it adds to spectral cubes (0
        without them; see the native GridArgs::lines), and opacity_rows
        the row of the line of each trait of its line opacity, if any,
        among them (-1 for a line it does not evaluate; see LightSetup).
        """
        # The groups of the buffer: those of the density, those of the
        # motion, if any, those of its line opacity, if any, and the lines
        profile = spheroid.profile()
        motion = spheroid.motion()
        opacity = spheroid.opacity_traits()
        density = dict.fromkeys(GEOMETRY_PDESCS, 1) \
            | dict(terms=3 * profile.nterms(), function=2)
        if ntable := profile.ntable():
            density |= dict(table=ntable, table_range=3)
        if npieces := profile.npieces():
            density |= dict(pieces=6 * npieces)
        sizes = density | (motion.sizes() if motion is not None else {}) \
            | (opacity.sizes() if opacity is not None else {}) \
            | dict(lines=3 * nlines)
        buffer = ParamBuffer(driver, dtype, sizes)
        line_opacity = {}
        if opacity is not None:
            if opacity_rows is None:
                opacity_rows = [-1] * len(opacity.traits('opt'))
            line_opacity = native_traits(driver, dtype, opacity, buffer) \
                | dict(opt_rows=driver.mem_copy_h2d(
                    np.array(opacity_rows, np.int32)))
        self._native_spheroid = driver.native_class('Spheroid', dtype)(
            **{name: buffer.device(name) for name in density},
            rmax=spheroid.rmax(),
            **(motion.native(driver, dtype, buffer)
               if motion is not None else {}),
            **line_opacity)
        self._nlines = nlines
        self._lines_h = buffer.host('lines').reshape(nlines, 3)
        self._lines_d = buffer.device('lines').reshape(nlines, 3) \
            if nlines else None
        self._spheroid = spheroid
        self._driver = driver
        self._dtype = dtype
        self._buffer = buffer
        self._backend = driver.native_class('GModel', dtype)()

    def evaluate(
            self,
            params: ParamValues,
            grid: NativeGrid,
            outputs: dict[str, DeviceArray | None],
            out_extra: dict[str, Any] | None,
            density_key: str,
            lines: np.ndarray | None = None,
            rdata_scale: float = 1.0,
            image_scale: float = 1.0,
            state: ComponentState | None = None
    ) -> None:
        # (without a depth axis, the z axis of the grid has size 1 and step
        # 0, see NativeGrid)
        projected = grid['spat_step'][2] == 0
        self._write_params(params, projected, lines, state)
        moves = self._spheroid.moves()
        evaluate_native(
            lambda kwargs: self._backend.smspheroid_evaluate(
                self._native_spheroid, projected=projected, **kwargs),
            self._driver, self._dtype, grid, outputs, out_extra,
            density_key, self._lines_d, rdata_scale, image_scale,
            velocity=moves, dispersion=moves)

    def fields_layout(self) -> FieldsLayout:
        # (a spheroid fills the voxels with j, v, s and its line opacity: a
        # field of each line it evaluates)
        nk = self._nlines if self._spheroid.opacity_traits() is not None \
            else 0
        return FieldsLayout(layer=False, nslots=3 + nk, line_opacity=nk > 0)

    def _write_params(
            self,
            params: ParamValues,
            projected: bool,
            lines: np.ndarray | None,
            state: ComponentState | None
    ) -> None:
        """
        Write the parameter values into the host memory: the geometry (a
        sphere without kinematics has posa and incl 0), the terms of the
        profile, or of its projection, their function and table (or its
        pieces), the values
        of the lines, if given, and those of the motion of its kinematics,
        if any (with its state), and copy them to the device at once.
        """
        buffer = self._buffer
        spheroid = self._spheroid
        for name in GEOMETRY_PDESCS:
            buffer.host(name)[:] = params.get(name, 0.0)
        q = spheroid.axis_ratio(params)
        profile = spheroid.profile()
        terms = profile.projected_terms(params, q, params.get('incl', 0.0)) \
            if projected else profile.terms(params, q)
        buffer.host('terms')[:] = terms.ravel()
        buffer.host('function')[:] = profile.function(params)
        if profile.ntable():
            table, table_range = profile.table(params)
            buffer.host('table')[:] = table
            buffer.host('table_range')[:] = table_range
        if profile.npieces():
            buffer.host('pieces')[:] = profile.pieces(params)
        if lines is not None:
            self._lines_h[:] = lines
        if (motion := spheroid.motion()) is not None:
            motion.write(buffer, params, state)
        if (opacity := spheroid.opacity_traits()) is not None:
            opacity.fill(buffer, dict(params))
        buffer.copy_to_device()


class TraitSpheroidPlan(SpheroidPlan):
    """
    The evaluation of a TraitSpheroid whose stars move as its traits give
    (see TraitsMotion), on a driver and dtype, which also evaluates its
    traits at points, as it is evaluated (see profiles.TraitsPlan), but
    adds no lines to spectral cubes.
    """

    def __init__(
            self, spheroid: TraitSpheroid, motion: TraitsMotion,
            driver: Driver, dtype: np.dtype
    ):
        super().__init__(spheroid, driver, 0, dtype)
        self._motion = motion

    def evaluate_polar_traits(
            self,
            params: ParamValues,
            kind: str,
            r: npt.ArrayLike,
            theta: npt.ArrayLike
    ) -> np.ndarray:
        """
        Evaluate each polar trait of one kind ('vpt' or 'dpt') of the
        spheroid at points of its midplane, as it is evaluated: r the
        distance (arcsec) from its axis, and theta the azimuth (degrees);
        the velocity traits give their speeds, each along its direction. A
        row for each trait, of the shape of the points (see
        profiles.TraitsPlan).
        """
        r, theta = np.broadcast_arrays(r, theta)
        return self._evaluate_traits(
            self._backend.spheroid_ptraits_evaluate, params, kind,
            dict(r=r, theta=theta))

    def evaluate_height_traits(
            self,
            params: ParamValues,
            kind: str,
            r: npt.ArrayLike,
            z: npt.ArrayLike
    ) -> np.ndarray:
        """
        Evaluate each height trait of one kind ('vht' or 'dht') of the
        spheroid at its points of the distance r from its axis and the
        height z along it (arcsec), as it is evaluated. A row for each
        trait, of the shape of the points.
        """
        r, z = np.broadcast_arrays(r, z)
        return self._evaluate_traits(
            self._backend.spheroid_htraits_evaluate, params, kind,
            dict(r=r, z=z))

    def _evaluate_traits(
            self,
            function: Callable[..., None],
            params: ParamValues,
            kind: str,
            points: dict[str, np.ndarray]
    ) -> np.ndarray:
        """
        Evaluate the traits of one kind with a native function of traits
        at points (see _nodal.evaluate_native_traits), of the values of
        the parameters of the spheroid.
        """
        # (an unknown kind has no rows: the native function says so)
        ntraits = len(self._motion.traits(kind)) \
            if kind in TRAIT_KINDS else 0
        self._write_params(params, False, None, None)
        return evaluate_native_traits(
            self._driver, self._dtype, function, self._native_spheroid,
            ntraits, points, kind=kind)
