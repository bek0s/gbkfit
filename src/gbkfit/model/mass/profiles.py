"""
Spherical densities (SphericalDensity), which the shapes of spheroids
lay out (see shapes), and the profiles of spheroids
(see spheroids.MassSpheroid), which give one at the values of their
parameters; the profiles of halos are in halos.
"""

import abc
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.special

from gbkfit.config import InputError, TypedSerializable, check_options
from gbkfit.constants import G
from gbkfit.math.curves import Curve, Sersic
from gbkfit.math.interpolation import Interp
from gbkfit.params import ModelEvaluationError, ParamDesc, ParamValues
from gbkfit.params.pdescs import ParamScalarDesc, ParamVectorDesc
from . import spherical
from .spherical import DensityTable, NodewiseSigma, ProfileTables
from .base import Nodes


__all__ = [
    'ProfileNodewise',
    'ProfileSersic',
    'SpheroidProfile'
]


class SphericalDensity(abc.ABC):
    """
    A spherical density at the values of its parameters: its density
    (Msun/kpc^3), its mass within spheres (Msun), its potential
    ((km/s)^2) at the spherical radii r (kpc), and its projected density
    (Msun/kpc^2) at the radii R (kpc). The profiles of spheroids
    (see SpheroidProfile.at) and of halos (see halos.HaloProfile.at)
    give one, which a shape lays out (see shapes).
    """

    @abc.abstractmethod
    def density(self, r: npt.ArrayLike) -> np.ndarray:
        """Return its density at the spherical radii r."""

    @abc.abstractmethod
    def enclosed_mass(self, r: npt.ArrayLike) -> np.ndarray:
        """Return its mass within the spherical radii r."""

    def potential(self, r: npt.ArrayLike) -> np.ndarray:
        """
        Return its potential at the spherical radii r: 0 at infinity, or
        at the centre if it is infinite at infinity
        (see zero_at_infinity); here by quadrature
        (see spherical.spherical_potential).

        Raises
        ------
        ModelEvaluationError
            If it is infinite at every radius.
        """
        return spherical.spherical_potential(
            self.density, self.enclosed_mass, np.asarray(r, dtype=float),
            self.zero_at_infinity())

    def zero_at_infinity(self) -> bool:
        """
        Check whether its potential is 0 at infinity (here), or at the
        centre (of a mass that grows so fast that its potential at
        infinity is infinite: e.g. the pseudo-isothermal halo).
        """
        return True

    def surface_density(self, R: npt.ArrayLike) -> np.ndarray:
        """
        Return its projected density at the radii R: here, the Abel
        integral of its density (see spherical.abel_projection).
        """
        return spherical.abel_projection(
            self.density, np.asarray(R, dtype=float))

    def knots(self) -> np.ndarray:
        """
        Return the radii (kpc) where its density bends (e.g. its nodes),
        at which quadratures split their panels; none here.
        """
        return np.empty(0)

    def density_table(self) -> DensityTable | None:
        """
        Return its density as a table, if it is one (a density with
        knots is not), which native code integrates faster than Python
        its density; here, it is not.
        """
        return None

    def linear_knots(self) -> np.ndarray | None:
        """
        Return the radii (kpc) between which its projected density is
        linear, if it is (see sky.LinearBetweenKnots); here, it is not.
        """
        return None


class SpheroidProfile(TypedSerializable, abc.ABC):
    """
    The profile of a spheroid: a spherical density of the values of its
    parameters (see at).
    """

    def dump(self) -> dict[str, Any]:
        return dict(type=self.type())

    @abc.abstractmethod
    def pdescs(self) -> dict[str, ParamDesc]:
        """Return its parameters, by name."""

    @abc.abstractmethod
    def at(self, params: ParamValues) -> SphericalDensity:
        """
        Return its density at the values of its parameters.

        Raises
        ------
        ModelEvaluationError
            If the values give no density.
        """


class ProfileSersic(SpheroidProfile):
    """
    The spherical deprojection of a Sersic profile (e.g. of a bulge).
    Its total mass is 10^log_m (Msun), its effective radius re (kpc;
    within which half of the projected mass is) and its index n: the
    surface density S_e exp(-b ((R / re)^(1/n) - 1)), with b(n) exact.
    The density, enclosed mass and potential are computed numerically
    (see spherical.curve_sphere), for n in [0.3, 12].
    """

    @staticmethod
    def type() -> str:
        return 'sersic'

    @staticmethod
    def type_title() -> str:
        return 'Sersic'

    def pdescs(self) -> dict[str, ParamDesc]:
        return dict(
            log_m=ParamScalarDesc(
                title='Log mass', desc="log10 of the mass",
                unit='dex(solMass)', default=10),
            re=ParamScalarDesc(
                title='Effective radius', desc="the effective radius",
                min=0, min_exclusive=True, unit='kpc', default=3),
            n=ParamScalarDesc(
                title='Sersic index', desc="the Sersic index", min=0.3,
                max=12, unit='', default=4))

    def at(self, params: ParamValues) -> SphericalDensity:
        return _CurveDensity(
            10 ** params['log_m'], params['re'], Sersic(float(params['n'])))


class ProfileCurve(SpheroidProfile):
    """
    The spherical deprojection of a curve (see math.curves.Curve), of
    the total mass 10^log_m (Msun) and the scale s (kpc), the unit of
    the radius of the curve: what a mass that follows the light of a
    spheroid is (see spheroids.TracedSpheroid). Not a profile of
    configurations, nor public.
    """

    @staticmethod
    def type() -> str:
        return 'curve'

    @staticmethod
    def type_title() -> str:
        return 'Curve'

    def __init__(self, curve: Curve):
        self._curve = curve

    def pdescs(self) -> dict[str, ParamDesc]:
        return dict(
            log_m=ParamScalarDesc(
                title='Log mass', desc="log10 of the mass",
                unit='dex(solMass)', default=10),
            s=ParamScalarDesc(
                title='Scale', desc="the unit of the radius of the curve",
                min=0, min_exclusive=True, unit='kpc', default=1))

    def at(self, params: ParamValues) -> SphericalDensity:
        return _CurveDensity(10 ** params['log_m'], params['s'], self._curve)


class _CurveDensity(SphericalDensity):
    """
    The density of the spherical deprojection of a curve, of the mass
    (Msun) and the scale (kpc), the unit of the radius of the curve.
    """

    def __init__(self, mass: float, scale: float, curve: Curve):
        self._mass = mass
        self._scale = scale
        self._curve = curve
        self._sphere = spherical.curve_sphere(curve)

    def density(self, r: npt.ArrayLike) -> np.ndarray:
        return self._mass / self._scale ** 3 * self._sphere.density(
            np.asarray(r, dtype=float) / self._scale)

    def density_table(self) -> DensityTable | None:
        return self._sphere.density_table(self._mass, self._scale) \
            if isinstance(self._sphere, ProfileTables) else None

    def enclosed_mass(self, r: npt.ArrayLike) -> np.ndarray:
        return self._mass * self._sphere.mass(
            np.asarray(r, dtype=float) / self._scale)

    def potential(self, r: npt.ArrayLike) -> np.ndarray:
        return G * self._mass / self._scale * self._sphere.potential(
            np.asarray(r, dtype=float) / self._scale)

    def surface_density(self, R: npt.ArrayLike) -> np.ndarray:
        return self._mass / (self._scale ** 2 * self._curve.flux()) * np.exp(
            self._curve.log_value(np.asarray(R, dtype=float) / self._scale))

    def knots(self) -> np.ndarray:
        end = self._curve.end()
        return super().knots() if end is None             else np.array([end * self._scale])


class ProfileGauss(SpheroidProfile):
    """
    A spherical Gaussian of total mass 10^log_m (Msun) and dispersion
    sigma (kpc): the density M / ((2 pi)^(3/2) sigma^3) exp(-r^2 / (2
    sigma^2)), its enclosed mass M (erf(x / sqrt(2)) - sqrt(2 / pi) x
    exp(-x^2 / 2)) and its potential -G M erf(x / sqrt(2)) / r (x = r /
    sigma), exactly: a Gaussian of a multi-Gaussian expansion that a
    mass follows (see spheroids.TracedSpheroid). Not a profile of
    configurations, nor public.
    """

    @staticmethod
    def type() -> str:
        return 'gauss'

    @staticmethod
    def type_title() -> str:
        return 'Gaussian'

    def pdescs(self) -> dict[str, ParamDesc]:
        return dict(
            log_m=ParamScalarDesc(
                title='Log mass', desc="log10 of the mass",
                unit='dex(solMass)', default=9),
            sigma=ParamScalarDesc(
                title='Dispersion', desc="the dispersion",
                min=0, min_exclusive=True, unit='kpc', default=1))

    def at(self, params: ParamValues) -> SphericalDensity:
        return _GaussDensity(10 ** params['log_m'], params['sigma'])


class _GaussDensity(SphericalDensity):
    """
    The density of a spherical Gaussian of the mass (Msun) and the
    dispersion sigma (kpc; see ProfileGauss).
    """

    def __init__(self, mass: float, sigma: float):
        self._mass = mass
        self._sigma = sigma

    def density(self, r: npt.ArrayLike) -> np.ndarray:
        sigma = self._sigma
        return self._mass / ((2 * np.pi) ** 1.5 * sigma ** 3) * np.exp(
            -np.asarray(r, dtype=float) ** 2 / (2 * sigma ** 2))

    def enclosed_mass(self, r: npt.ArrayLike) -> np.ndarray:
        x = np.asarray(r, dtype=float) / self._sigma
        return self._mass * (scipy.special.erf(x / np.sqrt(2))
                             - np.sqrt(2 / np.pi) * x * np.exp(-x ** 2 / 2))

    def potential(self, r: npt.ArrayLike) -> np.ndarray:
        # At r = 0, its limit -G M sqrt(2 / pi) / sigma
        sigma = self._sigma
        r = np.asarray(r, dtype=float)
        inner = np.divide(
            scipy.special.erf(r / (np.sqrt(2) * sigma)), r,
            out=np.full_like(r, np.sqrt(2 / np.pi) / sigma), where=r > 0)
        return -G * self._mass * inner

    def surface_density(self, R: npt.ArrayLike) -> np.ndarray:
        sigma = self._sigma
        return self._mass / (2 * np.pi * sigma ** 2) * np.exp(
            -np.asarray(R, dtype=float) ** 2 / (2 * sigma ** 2))


class ProfileNodewise(SpheroidProfile):
    """
    The spherical deprojection of a projected density given at radial
    nodes. It is as the surface density of a nodewise disk
    (see surfaces.SurfaceNodewise): 10^log_sigma (Msun/kpc^2) at each
    node (kpc) but the last, where it is 0, interpolated in between
    (linear by default; see interp), and 0 beyond; e.g. the surface
    density of a bulge, measured (times a mass-to-light ratio) or free.
    Of any shape, it keeps that projection face-on
    (see shapes.ShapeFlattened).

    Its density, enclosed mass and potential are exact for that profile:
    the Abel deprojection of the projected density, a polynomial on each
    segment of the nodes, in closed form on each
    (see spherical.NodewiseSigma); a logarithmic cusp at the centre,
    where the projected density falls. A projected density that rises
    outward (too steeply for its falls beyond) has a negative density
    and mass, of no model: an error (ModelEvaluationError).

    Parameters
    ----------
    nodes : Sequence of float
        The radii (kpc) of its nodes: at least two, from 0, increasing
        (a projected density with a hole at the centre would need a
        negative density).
    interp : str, optional
        How the projected density is interpolated between the nodes:
        'linear' (the default), 'akima' or 'pchip' (a cubic on each
        segment).

    Raises
    ------
    ValueError
        If the nodes are not valid.
    """

    config_titles = dict(nodes='Nodes', interp='Interpolation')
    config_start = dict(nodes=[0, 1, 2, 5])

    @staticmethod
    def type() -> str:
        return 'nodewise'

    @staticmethod
    def type_title() -> str:
        return 'Nodewise'

    def dump(self) -> dict[str, Any]:
        return super().dump() | dict(
            nodes=self._nodes.tolist(), interp=self._interp)

    def __init__(
            self,
            nodes: Nodes,
            interp: Interp = 'linear'
    ):
        check_options(ProfileNodewise.__init__, locals())
        nodes = np.asarray(nodes, dtype=float)
        if nodes[0] != 0 or np.any(np.diff(nodes) <= 0):
            raise InputError(
                f"the radii must be from 0, increasing; they are "
                f"{nodes.tolist()}", ['nodes'])
        self._nodes = nodes
        self._interp = interp

    def nodes(self) -> np.ndarray:
        """Return the radii (kpc) of its nodes."""
        return self._nodes

    def interp(self) -> str:
        """Return the interpolation between its nodes."""
        return self._interp

    def pdescs(self) -> dict[str, ParamDesc]:
        return dict(log_sigma=ParamVectorDesc(
            len(self._nodes) - 1, title='Log projected density',
            desc="log10 of the projected density at each node but the "
                 "last", unit='dex(solMass / kpc2)', default=7))

    def at(self, params: ParamValues) -> SphericalDensity:
        log_sigma = np.asarray(params['log_sigma'], dtype=float)
        return _NodewiseDensity(
            NodewiseSigma(
                self._nodes, np.append(10 ** log_sigma, 0), self._interp),
            log_sigma, self._interp == 'linear')


class _NodewiseDensity(SphericalDensity):
    """
    The density of a nodewise profile of its projected density
    (see ProfileNodewise), of the values log_sigma of its parameter (for
    its errors), linear between its nodes or not.
    """

    def __init__(
            self, sigma: NodewiseSigma, log_sigma: np.ndarray, linear: bool
    ):
        self._sigma = sigma
        self._log_sigma = log_sigma
        self._linear = linear

    def density(self, r: npt.ArrayLike) -> np.ndarray:
        return _non_negative(
            self._sigma.density(r), 'density', self._log_sigma)

    def enclosed_mass(self, r: npt.ArrayLike) -> np.ndarray:
        return _non_negative(
            self._sigma.enclosed(r), 'enclosed mass', self._log_sigma)

    def potential(self, r: npt.ArrayLike) -> np.ndarray:
        # -G (M(<r) / r + 4 pi int_r^inf rho s ds)
        r = np.asarray(r, dtype=float)
        mass = self.enclosed_mass(r)
        outer = self._sigma.outer_potential(r)
        inner = np.divide(mass, r, out=np.zeros_like(r), where=r > 0)
        return -G * (inner + outer)

    def surface_density(self, R: npt.ArrayLike) -> np.ndarray:
        return self._sigma.surface_density(R)

    def knots(self) -> np.ndarray:
        return self._sigma.nodes()

    def linear_knots(self) -> np.ndarray | None:
        # Its projected density is linear between its nodes when it is
        # interpolated linearly: see sky.LinearBetweenKnots
        return self._sigma.nodes() if self._linear else None


def _non_negative(
        values: np.ndarray, what: str, log_sigma: np.ndarray
) -> np.ndarray:
    """
    Return values of what (the density or the enclosed mass) of a
    nodewise profile of the values log_sigma, checked: negative where
    its projected density rises outward (only there: on falling
    segments, each term is not negative).

    Raises
    ------
    ModelEvaluationError
        If one is negative.
    """
    # An error, not a negative mass, which the model would take
    # silently: audit 2026-10-31 #8, #30c
    if np.any(values < 0):
        raise ModelEvaluationError(
            f"the nodewise profile has a negative {what}: its projected "
            f"density (log_sigma {np.round(log_sigma, 3).tolist()}) rises "
            f"outward too steeply")
    return values
