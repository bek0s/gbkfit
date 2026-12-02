"""
The profiles of spheroids (see spheroids.MassSpheroid): spherical
densities, given as functions of the spherical radius r with their
enclosed masses; the profiles of halos are in halos.
"""

import abc
from collections.abc import Sequence
from typing import Annotated, Any, Protocol

import numpy as np
from annotated_types import Ge, Len
from pydantic import FiniteFloat
import numpy.typing as npt
import scipy.special

from gbkfit.config import TypedSerializable, Unit, check_options
from gbkfit.constants import G
from gbkfit.math.interpolation import Interp
from gbkfit.params import ModelEvaluationError, ParamDesc, ParamValues
from gbkfit.params.pdescs import ParamScalarDesc, ParamVectorDesc
from . import _numerics
from ._nodewise import NodewiseSigma
from .base import MassContext


__all__ = [
    'ProfileNodewise',
    'ProfileSersic',
    'SphericalProfile',
    'SpheroidProfile'
]


class SphericalProfile(Protocol):
    """
    A spherical density, which a shape lays out (see shapes): its
    density (Msun/kpc^3), its mass within spheres (Msun) and its
    potential ((km/s)^2) at the spherical radii r (kpc), of the values
    of the parameters of its spheroid and of its context. The profile of
    a spheroid (SpheroidProfile), or a halo at the values of its
    parameters (halos.SphericalHalo).
    """

    def density(
            self, r: np.ndarray, params: ParamValues, context: MassContext
    ) -> np.ndarray:
        ...

    def enclosed_mass(
            self, r: npt.ArrayLike, params: ParamValues, context: MassContext
    ) -> np.ndarray:
        ...

    def potential(
            self, r: np.ndarray, params: ParamValues, context: MassContext
    ) -> np.ndarray:
        ...


class SpheroidProfile(TypedSerializable, abc.ABC):
    """
    The profile of a spheroid: its density and its enclosed mass, as
    functions of the spherical radius r (kpc), and its potential
    (numerically, unless a profile gives it exactly).
    """

    def dump(self) -> dict[str, Any]:
        return dict(type=self.type())

    @abc.abstractmethod
    def pdescs(self) -> dict[str, ParamDesc]:
        """Return its parameters, by name."""
        pass

    @abc.abstractmethod
    def density(
            self,
            r: np.ndarray,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        """
        Return its density (Msun/kpc^3) at the spherical radii r (kpc;
        see MassComponent.vcirc2 for the other arguments).
        """
        pass

    @abc.abstractmethod
    def enclosed_mass(
            self,
            r: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        """
        Return its mass (Msun) within the spherical radii r (kpc;
        see MassComponent.vcirc2 for the other arguments).
        """
        pass

    def surface_density(
            self,
            R: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        """
        Return its projected density (Msun/kpc^2) at the radii R (kpc;
        see MassComponent.vcirc2 for the other arguments).

        Raises
        ------
        NotImplementedError
            If the profile does not give it (here).
        """
        raise NotImplementedError(
            f"the profile '{self.type()}' does not give its projected "
            f"density")

    def gives_surface_density(self) -> bool:
        """
        Check whether it gives its projected density
        (see surface_density); here, it does not.
        """
        return False

    def potential(
            self,
            r: np.ndarray,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        """
        Return its potential ((km/s)^2), 0 at infinity, at the spherical
        radii r (kpc; see MassComponent.vcirc2 for the other arguments).

        Raises
        ------
        ValueError
            If its potential is infinite.
        """
        # -G (M(<r) / r + 4 pi int_r^inf rho r' dr'), by quadrature
        return _numerics.spherical_potential(
            lambda x: self.density(x, params, context),
            lambda x: self.enclosed_mass(x, params, context), r)


class ProfileSersic(SpheroidProfile):
    """
    The spherical deprojection of a Sersic profile (e.g. of a bulge).
    Its total mass is 10^log_m (Msun), its effective radius re (kpc;
    within which half of the projected mass is) and its index n: the
    surface density S_e exp(-b ((R / re)^(1/n) - 1)), with b(n) exact.
    The density, enclosed mass and potential are computed numerically
    (see _numerics.sersic_tables), for n in [0.3, 12].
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
                min=0, unit='kpc', default=3),
            n=ParamScalarDesc(
                title='Sersic index', desc="the Sersic index", min=0.3,
                max=12, unit='', default=4))

    def density(
            self,
            r: np.ndarray,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        mass, re, tables = self._scales(params)
        return mass / re ** 3 * tables.density(np.asarray(r) / re)

    def enclosed_mass(
            self,
            r: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        mass, re, tables = self._scales(params)
        return mass * tables.mass(np.asarray(r, dtype=float) / re)

    def gives_surface_density(self) -> bool:
        return True

    def surface_density(
            self,
            R: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        # S_e exp(-b ((R / re)^(1/n) - 1)), of the total mass 2 pi n
        # re^2 S_e e^b b^(-2n) Gamma(2n)
        mass, re, _ = self._scales(params)
        n = float(params['n'])
        b = _numerics.sersic_b(n)
        surface_e = mass * b ** (2 * n) / (
            2 * np.pi * n * re ** 2 * np.exp(b) * scipy.special.gamma(2 * n))
        return surface_e * np.exp(
            -b * ((np.asarray(R, dtype=float) / re) ** (1 / n) - 1))

    def potential(
            self,
            r: np.ndarray,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        mass, re, tables = self._scales(params)
        return G * mass / re * tables.potential(r / re)

    @staticmethod
    def _scales(
            params: ParamValues
    ) -> tuple[float, float, _numerics.SphericalTables]:
        """Return its mass, its effective radius and its unit tables."""
        return (10 ** params['log_m'], params['re'],
                _numerics.sersic_tables(float(params['n'])))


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
                title='Dispersion', desc="the dispersion", min=0,
                unit='kpc', default=1))

    def density(
            self,
            r: np.ndarray,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        mass, sigma = 10 ** params['log_m'], params['sigma']
        return mass / ((2 * np.pi) ** 1.5 * sigma ** 3) * np.exp(
            -np.asarray(r, dtype=float) ** 2 / (2 * sigma ** 2))

    def enclosed_mass(
            self,
            r: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        mass, sigma = 10 ** params['log_m'], params['sigma']
        x = np.asarray(r, dtype=float) / sigma
        return mass * (scipy.special.erf(x / np.sqrt(2))
                       - np.sqrt(2 / np.pi) * x * np.exp(-x ** 2 / 2))

    def gives_surface_density(self) -> bool:
        return True

    def surface_density(
            self,
            R: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        mass, sigma = 10 ** params['log_m'], params['sigma']
        return mass / (2 * np.pi * sigma ** 2) * np.exp(
            -np.asarray(R, dtype=float) ** 2 / (2 * sigma ** 2))

    def potential(
            self,
            r: np.ndarray,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        # (at r = 0, its limit -G M sqrt(2 / pi) / sigma)
        mass, sigma = 10 ** params['log_m'], params['sigma']
        r = np.asarray(r, dtype=float)
        inner = np.divide(
            scipy.special.erf(r / (np.sqrt(2) * sigma)), r,
            out=np.full_like(r, np.sqrt(2 / np.pi) / sigma), where=r > 0)
        return -G * mass * inner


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
    (see _nodewise.NodewiseSigma); a logarithmic cusp at the centre,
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
            nodes: Annotated[
                Sequence[Annotated[FiniteFloat, Ge(0)]], Len(2), Unit('kpc')],
            interp: Interp = 'linear'
    ):
        check_options(ProfileNodewise.__init__, locals())
        nodes = np.asarray(nodes, dtype=float)
        if nodes[0] != 0 or np.any(np.diff(nodes) <= 0):
            raise ValueError(
                f"the nodes of a nodewise profile must be from 0, "
                f"increasing; they are {nodes.tolist()}")
        self._nodes = nodes
        self._interp = interp

    def nodes(self) -> np.ndarray:
        """Return the radii (kpc) of its nodes."""
        return self._nodes

    def interp(self) -> str:
        """Return the interpolation between its nodes."""
        return self._interp

    def linear_knots(self) -> np.ndarray | None:
        # (its projected density is linear between its nodes when it is
        # interpolated linearly: see sky.LinearBetweenKnots)
        return self._nodes if self._interp == 'linear' else None

    def pdescs(self) -> dict[str, ParamDesc]:
        return dict(log_sigma=ParamVectorDesc(
            len(self._nodes) - 1, title='Log projected density',
            desc="log10 of the projected density at each node but the "
                 "last", unit='dex(solMass / kpc2)', default=7))

    def density(
            self,
            r: np.ndarray,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        return _non_negative(
            self._sigma(params).density(r), 'density', params)

    def enclosed_mass(
            self,
            r: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        return _non_negative(
            self._sigma(params).enclosed(r), 'enclosed mass', params)

    def gives_surface_density(self) -> bool:
        return True

    def surface_density(
            self,
            R: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        return self._sigma(params).surface_density(R)

    def potential(
            self,
            r: np.ndarray,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        # -G (M(<r) / r + 4 pi int_r^inf rho s ds)
        r = np.asarray(r, dtype=float)
        mass = self.enclosed_mass(r, params, context)
        outer = self._sigma(params).outer_potential(r)
        inner = np.divide(mass, r, out=np.zeros_like(r), where=r > 0)
        return -G * (inner + outer)

    def _sigma(self, params: ParamValues) -> NodewiseSigma:
        """
        Return its projected density at the values of its parameters.
        """
        sigma = np.append(10 ** np.asarray(params['log_sigma']), 0)
        return NodewiseSigma(self._nodes, sigma, self._interp)


def _non_negative(
        values: np.ndarray, what: str, params: ParamValues
) -> np.ndarray:
    """
    Return values of what (the density or the enclosed mass) of a
    nodewise profile of the given parameters, checked: negative where
    its projected density rises outward (only there: on falling
    segments, each term is not negative).

    Raises
    ------
    ModelEvaluationError
        If one is negative.
    """
    # (an error, not a negative mass, which the model would take
    # silently: audit 2026-10-31 #8, #30c)
    if np.any(values < 0):
        log_sigma = np.round(np.asarray(params['log_sigma']), 3).tolist()
        raise ModelEvaluationError(
            f"the nodewise profile has a negative {what}: its projected "
            f"density (log_sigma {log_sigma}) rises outward too steeply")
    return values
