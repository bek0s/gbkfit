"""
The vertical structure of mass disks (see disks.MassDisk): a law, the
same probability density p(z) of the height z at every radius (of a
scale height h), whose transform T(k) = int p(z) exp(-k |z|) dz sets the
gravity of the disk in its plane; or that of a component of the galaxy,
which may change with radius.
"""

import abc
from collections.abc import Callable, Mapping
from typing import Annotated, Any, Self

import numpy as np
import numpy.typing as npt
import scipy.integrate
import scipy.special
from annotated_types import Gt

from gbkfit.config import (
    TypedParser, TypedSerializable, check_name, check_options)
from gbkfit.params import ParamDesc, ParamValues
from gbkfit.params.pdescs import ParamScalarDesc
from . import _disk_forces, _disk_gravity
from .base import (
    DiskDensity, FollowedDensity, MassContext, height_potential)
from .sky import HeightProfile, height_profile


__all__ = [
    'DiskVertical',
    'VerticalComponent',
    'VerticalExponential',
    'VerticalGauss',
    'VerticalLaw',
    'VerticalSech',
    'VerticalSech2',
    'VerticalThin',
    'disk_vertical_parser'
]


# The pdf of a law on the sky, for lenses
# (see VerticalLaw.height_profile), ends where its tails hold this share
# of its mass, found on heights this far apart and to this far (in scale
# heights)
_PROFILE_TAILS = 1e-10
_PROFILE_STEP = 0.01
_PROFILE_EXTENT = 60


class DiskVertical(TypedSerializable, abc.ABC):
    """
    The vertical structure of a mass disk: how its mass is spread in
    height at each radius.
    """

    def dump(self) -> dict[str, Any]:
        return dict(type=self.type())

    def followed_component(self) -> str | None:
        """
        Return the name of the component of the galaxy whose density it
        follows; None here.
        """
        return None

    def knots(self, context: MassContext) -> np.ndarray:
        """
        Return the radii (kpc) where its shape bends (e.g. those it
        takes the shape at, linear between them), in the context of its
        galaxy (see MassContext); none here.
        """
        return np.empty(0)

    def height_cuts(self, context: MassContext) -> tuple[float, ...]:
        """
        Return the heights (kpc, above the plane) where its pdf of the
        height ends (see mass.DiskDensity.height_cuts), in the context
        of its galaxy (see MassContext); none here (a law, or thin).
        """
        return ()

    def pdescs(self) -> dict[str, ParamDesc]:
        """Return its parameters, by name; none here."""
        return {}

    def law(self) -> VerticalLaw | None:
        """
        Return it as a vertical law, if its pdf of the height is the
        same at every radius, of a scale height (see VerticalLaw); none
        here.
        """
        return None

    def vcirc2(
            self,
            knots: np.ndarray,
            R: np.ndarray,
            sigma: Callable[[np.ndarray], np.ndarray],
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        """
        Return the squared circular velocity ((km/s)^2) at the radii R
        (kpc) of a disk of its vertical structure and the surface
        density sigma (Msun/kpc^2, a function of the radius) on rings
        between the knots (kpc): thin, or thick (see _thick_vcirc2).
        """
        if not self.thin(context):
            return self._thick_vcirc2(knots, R, sigma, params, context)
        gravity = _disk_gravity.thin_disk_gravity(knots, R.ravel())
        return gravity.vcirc2(sigma(gravity.radii)).reshape(R.shape)

    def force(
            self,
            axis: _disk_forces.Axis,
            knots: np.ndarray,
            R: np.ndarray,
            z: np.ndarray,
            sigma: Callable[[np.ndarray], np.ndarray],
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        """
        Return the force along an axis at the points (R, z) (kpc, of one
        shape) of a disk of its vertical structure and the surface
        density sigma on rings between the knots (see vcirc2): thin, or
        thick (see _thick_force).
        """
        if not self.thin(context):
            return self._thick_force(
                axis, knots, R, z, sigma, params, context)
        force = _disk_forces.disk_force(axis, knots, R, z)
        return force.thin(sigma(force.radii)).reshape(R.shape)

    def height_potential(
            self,
            knots: np.ndarray,
            R: np.ndarray,
            z: np.ndarray,
            sigma: Callable[[np.ndarray], np.ndarray],
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        """
        Return the height potential ((km/s)^2) at the radii R and the
        heights z (kpc, see MassComponent.height_potential) of a disk of
        its vertical structure and the surface density sigma on rings
        between the knots (see vcirc2); by default, of its vertical
        force (see force).
        """
        return height_potential(
            lambda r, h: self.force('z', knots, r, h, sigma, params, context),
            R, z)

    @abc.abstractmethod
    def _thick_vcirc2(
            self,
            knots: np.ndarray,
            R: np.ndarray,
            sigma: Callable[[np.ndarray], np.ndarray],
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        """
        Return vcirc2 of a disk of it where it is thick (see vcirc2).
        """

    @abc.abstractmethod
    def _thick_force(
            self,
            axis: _disk_forces.Axis,
            knots: np.ndarray,
            R: np.ndarray,
            z: np.ndarray,
            sigma: Callable[[np.ndarray], np.ndarray],
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        """
        Return the force of a disk of it where it is thick (see force).
        """

    @abc.abstractmethod
    def thin(self, context: MassContext) -> bool:
        """
        Check whether the disk is thin (of no thickness), in the context
        of its galaxy (see MassContext).
        """
        pass

    @abc.abstractmethod
    def thin_given(self, followed: Mapping[str, FollowedDensity]) -> bool:
        """
        Check whether the disk is thin, in a galaxy whose components
        that the mass follows have the given densities, by name
        (see FollowedDensity): as thin is, but known when the galaxy is
        made.
        """
        pass

    @abc.abstractmethod
    def height_pdf(
            self,
            R: npt.ArrayLike,
            z: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        """
        Return the pdf of the height (1/kpc) at the points (R, z) (kpc),
        broadcast together.

        Raises
        ------
        NotImplementedError
            If the disk is thin, or the pdf is not given at any point.
        """
        pass

    @abc.abstractmethod
    def share_within(
            self,
            R: npt.ArrayLike,
            h: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        """
        Return the share of the mass at the radii R within the heights
        |z| < h (kpc), broadcast together: all of it (1) if the disk is
        thin.
        """
        pass

    @abc.abstractmethod
    def height_profile(
            self, params: ParamValues, context: MassContext
    ) -> HeightProfile | None:
        """
        Return the vertical structure of a disk of it laid out on the
        sky (see sky.HeightProfile), in the context of its galaxy
        (see MassContext); None if the disk is thin.
        """
        pass


class VerticalLaw(DiskVertical, abc.ABC):
    """
    A vertical law: the same pdf of the height at every radius, of the
    scale height hz (kpc), a parameter (none if thin).
    """

    def pdescs(self) -> dict[str, ParamDesc]:
        return dict(hz=ParamScalarDesc(
            title='Scale height', desc="the scale height", min=0,
            unit='kpc', default=0.3))

    def thin(self, context: MassContext) -> bool:
        return False

    def thin_given(self, followed: Mapping[str, FollowedDensity]) -> bool:
        return False

    def height_pdf(
            self,
            R: npt.ArrayLike,
            z: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        return self.pdf(z, params['hz'])

    def share_within(
            self,
            R: npt.ArrayLike,
            h: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        R, h = np.broadcast_arrays(
            np.asarray(R, dtype=float), np.asarray(h, dtype=float))
        return self.within(h, params['hz'])

    def law(self) -> Self:
        return self

    def height_profile(
            self, params: ParamValues, context: MassContext
    ) -> HeightProfile | None:
        # (its pdf, to where its tails hold _PROFILE_TAILS of its mass)
        hz = params['hz']
        z = hz * np.arange(0, _PROFILE_EXTENT + _PROFILE_STEP / 2,
                           _PROFILE_STEP)
        top = float(z[np.argmax(self.within(z, hz) >= 1 - _PROFILE_TAILS)])
        return height_profile(
            [0.0], [[1.0]], [top],
            lambda heights: self.pdf(heights, hz)[None, None])

    def _thick_vcirc2(
            self,
            knots: np.ndarray,
            R: np.ndarray,
            sigma: Callable[[np.ndarray], np.ndarray],
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        # (the same pdf at every radius)
        gravity = _disk_gravity.thick_disk_gravity(knots, R.ravel())
        return gravity.vcirc2(
            sigma(gravity.radii)[None],
            self.pdf(gravity.heights, params['hz'])).reshape(R.shape)

    def _thick_force(
            self,
            axis: _disk_forces.Axis,
            knots: np.ndarray,
            R: np.ndarray,
            z: np.ndarray,
            sigma: Callable[[np.ndarray], np.ndarray],
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        hz = params['hz']
        force = _disk_forces.disk_force(axis, knots, R, z)
        return force.thick(
            sigma(force.radii)[None],
            self.pdf(force.heights, hz)[None, None],
            lambda r, h: self.pdf(h, hz)[None, None]).reshape(R.shape)

    @staticmethod
    @abc.abstractmethod
    def pdf(z: npt.ArrayLike, h: float) -> np.ndarray:
        """
        Return the pdf p(z) at the heights z, for the scale height h.
        """
        pass

    @staticmethod
    @abc.abstractmethod
    def within(heights: np.ndarray, h: float) -> np.ndarray:
        """
        Return the share of the pdf within the heights |z| < heights,
        for the scale height h.
        """
        pass

    @staticmethod
    @abc.abstractmethod
    def transform(k: npt.ArrayLike, h: float) -> np.ndarray:
        """
        Return T(k) = int p(z) exp(-k |z|) dz at the wavenumbers k >= 0,
        for the scale height h.
        """
        pass


class VerticalThin(VerticalLaw):
    """
    No thickness: all the mass in the plane (a razor-thin disk). Its
    transform is T(k) = 1. It has no pdf of the height, and no scale
    height.
    """

    @staticmethod
    def type() -> str:
        return 'thin'

    @staticmethod
    def type_title() -> str:
        return 'Razor-thin'

    def pdescs(self) -> dict[str, ParamDesc]:
        return {}

    def thin(self, context: MassContext) -> bool:
        return True

    def thin_given(self, followed: Mapping[str, FollowedDensity]) -> bool:
        return True

    def height_pdf(
            self,
            R: npt.ArrayLike,
            z: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        raise NotImplementedError(
            "a thin disk has a surface density, not a density")

    def share_within(
            self,
            R: npt.ArrayLike,
            h: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        return np.ones(np.broadcast(np.asarray(R), np.asarray(h)).shape)

    def height_profile(
            self, params: ParamValues, context: MassContext
    ) -> HeightProfile | None:
        return None

    @staticmethod
    def pdf(z: npt.ArrayLike, h: float) -> np.ndarray:
        raise NotImplementedError("a thin disk has no pdf of the height")

    @staticmethod
    def within(heights: np.ndarray, h: float) -> np.ndarray:
        return np.ones_like(heights)

    @staticmethod
    def transform(k: npt.ArrayLike, h: float) -> np.ndarray:
        return np.ones_like(np.asarray(k, dtype=float))


class VerticalExponential(VerticalLaw):
    """
    The exponential law, p(z) = exp(-|z| / h) / (2 h), of the scale
    height h. Its transform is T(k) = 1 / (1 + k h).
    """

    @staticmethod
    def type() -> str:
        return 'exponential'

    @staticmethod
    def type_title() -> str:
        return 'Exponential'

    @staticmethod
    def pdf(z: npt.ArrayLike, h: float) -> np.ndarray:
        z = np.abs(np.asarray(z, dtype=float))
        return np.exp(-z / h) / (2 * h)

    @staticmethod
    def within(heights: np.ndarray, h: float) -> np.ndarray:
        return -np.expm1(-heights / h)

    @staticmethod
    def transform(k: npt.ArrayLike, h: float) -> np.ndarray:
        return 1 / (1 + np.asarray(k, dtype=float) * h)


class VerticalSech2(VerticalLaw):
    """
    The sech2 law, p(z) = sech^2(z / h) / (2 h), of the scale height h
    (that of an isothermal sheet). Its transform is T(k) = (a/2)
    (psi(a/4 + 1/2) - psi(a/4)) - 1 with a = k h (psi: the digamma
    function).
    """

    @staticmethod
    def type() -> str:
        return 'sech2'

    @staticmethod
    def type_title() -> str:
        return 'Sech-squared'

    @staticmethod
    def pdf(z: npt.ArrayLike, h: float) -> np.ndarray:
        z = np.abs(np.asarray(z, dtype=float))
        return 1 / (2 * h * np.cosh(np.minimum(z / h, 350)) ** 2)

    @staticmethod
    def within(heights: np.ndarray, h: float) -> np.ndarray:
        return np.tanh(heights / h)

    @staticmethod
    def transform(k: npt.ArrayLike, h: float) -> np.ndarray:
        a = np.asarray(k, dtype=float) * h
        a_safe = np.where(a > 0, a, 1)
        transform = a_safe / 2 * (
            scipy.special.digamma(a_safe / 4 + 0.5)
            - scipy.special.digamma(a_safe / 4)) - 1
        return np.where(a > 0, transform, 1)


class VerticalSech(VerticalLaw):
    """
    The sech law, p(z) = sech(z / h) / (pi h), of the scale height h.
    Its share within |z| < H is (2 / pi) arctan(sinh(H / h)), and its
    transform T(k) = (psi(a/4 + 3/4) - psi(a/4 + 1/4)) / pi with a = k h
    (psi: the digamma function).
    """

    @staticmethod
    def type() -> str:
        return 'sech'

    @staticmethod
    def type_title() -> str:
        return 'Sech'

    @staticmethod
    def pdf(z: npt.ArrayLike, h: float) -> np.ndarray:
        # (sech(x) = 2 e^-x / (1 + e^-2x), for x >= 0)
        x = np.abs(np.asarray(z, dtype=float)) / h
        return 2 * np.exp(-x) / (1 + np.exp(-2 * x)) / (np.pi * h)

    @staticmethod
    def within(heights: np.ndarray, h: float) -> np.ndarray:
        return 2 / np.pi * np.arctan(np.sinh(np.minimum(heights / h, 700)))

    @staticmethod
    def transform(k: npt.ArrayLike, h: float) -> np.ndarray:
        a = np.asarray(k, dtype=float) * h
        return (scipy.special.digamma(a / 4 + 0.75)
                - scipy.special.digamma(a / 4 + 0.25)) / np.pi


class VerticalGauss(VerticalLaw):
    """
    The Gaussian law, p(z) = exp(-z^2 / (2 h^2)) / (sqrt(2 pi) h), of
    the dispersion h. Its transform is T(k) = erfcx(k h / sqrt(2)).
    """

    @staticmethod
    def type() -> str:
        return 'gauss'

    @staticmethod
    def type_title() -> str:
        return 'Gaussian'

    @staticmethod
    def pdf(z: npt.ArrayLike, h: float) -> np.ndarray:
        z = np.abs(np.asarray(z, dtype=float))
        return np.exp(-z ** 2 / (2 * h ** 2)) / (np.sqrt(2 * np.pi) * h)

    @staticmethod
    def within(heights: np.ndarray, h: float) -> np.ndarray:
        return scipy.special.erf(heights / (np.sqrt(2) * h))

    @staticmethod
    def transform(k: npt.ArrayLike, h: float) -> np.ndarray:
        return scipy.special.erfcx(np.asarray(k, dtype=float) * h / np.sqrt(2))


class VerticalComponent(DiskVertical):
    """
    The vertical structure of a component of the galaxy, which may
    change with radius. It is that of its density height traits (thin
    without them): at each radius, the shape of its density, sum_i
    S_i(R) p_i(z | R) / sum_i S_i(R) (S_i and p_i: the surface density
    and the pdf of the height of each of its terms, e.g. of each density
    polar trait), taken at its subnodes (or at those of rings of width
    rstep) and linear between them. Where the component has no density,
    the shape is that of the nearest subnodes with density: interpolated
    linearly between them on either side, and held beyond the first and
    the last. This is an assumption (e.g. a disk may flare on beyond the
    last ring of the component), and it only matters where the shape
    changes with radius (a flaring component, or several terms).

    Parameters
    ----------
    component : str
        The name of the component it follows.
    rstep : float, optional
        The width (in the units of the rings of the component, e.g.
        arcsec) of the rings at whose subnodes it takes the shape; by
        default, the subnodes of the component.

    Raises
    ------
    ValueError
        If the name of the component or rstep is not valid.
    """

    config_titles = dict(component='Component', rstep='Ring width')
    config_references = dict(component='components')

    @staticmethod
    def type() -> str:
        return 'component'

    @staticmethod
    def type_title() -> str:
        return 'From a component'

    def dump(self) -> dict[str, Any]:
        return super().dump() | dict(
            component=self._component, rstep=self._rstep)

    def __init__(
            self, component: str, rstep: Annotated[float, Gt(0)] | None = None
    ):
        check_options(VerticalComponent.__init__, locals())
        check_name(component)
        self._component = component
        self._rstep = rstep

    def component(self) -> str:
        """Return the name of the component it follows."""
        return self._component

    def rstep(self) -> float | None:
        """Return the width of the rings of its subnodes (see above)."""
        return self._rstep

    def followed_component(self) -> str | None:
        return self._component

    def thin(self, context: MassContext) -> bool:
        return not context.density(self._component).thick()

    def thin_given(self, followed: Mapping[str, FollowedDensity]) -> bool:
        density = followed.get(self._component)
        return density is None or not density.thick

    def height_pdf(
            self,
            R: npt.ArrayLike,
            z: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        # The shape at each point, from those at the two subnodes around
        # it
        if self.thin(context):
            raise NotImplementedError(
                "a thin disk has a surface density, not a density")
        R, z = np.broadcast_arrays(
            np.asarray(R, dtype=float), np.asarray(z, dtype=float))
        density, knots, sigmas, total = self._shape_knots(context)
        left, right, t = _between(R, knots)

        def at(nodes: np.ndarray) -> np.ndarray:
            # (the shape at the subnodes of the given indices, at z)
            out = np.empty(R.shape)
            for k in np.unique(nodes):
                points = nodes == k
                pdfs = density.height_pdfs(knots[k:k + 1], z[points])
                out[points] = sigmas[:, k] @ pdfs[:, 0] / total[k]
            return out
        return (1 - t) * at(left) + t * at(right)

    def share_within(
            self,
            R: npt.ArrayLike,
            h: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        # The shares of the shapes at the two subnodes around each
        # radius (by adaptive quadrature, to 1e-10; the shapes are even
        # in z)
        R, h = np.broadcast_arrays(
            np.asarray(R, dtype=float), np.asarray(h, dtype=float))
        if self.thin(context):
            return np.ones(R.shape)
        density, knots, sigmas, total = self._shape_knots(context)
        left, right, t = _between(R, knots)

        def share(k: int, height: float) -> float:
            def shape(z: float) -> float:
                pdfs = density.height_pdfs(knots[k:k + 1], np.array([z]))
                return float(sigmas[:, k] @ pdfs[:, 0, 0]) / total[k]
            value, _ = scipy.integrate.quad(
                shape, 0, height, epsabs=0, epsrel=1e-10, limit=200)
            return 2 * value
        shares = [
            (1 - tk) * share(lk, hk) + tk * share(rk, hk)
            for lk, rk, tk, hk in zip(
                left.ravel(), right.ravel(), t.ravel(), h.ravel())]
        return np.reshape(shares, R.shape)

    def knots(self, context: MassContext) -> np.ndarray:
        """
        Return the radii (kpc) at which it takes the shape (see above),
        in the context of its galaxy (see MassContext).
        """
        return context.density(self._component).knots(self._rstep)

    def height_profile(
            self, params: ParamValues, context: MassContext
    ) -> HeightProfile | None:
        # (each term of the component, of its share of the shape at the
        # subnodes with density)
        if self.thin(context):
            return None
        density, knots, sigmas, total = self._shape_knots(context)
        return height_profile(
            knots, sigmas / total, density.height_tops(),
            lambda z: density.height_pdfs(knots, z))

    def height_cuts(self, context: MassContext) -> tuple[float, ...]:
        # (those of the density height traits of the component)
        if self.thin(context):
            return ()
        return context.density(self._component).height_cuts()

    def _thick_vcirc2(
            self,
            knots: np.ndarray,
            R: np.ndarray,
            sigma: Callable[[np.ndarray], np.ndarray],
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        # (its shape at each radius, on its subnodes too, of quadratic
        # panels, cut where its component ends in height)
        gravity = _disk_gravity.thick_disk_gravity(
            np.union1d(knots, self.knots(context)), R.ravel(), degree=2,
            cuts=self.height_cuts(context))
        return gravity.vcirc2(
            sigma(gravity.radii)[None],
            self.shapes(gravity.radii, gravity.heights, context)[None]
        ).reshape(R.shape)

    def _thick_force(
            self,
            axis: _disk_forces.Axis,
            knots: np.ndarray,
            R: np.ndarray,
            z: np.ndarray,
            sigma: Callable[[np.ndarray], np.ndarray],
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        force = _disk_forces.disk_force(
            axis, np.union1d(knots, self.knots(context)), R, z, degree=2,
            cuts=self.height_cuts(context))
        return force.thick(
            sigma(force.radii)[None],
            self.shapes(force.radii, force.heights, context)[None],
            lambda r, h: self.shapes(r, h, context)[None]).reshape(R.shape)

    def height_potential(
            self,
            knots: np.ndarray,
            R: np.ndarray,
            z: np.ndarray,
            sigma: Callable[[np.ndarray], np.ndarray],
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        nodes = None if self.thin(context) \
            else context.density(self._component).height_nodes()
        if nodes is None:
            return super().height_potential(
                knots, R, z, sigma, params, context)
        # (of a table, its shape linear between its nodes too, as its
        # force: see TabulatedPotential)
        potential = _disk_forces.tabulated_potential(
            np.union1d(knots, self.knots(context)), R, z, nodes, degree=2,
            cuts=self.height_cuts(context))
        return potential(
            sigma(potential.radii)[None],
            self.shapes(potential.radii, potential.heights, context)[None],
            lambda r, h: self.shapes(r, h, context)[None])

    def shapes(
            self, R: np.ndarray, z: np.ndarray, context: MassContext
    ) -> np.ndarray:
        """
        Return the shape (1/kpc) at the radii R and the heights z (kpc),
        in the context of its galaxy (see MassContext): an array of
        shape (len(R), len(z)).

        Raises
        ------
        ValueError
            If the component has no density at any of its subnodes.
        """
        density, knots, sigmas, total = self._shape_knots(context)
        pdfs = density.height_pdfs(knots, z)
        shapes = np.einsum('tk,tkz->kz', sigmas, pdfs) / total[:, None]
        # Linear between the subnodes with density, held beyond them
        left, right, t = _between(np.asarray(R, dtype=float), knots)
        t = t[:, None]
        return (1 - t) * shapes[left] + t * shapes[right]

    def _shape_knots(
            self, context: MassContext
    ) -> tuple[DiskDensity, np.ndarray, np.ndarray, np.ndarray]:
        """
        Return the density of the component, and the subnodes at which
        it takes the shape, those with density (kpc), with the surface
        density of each term there (an array of shape (terms, subnodes))
        and their sum.

        Raises
        ------
        ValueError
            If the component has no density at any of its subnodes.
        """
        density = context.density(self._component)
        knots = density.knots(self._rstep)
        sigmas = density.surface_densities(knots)
        total = np.sum(sigmas, axis=0)
        full = total > 0
        if not full.any():
            raise ValueError(
                f"the component {self._component!r} has no density, so no "
                f"vertical structure")
        return density, knots[full], sigmas[:, full], total[full]


def _between(
        R: np.ndarray, knots: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return the indices of the subnodes on either side of each radius R,
    and how far between them it is (0 to 1), clipped to the first and
    the last: a value linear between the subnodes, held beyond them, is
    (1 - t) times that at left plus t times that at right.
    """
    if len(knots) == 1:
        zeros = np.zeros(R.shape, dtype=int)
        return zeros, zeros, np.zeros(R.shape)
    radii = np.clip(R, knots[0], knots[-1])
    right = np.clip(np.searchsorted(knots, radii), 1, len(knots) - 1)
    left = right - 1
    return left, right, (radii - knots[left]) / (knots[right] - knots[left])


disk_vertical_parser = TypedParser(DiskVertical, [
    VerticalThin,
    VerticalExponential,
    VerticalSech2,
    VerticalSech,
    VerticalGauss,
    VerticalComponent], family='disk_vertical')
