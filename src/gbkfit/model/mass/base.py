"""
The contract of the components of mass models (MassComponent), and the
spherical components (MassSpherical).
"""

import abc
import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import (
    TYPE_CHECKING, Annotated, Any, Literal, Protocol, TypeAlias)

import numpy as np
import numpy.typing as npt
import scipy.integrate
from annotated_types import Ge, Len
from pydantic import FiniteFloat

from .._capabilities import Capability, Need
from gbkfit.config import (
    TypedSerializable, Unit, check_name, check_options)
from gbkfit.params import ParamDesc, ParamValues
from .spherical import (
    spherical_cell_masses, spherical_forces, spherical_vcirc2)

if TYPE_CHECKING:
    from .profiles import SpheroidProfile
    from .shapes import SpheroidShape


__all__ = [
    'ComponentDensity',
    'DiskDensity',
    'FollowedDensity',
    'MassComponent',
    'MassContext',
    'MassSpherical',
    'SpheroidDensity',
    'forces_in_plane',
    'height_potential'
]


# The radial nodes of a nodewise mass part (kpc), two at least
Nodes: TypeAlias = Annotated[
    Sequence[Annotated[FiniteFloat, Ge(0)]], Len(2), Unit('kpc')]

# A force of a mass: radial ('R', -dPhi/dR) or vertical ('z', -dPhi/dz)
Axis: TypeAlias = Literal['R', 'z']

# The steps of the trapezoid rule between two heights of a height
# potential (see height_potential)
_HEIGHT_STEPS = 4


def forces_in_plane(
        R: npt.ArrayLike,
        z: npt.ArrayLike,
        vcirc2: Callable[[np.ndarray], np.ndarray],
        label: str
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the forces per unit mass ((km/s)^2/kpc) in the plane of a
    mass (labelled label in errors), -vcirc2(R) / R and 0, at the points
    (R, z), broadcast together.

    Parameters
    ----------
    R, z : array_like
        The points (kpc).
    vcirc2 : Callable
        The squared circular velocity, of R.
    label : str
        The mass, for errors.

    Returns
    -------
    tuple of ndarray
        The radial and vertical forces.

    Raises
    ------
    NotImplementedError
        For points off its plane.
    """
    R, z = np.broadcast_arrays(
        np.asarray(R, dtype=float), np.asarray(z, dtype=float))
    if np.any(z != 0):
        raise NotImplementedError(
            f"{label} gives its forces in its plane (z = 0) only")
    force_R = -np.divide(
        vcirc2(R), R, out=np.zeros_like(R), where=R > 0)
    return force_R, np.zeros_like(R)


def height_integral(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the heights at which a height potential takes its vertical
    force (see height_potential), _HEIGHT_STEPS between two of the
    heights z (increasing from 0), and the matrix of the trapezoid rule
    that takes it to the potential at z: Phi(z) - Phi(0) = -int_0^z F_z
    dz' = matrix @ F_z (an array of shape (len(z), len(fine))).

    Parameters
    ----------
    z : ndarray
        The heights (kpc, increasing from 0).

    Returns
    -------
    ndarray
        The heights of the force.
    ndarray
        The matrix of the trapezoid rule.
    """
    steps = np.arange(_HEIGHT_STEPS * (len(z) - 1) + 1) / _HEIGHT_STEPS
    fine = np.interp(steps, np.arange(len(z)), z)
    rows = -scipy.integrate.cumulative_trapezoid(
        np.eye(len(fine)), fine, axis=0, initial=0)
    return fine, rows[::_HEIGHT_STEPS]


def height_potential(
        force: Callable[[np.ndarray, np.ndarray], np.ndarray],
        R: np.ndarray,
        z: np.ndarray
) -> np.ndarray:
    """
    Return the height potential Phi(R, z) - Phi(R, 0) ((km/s)^2) at the
    radii R and the heights z (kpc, increasing from 0) of a vertical
    force ((km/s)^2/kpc, a function of R and z of two arrays broadcast
    together): -int_0^z F_z dz', by the trapezoid rule on heights
    _HEIGHT_STEPS times finer (see height_integral); an array of shape
    (len(R), len(z)).

    Parameters
    ----------
    force : Callable
        The vertical force, of R and z.
    R : ndarray
        The radii (kpc).
    z : ndarray
        The heights (kpc, increasing from 0).

    Returns
    -------
    ndarray
        The height potential, of shape (len(R), len(z)).
    """
    fine, matrix = height_integral(z)
    return force(*np.broadcast_arrays(
        np.asarray(R, dtype=float)[:, None], fine)) @ matrix.T


class ComponentDensity(Protocol):
    """
    The density of a component of a galaxy, which mass components follow
    (see MassComponent.followed_kind), in the units of the component: of
    one kind, that of a disk (DiskDensity) or of a spheroid
    (SpheroidDensity).
    """

    def mass_per_unit(self) -> float | None:
        """
        Return the mass surface density (Msun/kpc^2) of one unit of the
        density, if the component has a physical unit (e.g. of the HI in
        it); None without one.
        """
        ...


class DiskDensity(ComponentDensity, Protocol):
    """
    The density of a disk of a galaxy, which mass disks follow
    (see surfaces.SurfaceComponent and vertical.VerticalComponent): its
    azimuthal mean, a sum of terms (e.g. one for each density polar
    trait), each a surface density times the pdf of the height, from the
    centre of the component, with its tail (see knots); in kpc.
    """

    def knots(self, rstep: float | None) -> np.ndarray:
        """
        Return the radii (kpc) of the rings of the component, from its
        centre on: those it is evaluated on, or rings of width at most
        rstep (in the units of its rings, e.g. arcsec), and beyond,
        those of its tail, to where it holds no mass that matters
        (see _nodal.tail_radii; its density is 0 beyond).
        """
        ...

    def thick(self) -> bool:
        """Check whether its terms have pdfs of the height (thick)."""
        ...

    def surface_densities(self, R: np.ndarray) -> np.ndarray:
        """
        Return the surface density of each term at the radii R (kpc,
        between its edges): an array of shape (terms, len(R)).
        """
        ...

    def height_pdfs(self, R: np.ndarray, z: np.ndarray) -> np.ndarray:
        """
        Return the pdf of the height (1/kpc) of each term at the radii R
        (kpc, between its edges) and the heights z (kpc): an array of
        shape (terms, len(R), len(z)).
        """
        ...

    def height_cuts(self) -> tuple[float, ...]:
        """
        Return the heights (kpc, above its plane) where the pdfs of the
        height of its terms end (e.g. the zmax of its density height
        traits, beyond which they are 0, and the heights of a table,
        see height_nodes), at which the quadratures over the heights of
        its gravity split their panels.
        """
        ...

    def height_nodes(self) -> np.ndarray | None:
        """
        Return the heights (kpc, above its plane, increasing from 0)
        between which the pdfs of the height of all its terms are
        linear, and beyond the last 0 (a table, e.g. of the vertical
        equilibrium 'galaxy'), which its gravity takes as a linear map
        of the pdfs there (see _disk_potential.TabulatedPotential);
        None if they are not.
        """
        ...

    def height_tops(self) -> tuple[float, ...]:
        """
        Return the height (kpc, above its plane) where the pdf of the
        height of each of its terms ends (e.g. the zmax of its density
        height trait), in the order of its terms.
        """
        ...


class SpheroidDensity:
    """
    The density of a spheroid of a galaxy, which mass spheroids follow
    (see spheroids.TracedSpheroid): a sum of terms, each a spherical
    profile laid out in a shape, in kpc, of the total mass of its light
    (in the units of the component times kpc^2: its density times kpc^2
    gives the mass per unit of the light, see mass_per_unit).

    Parameters
    ----------
    terms : Sequence of tuple
        Its terms: the shape (SpheroidShape), the profile
        (SpheroidProfile) and the values of the parameters of both of
        each.
    mass_per_unit : float, optional
        The mass surface density (Msun/kpc^2) of one unit of the
        density; none without a physical unit.
    """

    def __init__(
            self,
            terms: Sequence[tuple[SpheroidShape, SpheroidProfile,
                                  ParamValues]],
            mass_per_unit: float | None
    ):
        self._terms = tuple(terms)
        self._mass_per_unit = mass_per_unit

    def terms(self) -> tuple[tuple[
            SpheroidShape, SpheroidProfile, ParamValues], ...]:
        """Return its terms."""
        return self._terms

    def mass_per_unit(self) -> float | None:
        return self._mass_per_unit


@dataclasses.dataclass(frozen=True)
class FollowedDensity:
    """
    What the mass of a galaxy can follow of the density of one of its
    components, known when the galaxy is made
    (see components.Followable): its kind (e.g. DiskDensity,
    see MassComponent.followed_kind), and whether it has a height
    (thick: of a thick disk, see DiskDensity.thick; or of a spheroid).
    """
    kind: type[ComponentDensity]
    thick: bool


@dataclasses.dataclass(frozen=True)
class MassContext:
    """
    What mass components need besides their parameters. Of the universe
    at the epoch of the galaxy (see gbkfit.cosmology): its critical
    density (Msun/kpc^3) and its matter density parameter (for the
    overdensities that define the masses of halos), and its Ricci scalar
    (kpc^-2) then and today (for f(R) gravity). Of the galaxy: the
    densities of its components that they follow, by the names of the
    components, and the squared circular velocities of the mass
    components that they respond to (see MassComponent.responds_to), as
    functions of the radius (kpc), by their names, and their masses
    within spheres (Msun) of the radii (kpc), of those that give them
    (see MassComponent.enclosed_mass); the cosmic baryon fraction
    Omega_b / Omega_m, if its cosmology has Omega_b (for the
    contractions of halos that take it); and the length of an arcsec in
    the galaxy (kpc), if it has a distance (for tables measured at a
    distance, see MassTable).
    """
    critical_density: float
    omega_m: float
    ricci_scalar: float
    ricci_scalar_today: float
    densities: Mapping[str, ComponentDensity] = dataclasses.field(
        default_factory=dict)
    vcirc2s: Mapping[str, Callable[[np.ndarray], np.ndarray]] = \
        dataclasses.field(default_factory=dict)
    enclosed_masses: Mapping[str, Callable[[np.ndarray], np.ndarray]] = \
        dataclasses.field(default_factory=dict)
    baryon_fraction: float | None = None
    kpc_per_arcsec: float | None = None

    def density(self, component: str) -> ComponentDensity:
        """
        Return the density of a component that mass components follow,
        by the name of the component.

        Raises
        ------
        ValueError
            If the context does not give the density of the component.
        """
        if component not in self.densities:
            raise ValueError(
                f"a mass component follows the component {component!r}, "
                f"whose density its context does not give")
        return self.densities[component]


class FollowsComponent:
    """
    The part of a mass disk (its surface density, or its vertical
    structure) that follows a component of its galaxy: the name of the
    component, and the width of the rings at whose subnodes it takes the
    component.

    Parameters
    ----------
    component : str
        The name of the component of its galaxy that it follows.
    rstep : float or None
        The width (in the units of the rings of the component, e.g.
        arcsec) of the rings at whose subnodes it takes the component;
        None for the subnodes of the component.

    Raises
    ------
    ValueError
        If the name of the component is not valid.
    """

    config_titles = dict(component='Component', rstep='Ring width')
    config_references = dict(component='components')

    def __init__(self, component: str, rstep: float | None):
        super().__init__()
        check_name(component)
        self._component = component
        self._rstep = rstep

    def rstep(self) -> float | None:
        """Return the width of the rings of its subnodes (see above)."""
        return self._rstep

    def followed_component(self) -> str | None:
        """Return the name of the component it follows."""
        return self._component

    def dump(self) -> dict[str, Any]:
        return super().dump() | dict(
            component=self._component, rstep=self._rstep)


class MassComponent(TypedSerializable, abc.ABC):
    """
    A component of a mass model (e.g. the stars, the gas or the dark
    matter halo of a galaxy), axisymmetric about the z axis: R is the
    cylindrical radius and z the height above its plane (see units for
    the units).

    A component computes what it can exactly, or numerically to a known
    precision. What it cannot compute (yet) raises NotImplementedError,
    never an approximation (e.g. a disk treated as a sphere).

    Parameters
    ----------
    name : str
        Its name, which prefixes its parameters in the mass model.

    Raises
    ------
    ValueError
        If the name is not valid (see check_name).
    """

    config_titles = dict(name='Name')

    def dump(self) -> dict[str, Any]:
        return dict(type=self.type(), name=self._name)

    def __init__(self, name: str):
        check_options(MassComponent.__init__, locals())
        check_name(name)
        self._name = name

    def name(self) -> str:
        """Return its name."""
        return self._name

    def followed_components(self) -> dict[str, tuple[str | int, ...]]:
        """
        Return the names of the components of its galaxy whose densities
        it follows (see ComponentDensity), each with the path of its
        option that names it (e.g. ('vertical', 'component')), for the
        errors of the name; none here.
        """
        return {}

    def followed_layer(self) -> str | None:
        """
        Return the name of the component of its galaxy whose layer (its
        vertical structure) it follows, if any; none here.
        """
        return None

    def check_followed(
            self, followed: Mapping[str, FollowedDensity]) -> None:
        """
        Raise ValueError if it cannot be made in a galaxy whose
        components that the mass follows have the given densities, by
        name (see FollowedDensity); here, it can.
        """

    def needs(self) -> tuple[Need, ...]:
        """
        Return what it needs from its galaxy (see Need), which the
        galaxy checks when it is made: here, its distance (the length of
        an arcsec in it) if it follows the densities of components (of
        their radii in arcsec).
        """
        if followed := self.followed_components():
            return (self._distance_need(
                f"follows the densities of the components {list(followed)}"),)
        return ()

    def _distance_need(self, why: str) -> Need:
        """Return the need of the distance of its galaxy, of why."""
        return Need(Capability.DISTANCE, (
            f"the mass component {self.name()!r} {why}, and so takes the "
            f"length of an arcsec in its galaxy (its distance)"))

    @classmethod
    def followed_kind(cls) -> type[ComponentDensity] | None:
        """
        Return the kind of the densities that it follows
        (e.g. DiskDensity), if it can follow any; none here.
        """
        return None

    def spherical(self) -> bool:
        """Check whether it is spherically symmetric; not here."""
        return False

    def responds_to(self) -> dict[str, tuple[str | int, ...]]:
        """
        Return the names of the mass components of its model whose
        gravity it responds to (e.g. a halo contracted by the baryons),
        whose squared circular velocities and masses within spheres its
        context gives (see MassContext), each with the path of its option
        that names it (e.g. ('baryons', 0)), for the errors of the name;
        none here.
        """
        return {}

    def takes_enclosed_masses(self) -> bool:
        """
        Check whether it takes the masses within spheres of the
        components it responds to (e.g. a halo contracted by them),
        which they must give (see gives_enclosed_mass); here, it does
        not.
        """
        return False

    @abc.abstractmethod
    def pdescs(self) -> dict[str, ParamDesc]:
        """Return its parameters, by name."""

    def mass_ratios(self) -> dict[str, str]:
        """
        Return its parameters that are its mass per unit of the density
        of a component of its galaxy that it follows (e.g. upsilon),
        each with the name of the component: their unit depends on that
        of the density, which its galaxy knows and sets (their
        descriptions have none); none here.
        """
        return {}

    @abc.abstractmethod
    def vcirc2(
            self,
            R: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        """
        Return the square of its circular velocity in its plane, R
        dPhi/dR at z = 0: signed (negative where it pushes outwards,
        e.g. inside a ring).

        Parameters
        ----------
        R : array_like
            The radii (kpc).
        params : dict
            The values of its parameters, by their names in pdescs.
        context : MassContext
            The epoch of the galaxy, and the densities it follows
            (see MassContext).

        Returns
        -------
        np.ndarray
            The squared circular velocity ((km/s)^2) at each radius.
        """

    @abc.abstractmethod
    def enclosed_mass(
            self,
            r: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        """
        Return its mass (Msun) within the spheres of the radii r (kpc)
        about its centre (see vcirc2 for the other arguments): e.g. of a
        disk, its mass within the heights |z| < sqrt(r^2 - R^2) at each
        radius R < r (all of it, if thin).

        Raises
        ------
        NotImplementedError
            If the component does not give it (see gives_enclosed_mass).
        """

    def gives_enclosed_mass(self) -> bool:
        """Check whether it gives its enclosed mass; here, it does."""
        return True

    def density(
            self,
            R: npt.ArrayLike,
            z: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        """
        Return its density (Msun/kpc^3) at the points (R, z), broadcast
        together (see vcirc2 for the other arguments).

        Raises
        ------
        NotImplementedError
            If the component does not give its density
            (see gives_density).
        """
        raise NotImplementedError(
            f"the mass component '{self.type()}' does not give its density")

    def gives_density(self, followed: Mapping[str, FollowedDensity]) -> bool:
        """
        Check whether it gives its density, in a galaxy whose components
        that the mass follows have the given densities, by name
        (see FollowedDensity); here, it does not.
        """
        return False

    def cell_masses(
            self,
            r_edges: np.ndarray,
            b_edges: np.ndarray,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        """
        Return its mass (Msun) in each cell between the spheres of the
        radii r_edges (kpc) and the latitudes b_edges (radians, from its
        plane), at both sides of the plane, of shape (len(r_edges) - 1,
        len(b_edges) - 1) (see vcirc2 for the other arguments). By
        default, of its density at 2 x 2 points of each cell at either
        side, by Gauss-Legendre quadrature in r^3 and sin(b), in which
        the volume is uniform.

        Raises
        ------
        NotImplementedError
            If the component does not give them (see gives_cell_masses).
        """
        r_edges = np.asarray(r_edges, dtype=float)
        b_edges = np.asarray(b_edges, dtype=float)
        nodes = np.array([-1, 1]) / np.sqrt(3)

        def points(edges: np.ndarray) -> np.ndarray:
            middle, half = (edges[1:] + edges[:-1]) / 2, np.diff(edges) / 2
            return middle[:, None] + half[:, None] * nodes

        r = np.cbrt(points(r_edges ** 3))[:, None, :, None]
        b = np.arcsin(points(np.sin(b_edges)))[None, :, None, :]
        R, z = r * np.cos(b), r * np.sin(b)
        density = (self.density(R, z, params, context)
                   + self.density(R, -z, params, context)) / 2
        volumes = 4 * np.pi / 3 * np.outer(
            np.diff(r_edges ** 3), np.diff(np.sin(b_edges)))
        return density.mean(axis=(2, 3)) * volumes

    def gives_cell_masses(
            self, followed: Mapping[str, FollowedDensity]
    ) -> bool:
        """
        Check whether it gives its mass in cells (see cell_masses), in a
        galaxy whose components that the mass follows have the given
        densities (see gives_density); by default, if it gives its
        density.
        """
        return self.gives_density(followed)

    def surface_density(
            self,
            R: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        """
        Return its surface density (Msun/kpc^2), seen face-on, at the
        radii R (see vcirc2 for the other arguments).

        Raises
        ------
        NotImplementedError
            If the component does not give its surface density.
        """
        raise NotImplementedError(
            f"the mass component '{self.type()}' does not give its surface "
            f"density")

    def gives_surface_density(self) -> bool:
        """
        Check whether it gives its surface density
        (see surface_density); here, it does not.
        """
        return False

    def forces(
            self,
            R: npt.ArrayLike,
            z: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Return its forces per unit mass ((km/s)^2/kpc), -dPhi/dR and
        -dPhi/dz, at the points (R, z), broadcast together (see vcirc2
        for the other arguments). By default, in its plane only, where
        they are -vcirc2 / R and 0.

        Raises
        ------
        NotImplementedError
            For points off its plane, if the component does not give its
            forces there (see gives_forces).
        """
        return forces_in_plane(
            R, z, lambda radii: self.vcirc2(radii, params, context),
            f"the mass component '{self.type()}'")

    def gives_forces(self) -> bool:
        """
        Check whether it gives its forces off its plane (see forces and
        vertical_force); here, it does.
        """
        return True

    def takes_baryon_fraction(self) -> bool:
        """
        Check whether it takes the cosmic baryon fraction of its context
        (e.g. a halo of the contraction cautun20), which the cosmology
        of its galaxy must give (see MassModel.check_cosmology); here,
        it does not.
        """
        return False

    def vertical_force(
            self,
            R: npt.ArrayLike,
            z: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        """
        Return its vertical force per unit mass ((km/s)^2/kpc),
        -dPhi/dz, at the points (R, z), broadcast together (see vcirc2
        for the other arguments): by default, that of its forces
        (see forces).

        Raises
        ------
        NotImplementedError
            For points off its plane, if the component does not give its
            forces there (see gives_forces).
        """
        return self.forces(R, z, params, context)[1]

    def height_potential(
            self,
            R: np.ndarray,
            z: np.ndarray,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        """
        Return its height potential Phi(R, z) - Phi(R, 0) ((km/s)^2) at
        the radii R and the heights z (kpc, increasing from 0): an array
        of shape (len(R), len(z)) (see vcirc2 for the other arguments);
        by default, of its vertical force (see height_potential).

        Raises
        ------
        NotImplementedError
            If the component does not give its forces off its plane
            (see gives_forces).
        """
        return height_potential(
            lambda r, h: self.vertical_force(r, h, params, context), R, z)

    def potential(
            self,
            R: npt.ArrayLike,
            z: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        """
        Return its gravitational potential ((km/s)^2), 0 at infinity, at
        the points (R, z), broadcast together (see vcirc2 for the other
        arguments).

        Raises
        ------
        NotImplementedError
            If the component does not give its potential.
        """
        raise NotImplementedError(
            f"the mass component '{self.type()}' does not give its "
            f"potential")


class MassSpherical(MassComponent, abc.ABC):
    """
    A spherical mass component, given by its density and its enclosed
    mass, as functions of the spherical radius r: its circular velocity
    and its forces follow exactly.
    """

    def spherical(self) -> bool:
        return True

    def gives_density(self, followed: Mapping[str, FollowedDensity]) -> bool:
        return True

    @abc.abstractmethod
    def density_spherical(
            self,
            r: np.ndarray,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        """Return its density (Msun/kpc^3) at the spherical radii r."""

    def cell_masses(
            self,
            r_edges: np.ndarray,
            b_edges: np.ndarray,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        return spherical_cell_masses(
            r_edges, b_edges,
            lambda r: self.enclosed_mass(r, params, context))

    def vcirc2(
            self,
            R: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        return spherical_vcirc2(
            R, lambda r: self.enclosed_mass(r, params, context))

    def density(
            self,
            R: npt.ArrayLike,
            z: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        return self.density_spherical(np.hypot(R, z), params, context)

    def forces(
            self,
            R: npt.ArrayLike,
            z: npt.ArrayLike,
            params: ParamValues,
            context: MassContext
    ) -> tuple[np.ndarray, np.ndarray]:
        return spherical_forces(
            R, z, lambda r: self.enclosed_mass(r, params, context))
