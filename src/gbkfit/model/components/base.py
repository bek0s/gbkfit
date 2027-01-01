"""
The base of the components of a galaxy (Component): what a component
is made of and declares (its parts, its parameters, what it needs of
its galaxy and its links to the mass), and what the mass of its galaxy
can do with it (Followable, Bounded).
"""

import abc
import dataclasses
from collections.abc import Sequence
from typing import (
    TYPE_CHECKING, Any, ClassVar, NamedTuple, Protocol, runtime_checkable)

import numpy as np

from gbkfit.config import (
    ConfigProblem, TypedSerializable, check_name, option_names,
    report_unknown)
from gbkfit.driver import Driver
from gbkfit.params import ParamDesc, ParamValues
from ..geometries import Turn
from ..linearity import Additive, Orbits
from ._cuts import advice
from .plan import ComponentPlan, SceneTarget
from .lines import ratio_param
from .roles import Light, Opacity
from .stage import ComponentStage, ComponentState

if TYPE_CHECKING:
    from gbkfit.instrument import PSF

    from .._capabilities import Need
    from ..mass.base import FollowedDensity
    from ._nodal import TraitTable
    from ._profiles import ComponentProfiles


__all__ = [
    'Bounded',
    'Component',
    'ComponentPart',
    'ExtentCut',
    'Fading'
]


@dataclasses.dataclass(frozen=True)
class ComponentLinks:
    """
    The links of a component to the mass of its galaxy: the names of the
    mass components that follow its density (followers: by its surface
    density or its layer), whether its galaxy has mass (mass), and
    whether a mass disk follows its layer, its vertical structure
    (layer).
    """
    followers: tuple[str, ...] = ()
    mass: bool = False
    layer: bool = False

    @property
    def followed(self) -> bool:
        """Whether the mass follows its density."""
        return bool(self.followers)


class ComponentPart(NamedTuple):
    """
    A part of a type of component (see Component.parts): one of the
    options of its configurations, whose value is an item of a family or
    a list of them (e.g. its velocity traits), its radial nodes
    (see Nodes), or an option of its role (e.g. its lines); with the
    option of the height traits paired with its traits, if any
    (e.g. those of its velocity traits): one for each trait, or one that
    they all share.
    """
    option: str
    heights: str | None = None


class FrameParams(NamedTuple):
    """
    The parameters of a component that place it in a frame, by their
    names among its own (see Component.pdescs; None for those it does
    not have): its centre (x, y), its systemic velocity (vsys), and the
    orientation of its plane or axis (posa, incl).
    """
    x: str | None
    y: str | None
    vsys: str | None
    posa: str | None
    incl: str | None


class Component(TypedSerializable, abc.ABC):
    """
    A component of a galaxy: a shape (e.g. ThickDisk) with the roles of
    its type (e.g. LineThickDisk, see roles.LineRole), the light it
    emits (light) and what it removes from the light behind it
    (opacity). It needs at least one.

    Parameters
    ----------
    name : str, optional
        Its name, which prefixes its parameters in its galaxy (required
        when its galaxy has several components).

    Raises
    ------
    ValueError
        If the name is not valid (see check_name), or it has neither
        light nor opacity.
    """

    # The titles of the options of its types, those that several share
    config_titles = dict(
        name='Name',
        rnodes='Rings',
        rptraits='Density',
        rhtraits='Density heights',
        vptraits='Velocity',
        vhtraits='Velocity heights',
        dptraits='Dispersion',
        dhtraits='Dispersion heights',
        zptraits='Warps',
        sptraits='Selections',
        rstep='Ring width',
        interp='Interpolation')

    # The parts of its shape, in the order people read them (e.g. its
    # density, then its velocity), where 'light' and 'opacity' stand for
    # the parts of its role (see parts)
    shape_parts: ClassVar[tuple[ComponentPart, ...]] = (
        ComponentPart('light'), ComponentPart('opacity'))
    # The options of its role that are parts, in the place of the light
    # and of the opacity of its shape (see roles.LineRole)
    light_parts: ClassVar[tuple[str, ...]] = ()
    opacity_parts: ClassVar[tuple[str, ...]] = ()

    # Its role and its shape, the two halves of its type, with their
    # titles (e.g. 'line', 'Lines'; 'thick_disk', 'Thick disk'): those
    # of its role (see roles.LineRole) and of its shape (e.g. ThickDisk)
    role_name: ClassVar[str] = ''
    role_title: ClassVar[str] = ''
    shape_name: ClassVar[str] = ''
    shape_title: ClassVar[str] = ''

    @classmethod
    def parts(cls) -> tuple[ComponentPart, ...]:
        """
        Return its parts, in the order people read them: the options
        that it is made of (see ComponentPart), those of its shape
        (see shape_parts) with those of its role in their places, of the
        options it takes; its other options are its settings (e.g. how
        its parameters are interpolated).
        """
        roles = dict(light=cls.light_parts, opacity=cls.opacity_parts)
        options = option_names(cls)
        parts = []
        for part in cls.shape_parts:
            if part.option in roles:
                parts += [ComponentPart(name) for name in roles[part.option]]
            elif part.option in options:
                heights = part.heights if part.heights in options else None
                parts.append(part._replace(heights=heights))
        return tuple(parts)

    @classmethod
    def trait_table(cls) -> TraitTable | None:
        """
        Return the traits it takes (see TraitTable), if it is made of
        traits; None here.
        """
        return None

    def __init__(
            self,
            *,
            name: str | None,
            light: Light | None,
            opacity: Opacity | None = None
    ):
        check_name(name)
        if light is None and opacity is None:
            raise ValueError("a component needs light or opacity")
        # One density cannot be both: its light in a unit, and the
        # optical depth of its dust, of none
        if light is not None and opacity is not None \
                and opacity.dims_others():
            raise ValueError(
                "a component with light cannot be dust: its density would "
                "be both its light and the optical depth of the dust; make "
                "the dust a component of its own (its geometry can be tied "
                "to that of this one)")
        self._name = name
        self._light = light
        self._opacity = opacity

    def name(self) -> str | None:
        """Return its name, if any."""
        return self._name

    def label(self, index: int) -> str:
        """
        Return its label, as the component of the given index of its
        galaxy (e.g. in the ids of extra outputs): its name, or else its
        position (e.g. 'component0').
        """
        return f'component{index}' if self._name is None else self._name

    def mention(self, kind: str = 'component') -> str:
        """
        Return how messages mention it, as the given kind of component:
        with its name (e.g. "the disk 'gas'"), or without if it has none
        (its error path says which it is).
        """
        if self._name is None:
            return f"the {kind}"
        return f"the {kind} {self._name!r}"

    @abc.abstractmethod
    def frame_params(self) -> FrameParams:
        """Return its parameters that place it in a frame."""

    def light(self) -> Light | None:
        """Return the light it emits, if any."""
        return self._light

    def opacity(self) -> Opacity | None:
        """
        Return what it removes from the light behind it, if anything.
        """
        return self._opacity

    @abc.abstractmethod
    def needs_depth(self, spectral: bool) -> bool:
        """
        Check whether its light needs a line of sight with a depth axis.
        A thick disk always needs one. A spheroid needs one on a
        spectral axis, because its velocities change along the line of
        sight.

        Parameters
        ----------
        spectral : bool
            Whether the light is seen on a spectral axis.
        """

    @staticmethod
    def has_height() -> bool:
        """
        Check whether the components of its type extend out of a plane;
        they do here (not a thin disk or bar, nor a point).
        """
        return True

    def is_thin(self) -> bool:
        """
        Check whether it is a surface without a thickness (a thin disk
        or bar); not here.
        """
        return False

    def light_takes_state(self) -> bool:
        """
        Check whether its light alone takes its state, what its galaxy
        gives it (see ComponentStage.state). It does by default: a
        component that leaves this out is evaluated with a state that
        its light may not need, which only takes longer.
        """
        return True

    def check_psf(self, psf: PSF | None) -> None:
        """
        Check that it can be seen through the PSF of an observation
        (None without one), warning of what it sees badly (see warn;
        e.g. the light of an image already blurred by a PSF of its own,
        see traits.RPTraitImage.check_psf); nothing here.
        """

    @abc.abstractmethod
    def moves(self) -> bool:
        """
        Check whether it moves: whether it has kinematics, which a
        spectral axis sees (its lines need them; the tracer losvd sees
        the velocities of the continuum of the components that move,
        see tracers).
        """

    @abc.abstractmethod
    def pdescs(self) -> dict[str, ParamDesc]:
        """Return its parameters, by name."""

    def param_owners(self) -> dict[str, tuple[str | int, ...]]:
        """
        Return the option of its configuration that makes each of its
        parameters (see pdescs), by name, as a path of option names and
        list indices: e.g. ('vptraits', 1) for those of its second
        velocity polar trait, ('lines', 2) for the flux ratio of its
        third line, and () for those of the component itself (e.g. its
        centre). For those who show the parameters with the options that
        make them (e.g. Studio). Here, the ratios of its lines or bands,
        and () for the others.
        """
        owners: dict[str, tuple[str | int, ...]] = dict.fromkeys(
            self.pdescs(), ())
        light = self.light()
        if light is not None:
            spectrum = light.spectrum()
            for index, name in enumerate(spectrum.names()[1:], 1):
                if (param := ratio_param(name)) in owners:
                    owners[param] = (spectrum.option, index)
        return owners

    def value_problems(self, params: ParamValues) -> list[ConfigProblem]:
        """
        Return the problems of its options at the values of its
        parameters (warnings: e.g. a largest height of a disk that cuts
        its density), each at the path of its option; none here.
        """
        return []

    def images_as_maps(
            self, params: ParamValues, sky_origin: tuple[float, float]
    ) -> ParamValues:
        """
        Return the face-on light of its images (see traits.RPTraitImage)
        at the values of its parameters, as the values of free maps of
        the same cells in the place of the images (see
        traits.RPTraitMap), by the names of the maps' parameters; none
        here. sky_origin is the RA and Dec (degrees) of the origin of
        the frame of the parameters.
        """
        return {}

    def constants(self) -> dict[str, Any]:
        """
        Return the values that parameter expressions can use (e.g. the
        radial nodes of a disk), by name; none here.
        """
        return {}

    def needs(
            self, links: ComponentLinks = ComponentLinks()
    ) -> tuple[Need, ...]:
        """
        Return what it needs from its galaxy (e.g. its mass), of its
        links to the mass of the galaxy (e.g. its fluid; none before the
        galaxy links it), each of which checks itself against the galaxy
        when the galaxy is made (see Need); nothing here.
        """
        return ()

    def moved_by_mass(self) -> bool:
        """
        Check whether the mass of its galaxy gives its velocities (its
        rotation, or its orbits), not only e.g. its thickness; not here.
        """
        return False

    def linear_params(self) -> dict[str, Additive | Orbits | str]:
        """
        Return its parameters that its models can be linear in, by name,
        each with how (see Additive and Orbits), or why not
        (e.g. amplitudes of its light that its kinematics take): those
        whose elements an objective can solve rather than fit
        (see params.Solve). None by default.
        """
        return {}

    def gives_flux(self) -> bool:
        """Check whether it gives its flux (see flux); not here."""
        return False

    def flux(self, params: ParamValues, state: ComponentState | None) -> float:
        """
        Return its flux: its light over the whole sky, the same from any
        side, before any opacity dims it. It is that of its first line
        or band, in the unit of its light times arcsec^2 (as the flux of
        a point), as its galaxy emits it.

        Parameters
        ----------
        params : ParamValues
            The values of its parameters, by its own names.
        state : ComponentState, optional
            What its galaxy gives it, which its light can take
            (see light_takes_state).

        Raises
        ------
        NotImplementedError
            If it does not give its flux (see gives_flux).
        """
        raise NotImplementedError(
            f"the component '{self.type()}' does not give its flux")

    def profile_families(self) -> dict[str, tuple[float, float]]:
        """
        Return the families of its radial profiles
        (see ComponentProfiles: 'rotation', 'speed', 'dispersion',
        'density', 'orientation'), each with the range of its radii
        (arcsec), without planning them; none here.
        """
        return {}

    def profiles(self, driver: Driver) -> ComponentProfiles | None:
        """
        Return its radial profiles (see profile_families), planned on
        the given driver in float64, if it has any; none here.
        """
        return None

    def plan_stage(
            self,
            driver: Driver,
            sky_origin: tuple[float, float] | None,
            links: ComponentLinks,
            label: str
    ) -> ComponentStage | None:
        """
        Plan its part in the stage of its galaxy (see ComponentStage),
        if it takes anything from the galaxy or the mass of the galaxy
        follows it; None here (it takes nothing, and offers no density).

        Parameters
        ----------
        driver : Driver
            The driver where its part is evaluated.
        sky_origin : tuple of float, optional
            The RA and Dec (degrees) of the origin of the frame of the
            parameters of the galaxy.
        links : ComponentLinks
            Its links to the mass of the galaxy: e.g. whether the mass
            follows its density.
        label : str
            Its name, or its position (e.g. 'component0'), for messages.

        Returns
        -------
        ComponentStage or None
            Its part.
        """
        return None

    @abc.abstractmethod
    def plan(
            self,
            target: SceneTarget,
            emits: bool,
            opacity_ratios: np.ndarray | None,
            redshift: float,
            turn: Turn | None = None
    ) -> ComponentPlan:
        """
        Plan the evaluation of the component; the plan owns the memory
        it needs.

        Parameters
        ----------
        target : SceneTarget
            What the scene asks of it: the driver, the grids of the
            outputs, the floating type, what the observation sees of its
            light (see View), and the unit of the data of the
            observation, which its light is turned into from the unit of
            its light, if it has one (see _units.LineFactors and
            BandFactors; None without data: its light stays in the unit
            of its light). A plan that does not emit takes no unit.
        emits : bool
            Whether its light is evaluated (an observation sees it), or
            only its opacity.
        opacity_ratios : np.ndarray, optional
            If opacity dims its light: the ratio of the optical depth of
            each cube of opacity to that of the cube at the rest
            wavelength of each of its lines that it evaluates, in their
            order, or of its band (an array of shape (nrows, ncubes);
            see GalaxyPlan).
        redshift : float
            The redshift of its galaxy, which places its named lines on
            the spectral axis (see Lines.factors) and, with a unit, dims
            its light (see _units.line_factor).
        turn : Turn, optional
            The turn of its galaxy, if that is seen from another side
            (see Galaxy.turned). The parameters are then those before
            the turn, but for its centre, which its galaxy turns. A type
            that cannot be seen from another side raises ValueError.

        Returns
        -------
        ComponentPlan
            The plan.

        Raises
        ------
        ValueError
            If its light has a unit that cannot become that of the data
            (see _units.LineFactors and BandFactors).
        """


def dump_name(component: Component) -> dict[str, Any]:
    """Return the name option of a component: none if it has no name."""
    name = component.name()
    return dict(name=name) if name is not None else {}


def leave_thick_options(
        info: dict[str, Any], options: Sequence[str], shape: str
) -> dict[str, Any]:
    """
    Return the configuration of a thin component without the options
    that only a thick one of its shape (e.g. 'disk') takes, which are
    reported as such, not as unknown ones: an error, or in lenient mode,
    as those are, a warning.
    """
    given = [name for name in options if name in info]
    if not given:
        return info
    report_unknown(
        f"options of a thick {shape} (e.g. type: line_thick_{shape}), which "
        f"a thin {shape} does not take", given, ())
    return {name: value for name, value in info.items() if name not in given}


@runtime_checkable
class Followable(Protocol):
    """
    A component whose density the mass of its galaxy can follow (e.g. a
    disk, or a spheroid; see mass.MassComponent.followed_kind).
    """

    def followed_density(self) -> FollowedDensity:
        """
        Return what the mass can follow of its density, known when its
        galaxy is made: its kind, and whether it has a height.
        """

    def sky_gap(self) -> str | None:
        """
        Return why a mass that follows its density cannot be laid out on
        the sky, where it bends light (see GalaxyStage), if it cannot:
        e.g. rings that are not ellipses there. None if it can.
        """


class ExtentCut(NamedTuple):
    """
    What the sphere of a component cuts of its light (see Bounded): the
    option that sets the sphere (e.g. 'rmax'), the share of its light
    outside it, and a radius that holds the light (arcsec; None if one
    many times as large does not).
    """
    option: str
    share: float
    enough: float | None

    def __str__(self) -> str:
        return (f'the largest radius cuts {self.share:.0%} of the light · '
                f'{advice(self.enough)}')


@runtime_checkable
class Fading(Protocol):
    """
    A component that does not end, whose light fades out beyond its last
    node (a disk or a cone, see traits.RPTrait.tail_scale): the depth
    axis of a grid goes on for it (see DepthAxis).
    """

    def light_reach(self) -> float:
        """
        Return how far from its centre the grid has to take its light
        along the line of sight, at any inclination and any values of
        its parameters (arcsec): to where it is below 1% of that at its
        last node. 0 if it is thin: its light is not in the voxels.
        """


@runtime_checkable
class Bounded(Protocol):
    """
    A component whose density lies within a sphere around its centre, at
    any inclination (e.g. a spheroid within its rmax, the particles
    within the farthest): the depth axis of a grid holds it. Disks and
    cones do not end (see Fading).
    """

    def bounding_radius(self) -> float:
        """Return the radius of its sphere (arcsec)."""

    def extent_cut(self, params: ParamValues) -> ExtentCut | None:
        """
        Return what its sphere cuts of its light on a grid with a depth
        axis, at the values of its parameters; None if it holds all but
        1% of it.
        """

    def light_depth(self, params: ParamValues) -> float | None:
        """
        Return how deep its light is along the line of sight, at the
        values of its parameters: the length (arcsec) of a uniform
        density of the same light there (its surface density over its
        density), where half its light is. The voxels of a depth axis
        sample it as they should if they are not deeper. None if they
        do not sample a density.
        """
