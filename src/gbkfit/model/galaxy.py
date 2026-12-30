"""
Galaxies: their components and their mass, at one distance.
"""

import copy
from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Any, Self

import numpy as np
import numpy.typing as npt
from annotated_types import Gt

from gbkfit.config import (
    BasicParser, ConfigProblem, InputError, Serializable, check_name,
    check_options, config_path)
from gbkfit.cosmology import Cosmology
from gbkfit.driver import Driver, DriverHost
from gbkfit.params import ParamDesc, ParamValues
from gbkfit.utils import iterutils
from ._capabilities import Capability, Need
from ._functions import (
    GalaxyFunctions, component_function, function_names, function_radius_range)
from ._galaxy_light import GalaxyLight
from ._galaxy_plan import GalaxyPlan
from ._galaxy_stage import GalaxyStage
from ._links import MassLinks, followed_densities, link
from ._needs import check_given, galaxy_gives
from .components import component_parser
from .components.base import Component, FrameParams, Ringed
from .components.plan import DepthAxis, OpacityCubes, SceneTarget
from .distance import Distance, distance_parser
from .geometries import Turn, plane_frame
from .gravity import Gravity, GravityNewton, gravity_parser
from .linearity import Additive, Orbits
from .mass import MassComponent, MassModel, mass_component_parser


__all__ = [
    'Galaxy',
    'galaxy_parser'
]


class Galaxy(Serializable):
    """
    A galaxy: its components, and its mass at a distance. Its components
    are what observations see: each emits light (its light), removes
    light (its opacity) or both. Its mass pulls: its components with the
    velocity trait 'mass' rotate in its gravity
    (see traits.VPTraitMass), which takes its disks as concentric and
    flat (see GalaxyStage).

    Its parameters are those of its components, each prefixed by its
    name when there are several ('disk_posa', 'disk_rpt_a'), its
    distance ('distance'), its mass ('mass_{name}_*') and its gravity
    ('gravity_*'). A name prefixes them all when there are several
    galaxies (see ObservationGroup), whose order along the line of sight
    the ObservationGroup gives (see its option depth_order). Components
    that share a centre or an orientation tie their parameters
    (e.g. stars_posa: disk_posa; see ParamSpace).

    Parameters
    ----------
    components : Component or Sequence of Component, optional
        Its components; they need names when there are several. A galaxy
        of mass alone has none: observations on the sky see nothing of
        it, and its mass is for what is measured of it (e.g. its
        rotation curve; see ObservationProfile).
    mass : MassComponent or Sequence of MassComponent, optional
        Its mass: the components of its mass (disks, spheroids, point
        masses, ...; a disk can follow the density of one of its disks).
    distance : Distance, optional
        Its distance, which converts arcsec to kpc: for its mass
        (required with mass), and for the derived values (the function
        kpc_per_arcsec, see plan_functions; e.g. radii in kpc of a disk
        of an arctan curve, without mass).
    gravity : Gravity, optional
        How its mass pulls (with mass only): Newtonian by default
        (see GravityNewton).
    redshift : float, optional
        Its one redshift: for what it emits and absorbs in its rest
        frame (its named lines are at their rest wavelengths times
        1 + redshift, see Lines.factors; the dust of an image absorbs at
        the effective wavelength of its band over 1 + redshift), for its
        epoch (in the cosmology of its setup, see plan_stage) and for
        its cosmological distance (see DistanceCosmological); the
        systemic velocity of its components is the velocity offset from
        it (a relativistic radial velocity, the same on every spectral
        axis; see LinePlacement). With physical units, its light is
        dimmed by it, and by the systemic velocity of each component.
        0 by default; required (0 for none) when a component emits in
        bands with a unit and has no systemic velocity, as nothing else
        then tells how far its light is dimmed.
    name : str, optional
        Its name; required when there are several galaxies.

    Raises
    ------
    ConfigError
        If there are no components and no mass.
    ValueError
        If there are several components without names, the names or
        parameters conflict, the mass, the distance and the components
        do not go together (e.g. 'mass' velocity traits without mass, or
        a mass disk that follows no disk of the galaxy), or the redshift
        is not above -1, or missing where it is required.
    """

    config_titles = dict(
        components='Components',
        mass='Mass',
        distance='Distance',
        redshift='Redshift',
        name='Name',
        gravity='Gravity')

    def __init__(
            self,
            components: Component | Sequence[Component] = (),
            mass: MassComponent | Sequence[MassComponent] | None = None,
            distance: Distance | None = None,
            redshift: Annotated[float, Gt(-1)] | None = None,
            name: str | None = None,
            gravity: Gravity | None = None
    ):
        check_options(Galaxy.__init__, locals())
        check_name(name)
        self._redshift = redshift
        mass = iterutils.tuplify(mass)
        self._components = components = iterutils.tuplify(components)
        self._distance = distance
        # (its errors at the mass, of which it is made)
        with config_path('mass'):
            self._mass_model = mass_model = MassModel(
                mass, followed_densities(components)) if mass else None
        # As given, for its configuration; and the gravity of its mass
        self._gravity = gravity
        self._field_gravity = GravityNewton() if gravity is None else gravity
        self._params, self._links = link(
            components, distance, mass_model, gravity)
        # A cosmological distance at a redshift of 0 or below is 0 or
        # negative
        if distance is not None and distance.needs_redshift() \
                and not (redshift or 0) > 0:
            raise InputError(
                f"a cosmological distance needs the galaxy to have a "
                f"redshift above 0; it has {redshift}", ['redshift'])
        self._name = name
        self._turn: Turn | None = None

    def dump(self) -> dict[str, Any]:
        info = dict(name=self._name) if self._name is not None else {}
        if self.components():
            info.update(
                components=component_parser.dump(list(self.components())))
        if self._mass_model is not None:
            info.update(mass=mass_component_parser.dump(
                list(self._mass_model.components())))
        if self.distance() is not None:
            info.update(distance=distance_parser.dump(self.distance()))
        if self._gravity is not None:
            info.update(gravity=gravity_parser.dump(self._gravity))
        if self._redshift is not None:
            info.update(redshift=self._redshift)
        return info

    def name(self) -> str | None:
        """Return its name, if any."""
        return self._name

    def components(self) -> tuple[Component, ...]:
        """Return its components."""
        return self._components

    def absorbers(self) -> tuple[int, ...]:
        """
        Return the indices of its components whose opacity dims the
        light of the others (see Opacity.dims_others): those that every
        observation of it evaluates, besides those whose light it sees.
        """
        return tuple(
            i for i, component in enumerate(self.components())
            if component.opacity() is not None
            and component.opacity().dims_others())

    def component_param_names(
            self, index: int, mapping: Mapping[str, str] | None = None
    ) -> dict[str, str]:
        """
        Return the names of the parameters of its component of the given
        index among its parameters, by the names of the component; or
        among those of a group of galaxies, of the mapping of its
        parameters to theirs (e.g. ObservationGroup.mappings).
        """
        names = self._params.mappings[index]
        if mapping is None:
            return names
        return {param: mapping[name] for param, name in names.items()}

    def component_values(
            self, index: int, params: ParamValues
    ) -> ParamValues:
        """
        Return the values of the parameters of its component of the
        given index, by the names of the component, from those of the
        galaxy (see component_param_names).
        """
        return {
            param: params[name]
            for param, name in self.component_param_names(index).items()}

    def component_frame_params(
            self, index: int, mapping: Mapping[str, str] | None = None
    ) -> FrameParams:
        """
        Return the parameters that place its component of the given
        index in a frame (see Component.frame_params), by their names
        among its parameters, or among those of a group of galaxies
        (see component_param_names).
        """
        names = self.component_param_names(index, mapping)
        return FrameParams(*(
            None if own is None else names[own]
            for own in self._components[index].frame_params()))

    def turn_to(
            self, params: ParamValues, posa: float, incl: float
    ) -> Turn | None:
        """
        Return the turn of the galaxy after which its reference plane is
        at the given orientation, e.g. to see the galaxy face-on (see
        turned). The reference plane is the first ring of the first
        component that has an orientation.

        Parameters
        ----------
        params : ParamValues
            The values of the parameters of the galaxy.
        posa, incl : float
            The position angle and the inclination of the reference
            plane after the turn (degrees).

        Returns
        -------
        Turn or None
            The turn. None if no component has an orientation.
        """
        frame = self._reference_frame()
        if frame is None:
            return None
        reference = plane_frame(*(
            np.ravel(params[name])[0] for name in (frame.posa, frame.incl)))
        # A frame turns the sky to the plane
        return Turn(plane_frame(posa, incl).T @ reference)

    def turned(self, turn: Turn) -> Self:
        """
        Return the galaxy as it is seen after a turn as a rigid body
        about its centre. All its rings, patterns and motions turn with
        it.

        It has the same parameters, with the same values: those of the
        side that the galaxy is on the sky. The turn is for the values
        that it was made from (see turn_to): when the orientation of the
        reference plane changes, make a new one.

        The turn is not an option of the galaxy, and dump leaves it out.
        A turned galaxy cannot be a lens, and observations cannot see
        the velocities of its stars on orbits with solved weights. The
        depths of centres that differ (of rings or of components) are
        lost, which only changes how dust and self-absorption dim them.

        Parameters
        ----------
        turn : Turn
            The turn, from the side of its parameters.
        """
        galaxy = copy.copy(self)
        galaxy._turn = turn
        return galaxy

    def turn(self) -> Turn | None:
        """Return the turn after which it is seen, if any."""
        return self._turn

    def seen_values(self, index: int, params: ParamValues) -> ParamValues:
        """
        Return the values of the parameters of its component of the
        given index for its evaluation (see component_values): with its
        centre after the turn of the galaxy, if any (see turned).
        """
        values = self.component_values(index, params)
        if self._turn is None:
            return values
        frame = self._components[index].frame_params()
        centre = self._reference_frame() or self.component_frame_params(0)
        x0, y0 = (np.ravel(params[name])[0] for name in (centre.x, centre.y))
        x, y, _ = self._turn.vectors(
            np.asarray(values[frame.x]) - x0,
            np.asarray(values[frame.y]) - y0, 0)
        return dict(values) | {frame.x: x0 + x, frame.y: y0 + y}

    def _reference_frame(self) -> FrameParams | None:
        """
        Return the parameters that place its first component with an
        orientation (see component_frame_params), if any.
        """
        frames = map(self.component_frame_params, range(len(self._components)))
        return next(
            (frame for frame in frames if frame.posa is not None), None)

    def links(self) -> MassLinks:
        """
        Return the links of its components and its mass (see MassLinks;
        none without mass).
        """
        return self._links

    def param_owners(self) -> dict[str, tuple[str | int, ...]]:
        """
        Return the option of its configuration that makes each of its
        parameters, by name, as a path of option names and list indices
        (see Component.param_owners): e.g. ('components', 0, 'vptraits',
        1), ('mass', 1) or ('distance',). For those who show the
        parameters with the options that make them.
        """
        owners: dict[str, tuple[str | int, ...]] = dict.fromkeys(
            self.pdescs(), ())
        for index, component in enumerate(self.components()):
            names = self.component_param_names(index)
            for name, option in component.param_owners().items():
                owners[names[name]] = ('components', index, *option)
        if (mass_model := self.mass_model()) is not None:
            for index, names in enumerate(mass_model.mappings()):
                owners.update(dict.fromkeys(names.values(), ('mass', index)))
            owners.update(dict.fromkeys(
                self.gravity().pdescs(), ('gravity',)))
        if self.distance() is not None:
            owners.update(dict.fromkeys(
                self.distance().pdescs(), ('distance',)))
        return owners

    def value_problems(self, params: ParamValues) -> list[ConfigProblem]:
        """
        Return the problems of the options of its components at the
        values of its parameters (see Component.value_problems), each at
        the path of its option in the galaxy.
        """
        return [
            problem._replace(path=['components', index, *problem.path])
            for index, component in enumerate(self.components())
            for problem in component.value_problems(
                self.component_values(index, params))]

    def linear_params(self) -> dict[str, Additive | Orbits | str]:
        """
        Return the parameters of its components that its models can be
        linear in (see Component.linear_params), by their names in the
        galaxy, each with how, or why not: also when a mass follows the
        light of their component, whose amplitudes then move its
        gravity.
        """
        followed = self._links.followed
        params: dict[str, Additive | Orbits | str] = {}
        for i, component in enumerate(self.components()):
            names = self.component_param_names(i)
            for param, form in component.linear_params().items():
                if isinstance(form, Additive) \
                        and component.name() in followed:
                    form = (f"a mass follows the light of the component "
                            f"{component.name()!r}")
                params[names[param]] = form
        return params

    def mass_model(self) -> MassModel | None:
        """Return its mass, as a mass model, if any."""
        return self._mass_model

    def placed(self) -> tuple[int, ...]:
        """
        Return the indices of its components that are where its mass is:
        those that its mass moves or holds up (that need it,
        see Component.needs) or follows (see MassLinks). The gravity
        takes them at one centre, and in one plane those that it
        follows, which are those of its mass on the sky where it is laid
        out there (see GalaxyStage); the mass components that follow
        them lie on them on the sky. None without mass.
        """
        if self._mass_model is None:
            return ()
        links = self._links
        return tuple(
            i for i, component in enumerate(self._components)
            if component.name() in links.followed
            or component.needs(links.of(component)))

    def gives(self) -> dict[Capability, str | None]:
        """
        Return what the galaxy gives what needs it (see Capability): of
        each capability, None if it gives it, or else why not. What its
        mass, its distance and its gravity give (see Gravity.gives), and
        the bending of light by its mass only if it can lay out its mass
        on the sky (see GalaxyStage): at its distance, if the rings of
        the components of rings that its mass follows are ellipses on
        the sky (see Ringed).
        """
        gives = galaxy_gives(
            self._mass_model, self.gravity(), self._distance is not None)
        if gives[Capability.LENSING] is None:
            gives[Capability.LENSING] = self._sky_gap()
        return gives

    def _sky_gap(self) -> str | None:
        """
        Return why the galaxy, of mass and a gravity that bends light as
        its mass (see gives), cannot lay out its mass on the sky, if it
        cannot; None if it can.
        """
        if self._distance is None:
            return "it has no distance, at which its mass lies on the sky"
        followed = self._links.followed
        for component in self._components:
            if component.name() in followed \
                    and isinstance(component, Ringed) \
                    and (gap := component.rings_gap()) is not None:
                return (
                    f"its mass lies on the rings of the components that it "
                    f"follows, but {gap}")
        return None

    def check_needs(self, needs: Iterable[Need]) -> None:
        """
        Check that the galaxy gives what something outside it needs of
        it (e.g. a lens of its mass, see gbkfit.lensing; see gives).

        Parameters
        ----------
        needs : Iterable of Need
            The needs.

        Raises
        ------
        ValueError
            If it does not give one, saying what needs it and why not.
        """
        check_given(needs, self.gives(), self._mass_model)

    def components_use_mass(self) -> bool:
        """
        Check whether its components use its mass: whether any needs
        anything of it (see Component.needs: e.g. 'mass' velocity
        traits, or a vertical equilibrium). Observations of profiles of
        its functions and derived values can use it too
        (see ObservationProfile and ParamSpace).
        """
        return any(cmp.needs() for cmp in self._components)

    def moved_by_mass(self) -> tuple[int, ...]:
        """
        Return the indices of its components whose velocities its mass
        gives (see Component.moved_by_mass): the others move as their
        own traits say, whatever its mass is.
        """
        return tuple(
            i for i, component in enumerate(self._components)
            if component.moved_by_mass())

    def distance(self) -> Distance | None:
        """Return its distance, if given."""
        return self._distance

    def gravity(self) -> Gravity:
        """Return the gravity of its mass (Newtonian if not given)."""
        return self._field_gravity

    def redshift(self) -> float:
        """Return its redshift (0 if not given)."""
        return 0.0 if self._redshift is None else self._redshift

    def redshift_given(self) -> bool:
        """
        Check whether its redshift is given (see redshift: 0 if not),
        which the light of a continuum with a unit needs, when seen
        without a systemic velocity of its own (see tracers).
        """
        return self._redshift is not None

    def pdescs(self) -> dict[str, ParamDesc]:
        """Return its parameters, by name (see the class)."""
        return self._params.pdescs

    def sky_pdescs(self) -> dict[str, ParamDesc]:
        """
        Return the parameters of where its mass is on the sky
        (see MassModel.place_pdescs; none without mass), by name, which
        it has besides its own (see pdescs) where its mass is laid out
        on the sky: those who lay it out give them (e.g. a group of a
        lens of its mass, see ObservationGroup), and its stage reads
        them (see plan_stage: sky_mass).
        """
        if self._mass_model is None:
            return {}
        return self._mass_model.place_pdescs()

    def constants(self) -> dict[str, Any]:
        """
        Return the values that parameter expressions can use: its
        redshift ('redshift'), and those of its components (e.g. the
        radial nodes of its disks, prefixed as their parameters).
        """
        constants, _ = iterutils.merge_with_prefixes(
            [cmp.constants() for cmp in self._components],
            list(self._params.prefixes))
        return dict(redshift=self.redshift()) | constants

    def plan_stage(
            self,
            sky_origin: tuple[float, float] | None = None,
            driver: Driver | None = None,
            cosmology: Cosmology | None = None,
            sky_mass: bool = False
    ) -> GalaxyStage:
        """
        Plan the stage of the galaxy on a driver, in float64, evaluated
        once for all the observations of it: its mass, and what it gives
        its components (e.g. the circular velocity of its mass at the
        radii of the components it moves; see GalaxyStage), which its
        plans on the grids of observations take.

        Parameters
        ----------
        sky_origin : tuple of float, optional
            The RA and Dec (degrees) of the origin of the frame of its
            parameters (see ObservationGroup), which its image traits
            need (see traits.RPTraitImage).
        driver : Driver, optional
            The driver where its components sample their profiles (the
            rest of the stage runs on the host); the host by default.
        cosmology : Cosmology, optional
            The cosmology of its setup: of its epoch, its redshift
            (e.g. the overdensities that define the masses of its
            halos), and of its cosmological distance; Planck18 by
            default, as of a galaxy on its own
            (see gbkfit.cosmology.DEFAULT).
        sky_mass : bool, optional
            Whether its stage lays out its mass on the sky, for the
            lenses of its mass (see GalaxyState.sky); not by default.

        Returns
        -------
        GalaxyStage
            The plan.

        Raises
        ------
        ValueError
            If it has image traits, but there is no sky origin, or its
            mass takes the cosmic baryon fraction, which the cosmology
            lacks; or with sky_mass, if it cannot lay out its mass on
            the sky (see GalaxyStage).
        """
        return GalaxyStage(
            self, _or_host(driver), sky_origin, cosmology, sky_mass)

    def plan_functions(
            self,
            sky_origin: tuple[float, float] | None = None,
            driver: Driver | None = None,
            cosmology: Cosmology | None = None
    ) -> GalaxyFunctions:
        """
        Plan the functions of the galaxy on a driver, in float64, for
        the derived values of its parameters (see ParamSpace): the
        circular velocity of its mass, and the rotation and dispersion
        of its disks, at any radius (see GalaxyFunctions). They have
        their own stage and plans, apart from those of its evaluations.

        Parameters
        ----------
        sky_origin : tuple of float, optional
            The RA and Dec (degrees) of the origin of the frame of its
            parameters, which its image traits need (see plan_stage).
        driver : Driver, optional
            The driver where its components sample their profiles
            (see plan_stage); the host by default.
        cosmology : Cosmology, optional
            The cosmology of its setup (see plan_stage).

        Returns
        -------
        GalaxyFunctions
            The functions.

        Raises
        ------
        ValueError
            If it has image traits, but there is no sky origin, or its
            mass takes the cosmic baryon fraction, which the cosmology
            lacks.
        """
        return GalaxyFunctions(self, _or_host(driver), sky_origin, cosmology)

    def plan_light(
            self,
            sky_origin: tuple[float, float] | None = None,
            driver: Driver | None = None,
            cosmology: Cosmology | None = None,
            dtype: npt.DTypeLike = np.float32
    ) -> GalaxyLight:
        """
        Plan the light of the galaxy alone, without an observation, on
        any grid (see GalaxyLight): e.g. for a picture of the galaxy in
        three dimensions. The light has its own stage and plans, apart
        from those of its evaluations.

        Parameters
        ----------
        sky_origin : tuple of float, optional
            The RA and Dec (degrees) of the origin of the frame of its
            parameters, which its image traits need (see plan_stage).
        driver : Driver, optional
            The driver that evaluates the light; the host by default.
        cosmology : Cosmology, optional
            The cosmology of its setup (see plan_stage).
        dtype : dtype_like, optional
            The floating type of the light.

        Returns
        -------
        GalaxyLight
            The plan.

        Raises
        ------
        ValueError
            If it has image traits, but there is no sky origin, or its
            mass takes the cosmic baryon fraction, which the cosmology
            lacks.
        """
        return GalaxyLight(
            self, _or_host(driver), sky_origin, cosmology, dtype)

    def function_names(self) -> tuple[str, ...]:
        """
        Return the names of the functions of the galaxy
        (see plan_functions), without planning them.
        """
        return function_names(self)

    def component_function(self, index: int, family: str) -> str | None:
        """
        Return the name of the function of a family of profiles
        (e.g. 'rotation') of its component of the given index
        (see plan_functions: e.g. 'rotation_gas'), or None if it has
        none.
        """
        return component_function(self, index, family)

    def function_radius_range(
            self, name: str
    ) -> tuple[float, float] | None:
        """
        Return the range of the radii (arcsec) of the function of a disk
        of the name (e.g. rotation_gas), from its centre on, without
        planning it; None for its other functions, of any radius.
        """
        return function_radius_range(self, name)

    def plan(
            self,
            target: SceneTarget,
            emitters: Sequence[int],
            cubes: OpacityCubes,
            depth: DepthAxis | None
    ) -> GalaxyPlan:
        """
        Plan the evaluation of the galaxy on the grid of an observation.

        Parameters
        ----------
        target : SceneTarget
            What the scene of the observation asks of it: the driver,
            the grids, the floating type, the lines or the band, the
            unit of the data, which the light of its components takes
            (see Component.plan), and the spectral smoothing of the
            instrument (see LineResolution).
        emitters : Sequence of int
            The indices of the components whose light is evaluated (the
            opacity of all those with opacity is).
        cubes : OpacityCubes
            How the cubes of opacity of the observation hold its dust,
            and the dust that dims its light (see opacity_cubes).
        depth : DepthAxis, optional
            The axis along the line of sight; none for a galaxy
            evaluated on the plane of the sky.

        Returns
        -------
        GalaxyPlan
            The plan.
        """
        return GalaxyPlan(self, target, emitters, cubes, depth)


galaxy_parser = BasicParser(Galaxy)


def _or_host(driver: Driver | None) -> Driver:
    """Return the driver, or the host driver if None."""
    if driver is not None:
        return driver
    return DriverHost()
