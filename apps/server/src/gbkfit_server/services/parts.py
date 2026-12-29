"""
The parts of the model of an observation: the galaxies and the
components whose light it sees, each as the observation sees its light
alone, through the same instrument, dust and lenses, and the flux of
each.

The light of a part is dimmed by all the dust that the observation sees
(of its galaxy and of the galaxies in front of it), so that the parts
sum to the whole: the option seen of a group (see ObservationGroup),
which leaves out the dust of the galaxies it does not name, gives the
light of a galaxy as if it were alone.
"""

import dataclasses
from collections.abc import Collection, Mapping
from typing import Any, NamedTuple

import astropy.units as u
import numpy as np

import gbkfit.units
from gbkfit.grid import VelocityConvention
from gbkfit.io import Beam
from gbkfit.model import Galaxy, Reference, SceneState
from gbkfit.observation import (
    GroupPlan,
    HostModelData,
    ObservationGroup,
    ObservationPixelBrightness,
    ObservationPixelMoments,
    ObservationPixelSpectra,
    ObservationSky,
    SeenGalaxies,
    models_to_host,
)
from gbkfit.params import ParamValues

from .observations import channel_velocities


# The observations whose light sums to a flux: of pixels on the sky
_PIXELS = (
    ObservationPixelBrightness, ObservationPixelMoments,
    ObservationPixelSpectra)


class Part(NamedTuple):
    """
    A part of the model of an observation: a galaxy that it sees, or a
    component of one whose light it sees, by their indices in its group
    (component None: the galaxy), with its name, as the option seen of a
    group names it ('north', 'north.wind', or of one galaxy, 'wind').
    """
    name: str
    galaxy: int
    component: int | None


@dataclasses.dataclass
class PartFlux:
    """
    The flux of a line of a component (see Fluxes): the galaxy and the
    component, by name (None without one), the line (None of a component
    of one line, or of none), its flux, and its flux without the dust
    that dims it (None if there is no dust, or it cannot be left out).
    """
    galaxy: str | None
    component: str | None
    line: str | None
    flux: float
    undimmed: float | None


@dataclasses.dataclass
class Fluxes:
    """
    The fluxes of the light that an observation sees, summed over its
    field (and its channels): of all of it, and of each line of each
    component; and their unit ('' if its data have none).
    """
    unit: str
    total: float
    parts: list[PartFlux]


def parts_of(group: ObservationGroup, index: int) -> list[Part]:
    """
    Return the parts of the model of the observation of the given index
    that can be told apart: the galaxies it sees, if several, and the
    components of each whose light it sees, if several; none of a model
    of one part.
    """
    emitters = _emitters(group, index)
    several = len(emitters) > 1
    parts = []
    for g, components in emitters.items():
        galaxy = group.galaxies()[g]
        if several:
            parts.append(Part(group.galaxy_label(g), g, None))
        if len(components) > 1:
            prefix = f'{group.galaxy_label(g)}.' if several else ''
            parts += [
                Part(prefix + galaxy.components()[i].label(i), g, i)
                for i in components]
    return parts


def part_model(
        plan: GroupPlan, index: int, part: Part, values: ParamValues
) -> HostModelData:
    """
    Return the model of the observation of the given index of a planned
    group with the light of a part of it alone, at the values of the
    parameters of the group.
    """
    components = _emitters(plan.group(), index)[part.galaxy] \
        if part.component is None else (part.component,)
    sight = _sight(plan, index, values)
    return _SightPlan(
        plan, index, sight.of({part.galaxy: components}), values).model()


def fluxes(
        plan: GroupPlan, index: int, values: ParamValues
) -> Fluxes | None:
    """
    Return the fluxes of the light that the observation of the given
    index of a planned group sees (see Fluxes), at the values of the
    parameters of the group; None of an observation without pixels on
    the sky, or without data of light (e.g. of velocities).
    """
    group = plan.group()
    observation = group.observations()[index]
    if not isinstance(observation, _PIXELS) or not observation.light_items():
        return None
    measure = _Measure(observation)
    sight = _sight(plan, index, values)
    without_dust = _without_dust(plan, sight, values)
    parts = []
    for g, components in _emitters(group, index).items():
        galaxy = group.galaxies()[g]
        for i in components:
            ratios = _line_ratios(group, observation, g, i)
            seen, *undimmed = (
                _line_fluxes(
                    _SightPlan(plan, index, light.of({g: (i,)}), values),
                    ratios, measure)
                for light in (sight, without_dust) if light is not None)
            parts += [
                PartFlux(
                    galaxy.name(), galaxy.components()[i].name(), line,
                    seen[line], undimmed[0][line] if undimmed else None)
                for line in seen]
    return Fluxes(
        measure.unit, measure(plan.model_h(values)[index]), parts)


def _emitters(
        group: ObservationGroup, index: int
) -> dict[int, tuple[int, ...]]:
    """
    Return the components whose light the observation of the given index
    of a group sees, by the galaxy they are of (indices in the group);
    none of an observation that is not on the sky.
    """
    observation = group.observations()[index]
    if not isinstance(observation, ObservationSky):
        return {}
    view = observation.view()
    emitters = {}
    for g, chosen in zip(
            group.seen_galaxies(index), group.seen_by(index).components,
            strict=True):
        components = group.galaxies()[g].components()
        seen = tuple(
            i for i, component in enumerate(components)
            if (light := component.light()) is not None
            and view.sees(light, component.moves())
        ) if chosen is None else chosen
        if seen:
            emitters[g] = seen
    return emitters


@dataclasses.dataclass(frozen=True)
class _Sight:
    """
    What an observation sees (see SeenGalaxies), with its galaxies in
    the state of an evaluation (see SceneState), and of each of them,
    its index in the group and the indices there of its components.
    """
    seen: SeenGalaxies
    state: SceneState
    galaxies: tuple[int, ...]
    components: tuple[tuple[int, ...], ...]

    def of(self, emitters: Mapping[int, Collection[int]]) -> _Sight:
        """
        Return it with the light of some components alone, by the galaxy
        they are of (indices in the group): without the planes behind
        that light, which do not change it, and which lenses would bend
        for nothing (see SeenGalaxies).
        """
        chosen = tuple(
            tuple(own.index(i) for i in emitters.get(g, ()))
            for g, own in zip(self.galaxies, self.components, strict=True))
        planes = list(self.seen.planes)
        while not any(chosen[k] for k in planes[-1].galaxies):
            planes.pop()
        kept = sorted(k for plane in planes for k in plane.galaxies)

        def of_kept(items: tuple) -> tuple:
            return tuple(items[k] for k in kept)
        return _Sight(
            self.seen._replace(
                galaxies=of_kept(self.seen.galaxies),
                components=of_kept(chosen),
                mappings=of_kept(self.seen.mappings),
                labels=of_kept(self.seen.labels),
                planes=tuple(
                    plane._replace(galaxies=tuple(
                        kept.index(k) for k in plane.galaxies))
                    for plane in planes)),
            self.state._replace(galaxies=of_kept(self.state.galaxies)),
            of_kept(self.galaxies), of_kept(self.components))


def _sight(
        plan: GroupPlan, index: int, values: ParamValues
) -> _Sight:
    """
    Return what the observation of the given index of a planned group
    sees (see _Sight), at the values of the parameters of the group.
    """
    group = plan.group()
    seen = group.seen_by(index)
    return _Sight(
        seen, plan.scene_state(index, plan.galaxy_states(values)),
        group.seen_galaxies(index),
        tuple(tuple(range(len(g.components()))) for g in seen.galaxies))


def _without_dust(
        plan: GroupPlan, sight: _Sight, values: ParamValues
) -> _Sight | None:
    """
    Return what an observation sees without the dust of its galaxies,
    at the values of the parameters of the group; None if they have
    none, or a galaxy cannot be without its dust (e.g. nothing but dust,
    or whose mass follows it).
    """
    if not any(galaxy.absorbers() for galaxy in sight.seen.galaxies):
        return None
    group = plan.group()
    galaxies, mappings, states, components = [], [], [], []
    for galaxy, mapping, state, g in zip(
            sight.seen.galaxies, sight.seen.mappings, sight.state.galaxies,
            sight.galaxies, strict=True):
        kept = tuple(
            i for i in range(len(galaxy.components()))
            if i not in galaxy.absorbers())
        if galaxy.absorbers():
            try:
                galaxy = _of_components(galaxy, kept)
            except ValueError:
                return None
            mapping = {name: mapping[name] for name in galaxy.pdescs()}
            state = galaxy.plan_stage(
                group.sky_origin(), plan.galaxy_drivers()[g],
                group.cosmology()
            ).evaluate(
                {own: values[name] for own, name in mapping.items()}, None)
        galaxies.append(galaxy)
        mappings.append(mapping)
        states.append(state)
        components.append(kept)
    return _Sight(
        sight.seen._replace(
            galaxies=tuple(galaxies), mappings=tuple(mappings)),
        sight.state._replace(galaxies=tuple(states)),
        sight.galaxies, tuple(components))


def _of_components(galaxy: Galaxy, components: Collection[int]) -> Galaxy:
    """
    Return a galaxy with some of its components alone, by index. Raises
    ValueError if it cannot be without the others.
    """
    mass = galaxy.mass_model()
    return Galaxy(
        [galaxy.components()[i] for i in components],
        None if mass is None else mass.components(), galaxy.distance(),
        galaxy.redshift() if galaxy.redshift_given() else None,
        galaxy.name(), None if mass is None else galaxy.gravity())


class _SightPlan:
    """
    The plan of an observation, on its driver, of the light of what it
    sees of a planned group (see _Sight.of), at the values of the
    parameters of the group.
    """

    def __init__(
            self, plan: GroupPlan, index: int, sight: _Sight,
            values: ParamValues
    ):
        self._group = plan.group()
        self._index = index
        self._driver = plan.observation_drivers()[index]
        self._state = sight.state
        self._values = values
        self._plan = self._group.observations()[index].plan(
            self._driver, sight.seen, _reference(plan))

    def model(self, **changes: Any) -> HostModelData:
        """
        Return its model, on the host, at its values, but those given by
        name (of parameters of its light).
        """
        values = self._group.moved(self._index, {**self._values, **changes})
        model = self._plan.evaluate(values, self._state, None)
        return models_to_host([model], [self._driver])[0]


def _reference(plan: GroupPlan) -> Reference | None:
    """
    Return the reference that the plans of the observations of a planned
    group take (see GroupPlan.reference), if it has one.
    """
    values, group = plan.reference(), plan.group()
    if values is None:
        return None
    lensing = group.lensing_galaxies()
    states = plan.galaxy_states(values) if lensing else ()
    return Reference(values, {
        name: sky for g in lensing
        if (name := group.galaxies()[g].name()) is not None
        and (sky := states[g].sky) is not None})


def _line_ratios(
        group: ObservationGroup, observation: ObservationSky, galaxy: int,
        component: int
) -> dict[str, str | None] | None:
    """
    Return the parameter of the group of the flux ratio of each line of
    a component that an observation sees (None for the first of the
    component, whose flux is that of the component), by the name of the
    line; None if it does not see several.
    """
    own = group.galaxies()[galaxy]
    light = own.components()[component].light()
    lines = None if light is None else light.lines()
    if lines is None or lines.items() is None:
        return None
    seen = lines.select(observation.tracer().line_names())
    if len(seen) < 2:
        return None
    names = own.component_param_names(component, group.mappings()[galaxy])
    ratios = {k: lines.ratio_name(k) for k in seen}
    return {
        lines.names()[k]: None if ratio is None else names[ratio]
        for k, ratio in ratios.items()}


def _line_fluxes(
        plan: _SightPlan, ratios: Mapping[str, str | None] | None,
        measure: _Measure
) -> dict[str | None, float]:
    """
    Return the flux of each line of the light of a component, by name
    (see _line_ratios; None, of all its light, without several): of a
    line of a ratio, what its light loses without the line; of the
    first, the rest.
    """
    total = measure(plan.model())
    if ratios is None:
        return {None: total}
    found = {
        line: total - measure(plan.model(**{ratio: 0.0}))
        for line, ratio in ratios.items() if ratio is not None}
    rest = total - sum(found.values())
    return {line: found.get(line, rest) for line in ratios}


class _Measure:
    """
    The flux of a model of an observation of pixels (see _PIXELS): the
    sum of its light over the field, times the solid angle of a pixel of
    light per solid angle, or over that of the beam of light per beam;
    and of a cube, over the velocity of its channels (e.g. Jy km/s), or
    their wavelength, for light per wavelength (e.g. erg/s/cm2).

    Attributes
    ----------
    unit : str
        The unit of the fluxes; '' if the light has none (the flux is
        then the sum of the values).
    """

    def __init__(self, observation: ObservationSky):
        [self._item] = observation.light_items()
        unit, beam = observation.model_unit(self._item)
        self._factor: float | np.ndarray = 1.0
        self.unit = ''
        if unit is None:
            return
        self._factor, unit = _per_pixel(observation, unit, beam)
        if observation.grid().spectral_axis is not None:
            widths, width_unit = _channel_widths(observation, unit)
            self._factor = self._factor * widths
            unit = unit * width_unit
        self.unit = str(unit)

    def __call__(self, model: HostModelData) -> float:
        """Return the flux of a model (0 of pixels without a value)."""
        data = model[self._item].data
        # Of an image, or of each channel (the first axis of a cube)
        sums = np.nansum(data, axis=(-2, -1), dtype=float)
        return float(np.sum(sums * self._factor))


def _per_pixel(
        observation: ObservationSky, unit: u.UnitBase, beam: Beam | None
) -> tuple[float | np.ndarray, u.UnitBase]:
    """
    Return what makes light of a unit (and a beam, of a unit per beam)
    the flux of a pixel of an observation: a factor, or one for each of
    its channels, and the unit of the flux. (A brightness temperature,
    e.g. K, becomes K arcsec2.)
    """
    dx, dy = observation.step()[:2]
    area = u.Quantity(abs(dx * dy), u.arcsec ** 2)
    per = gbkfit.units.spatial_unit(unit)
    if per == u.beam and beam is not None:
        return (
            area.value / _beam_areas(observation, beam), unit * u.beam)
    if per == u.sr:
        if unit.is_equivalent(u.K):
            return area.value, unit * u.arcsec ** 2
        angle = next(
            (base for base in unit.bases if base.is_equivalent(u.rad)), None)
        solid = u.sr if angle is None else angle ** 2
        return area.to(solid).value, unit * solid
    return 1.0, unit * u.pix if per == u.pix else unit


def _beam_areas(
        observation: ObservationSky, beam: Beam) -> float | np.ndarray:
    """
    Return the solid angle of a beam (arcsec^2) of the light of an
    observation: one, or that at each of its channels.
    """
    if beam.spectral is None:
        return beam.area()
    areas, spectral = np.asarray(beam.area()), beam.spectral
    convention, velocities, _ = _channels(observation)
    known = np.asarray(
        spectral.to(u.km / u.s).value
        if u.get_physical_type(spectral) == 'speed'
        else convention.velocity_at(spectral.to(u.Hz, u.spectral()).value))
    order = np.argsort(known)
    return np.interp(velocities, known[order], areas[order])


def _channel_widths(
        observation: ObservationSky, unit: u.UnitBase
) -> tuple[float | np.ndarray, u.UnitBase]:
    """
    Return the width of the channels of an observation of a cube of
    light of a unit, one or one for each, and its unit: of light per
    wavelength, in the wavelength of its unit; else in km/s.
    """
    convention, velocities, step = _channels(observation)
    if not unit.is_equivalent(u.erg / u.s / u.cm ** 2 / u.Angstrom):
        return step, u.km / u.s
    widths = convention.wavelength(velocities + step / 2) \
        - convention.wavelength(velocities - step / 2)
    length = next(
        (base for base, power in zip(unit.bases, unit.powers, strict=True)
         if power == -1 and base.is_equivalent(u.m)), u.Angstrom)
    return (np.abs(widths) * u.m).to_value(length), length


def _channels(
        observation: ObservationSky
) -> tuple[VelocityConvention, np.ndarray, float]:
    """
    Return the convention of the velocities of the channels of a planned
    observation of a cube, those velocities, and the width of the
    channels (km/s).
    """
    axis = observation.spectral()
    assert axis is not None
    velocities, step = channel_velocities(axis), axis.step()
    assert velocities is not None and step is not None
    return (
        VelocityConvention.of(observation.grid().coords.spectral), velocities,
        abs(step))
