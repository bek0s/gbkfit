"""
The fluxes of the light of the model of an observation: of all of it,
and of each line of each of its parts (see parts).
"""

import dataclasses
from collections.abc import Collection, Mapping

import astropy.units as u
import numpy as np
from pydantic import BaseModel

import gbkfit.units
from gbkfit.grid import VelocityConvention
from gbkfit.io import Beam
from gbkfit.model import Galaxy
from gbkfit.observation import (
    GroupPlan,
    HostModelData,
    ObservationGroup,
    ObservationPixelBrightness,
    ObservationPixelMoments,
    ObservationPixelSpectra,
    ObservationSky,
)
from gbkfit.params import ParamValues

from .parts import Sight, SightPlan, emitting_components, sight_of
from .sampling import channel_velocities


__all__ = [
    'Fluxes',
    'FluxesInfo',
    'PartFlux',
    'PartFluxInfo',
    'fluxes'
]


# The observations whose light sums to a flux: of pixels on the sky
_PIXELS = (
    ObservationPixelBrightness, ObservationPixelMoments,
    ObservationPixelSpectra)


class PartFluxInfo(BaseModel):
    """
    The flux of a component (see PartFlux): its galaxy and its name
    (null without names), its line (null of a component of one, or of
    none), its flux, and its flux without the dust that dims it (null
    without dust, or if it cannot be left out).
    """
    galaxy: str | None
    component: str | None
    line: str | None
    flux: float
    undimmed: float | None


class FluxesInfo(BaseModel):
    """
    The fluxes of the light that an observation sees, summed over its
    field and its channels (see Fluxes): their unit ('' if its data have
    none), that of all of it, and those of its parts.
    """
    unit: str
    total: float
    parts: list[PartFluxInfo]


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
    sight = sight_of(plan, index, values)
    without_dust = _without_dust(plan, sight, values)
    parts = []
    for g, components in emitting_components(group, index).items():
        galaxy = group.galaxies()[g]
        for i in components:
            ratios = _line_ratios(group, observation, g, i)
            seen, *undimmed = (
                _line_fluxes(
                    SightPlan(plan, index, light.of({g: (i,)}), values),
                    ratios, measure)
                for light in (sight, without_dust) if light is not None)
            parts += [
                PartFlux(
                    galaxy.name(), galaxy.components()[i].name(), line,
                    seen[line], undimmed[0][line] if undimmed else None)
                for line in seen]
    return Fluxes(
        measure.unit, measure(plan.model_h(values)[index]), parts)


def _without_dust(
        plan: GroupPlan, sight: Sight, values: ParamValues
) -> Sight | None:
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
    return Sight(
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
        plan: SightPlan, ratios: Mapping[str, str | None] | None,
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
