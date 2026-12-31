"""
The light of a model as an observation sees it (see Light): the flux of
the whole model, and of each line of each component.
"""

from collections.abc import Collection, Mapping

import astropy.units as u
import numpy as np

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
from gbkfit_server.model import Model, Unit

from .parts import (
    Sight,
    SightPlan,
    emitting_components,
    sight_of,
    without_background,
)
from .sampling import channel_velocities


__all__ = [
    'Light',
    'PartLight',
    'light_of'
]


# The observations whose light can be summed to a flux
_PIXELS = (
    ObservationPixelBrightness, ObservationPixelMoments,
    ObservationPixelSpectra)


class PartLight(Model):
    """The light of a line of a component of a galaxy."""
    galaxy: str | None
    """null if the galaxy has no name."""
    component: str | None
    """null if the component has no name."""
    line: str | None
    """
    null if the observation sees only one line of the component, or if
    the component has no lines.
    """
    flux: float
    unattenuated_flux: float | None
    """
    The flux without the dust that dims it. null if there is no dust, or
    if the galaxy cannot be evaluated without its dust.
    """


class Light(Model):
    """
    The light of a model that an observation sees. A flux is the sum
    over the field and the channels of the observation.
    """
    unit: Unit
    """
    The unit of the fluxes. null if the light has no unit. A flux is
    then the sum of the values.
    """
    total: float | None
    """
    The flux of the galaxies of the model. null if the observation has
    no light in pixels.
    """
    parts: tuple[PartLight, ...]
    """The light of each line of each component."""


def light_of(plan: GroupPlan, index: int, values: ParamValues) -> Light:
    """
    Return the light that an observation of a group sees.

    Parameters
    ----------
    plan : GroupPlan
        The plan of the group.
    index : int
        The index of the observation in the group.
    values : dict
        The values of the parameters of the group.
    """
    group = plan.group()
    observation = group.observations()[index]
    if not isinstance(observation, _PIXELS) or not observation.light_items():
        return Light(unit=None, total=None, parts=())
    measure = _Measure(observation)
    sight = sight_of(plan, index, values)
    without_dust = _without_dust(plan, sight, values)
    parts = []
    for g, components in emitting_components(group, index).items():
        galaxy = group.galaxies()[g]
        for i in components:
            ratios = _line_ratios(group, observation, g, i)
            seen, *unattenuated = (
                _line_fluxes(
                    SightPlan(plan, index, light.of({g: (i,)}), values),
                    ratios, measure)
                for light in (sight, without_dust) if light is not None)
            parts += [
                PartLight(
                    galaxy=galaxy.name(),
                    component=galaxy.components()[i].name(), line=line,
                    flux=seen[line], unattenuated_flux=unattenuated[0][line]
                    if unattenuated else None)
                for line in seen]
    return Light(
        unit=measure.unit, total=measure(plan.model_h(
            without_background(observation, values))[index]),
        parts=tuple(parts))


def _without_dust(
        plan: GroupPlan, sight: Sight, values: ParamValues
) -> Sight | None:
    """
    Return a sight without the dust of its galaxies. Return None if the
    galaxies have no dust. Also return None if a galaxy cannot be made
    without its dust, e.g. because it has nothing else, or because its
    mass depends on the dust.

    Parameters
    ----------
    plan : GroupPlan
        The plan of the group.
    sight : Sight
        The sight with the dust.
    values : dict
        The values of the parameters of the group.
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
    Return a galaxy with only some of its components, which are given by
    their indices.

    Raises
    ------
    ValueError
        If the galaxy cannot be made without the other components.
    """
    mass = galaxy.mass_model()
    return Galaxy(
        [galaxy.components()[i] for i in components],
        None if mass is None else mass.components(), galaxy.distance(),
        galaxy.redshift() if galaxy.redshift_given() else None,
        galaxy.name(), None if mass is None else galaxy.gravity())


def _line_ratios(
        group: ObservationGroup, observation: ObservationSky,
        galaxy_index: int, component_index: int
) -> dict[str, str | None] | None:
    """
    Return the names of the parameters of the flux ratios of the lines
    of a component, by the names of the lines. The names of the
    parameters are those in the group.

    The first line of a component has no flux ratio, and has None as the
    name of the parameter. Only lines that the observation sees are
    returned. Return None if it sees fewer than two.
    """
    own = group.galaxies()[galaxy_index]
    light = own.components()[component_index].light()
    lines = None if light is None else light.lines()
    if lines is None or lines.items() is None:
        return None
    seen = lines.select(observation.tracer().line_names())
    if len(seen) < 2:
        return None
    names = own.component_param_names(
        component_index, group.mappings()[galaxy_index])
    ratios = {k: lines.ratio_name(k) for k in seen}
    return {
        lines.names()[k]: None if ratio is None else names[ratio]
        for k, ratio in ratios.items()}


def _line_fluxes(
        plan: SightPlan, ratios: Mapping[str, str | None] | None,
        measure: _Measure
) -> dict[str | None, float]:
    """
    Return the flux of each line of a component, by the name of the
    line.

    The flux of a line that has a flux ratio is the difference between
    the light with and without the line. The flux of the first line is
    the rest. If there are no ratios, the only key is None, with the
    flux of all the light.

    Parameters
    ----------
    plan : SightPlan
        The plan of the light of the component.
    ratios : dict or None
        The flux ratios of the lines (see _line_ratios).
    measure : _Measure
        The function that measures a flux.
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
    A function that returns the flux of a model of an observation with
    pixels (see _PIXELS).

    The flux is the sum of the light over the field. Light per solid
    angle is multiplied by the solid angle of a pixel. Light per beam is
    multiplied by the solid angle of a pixel and divided by that of the
    beam. The flux of a cube is also integrated over its channels, in
    velocity (e.g. Jy km/s), or in wavelength if the light is per
    wavelength (e.g. erg/s/cm2).

    Attributes
    ----------
    unit : str or None
        The unit of the fluxes. None if the light has no unit. A flux is
        then the sum of the values.
    """

    def __init__(self, observation: ObservationSky):
        [self._item] = observation.light_items()
        unit, beam = observation.model_unit(self._item)
        self._factor: float | np.ndarray = 1.0
        self.unit: str | None = None
        if unit is None:
            return
        self._factor, unit = _per_pixel(observation, unit, beam)
        if observation.grid().spectral_axis is not None:
            widths, width_unit = _channel_widths(observation, unit)
            self._factor = self._factor * widths
            unit = unit * width_unit
        self.unit = gbkfit.units.format_unit(unit)

    def __call__(self, model: HostModelData) -> float:
        """Return the flux of a model. Pixels without a value are 0."""
        data = model[self._item].data
        # One sum for an image, or one for each channel of a cube, whose
        # first axis is the channels
        sums = np.nansum(data, axis=(-2, -1), dtype=float)
        return float(np.sum(sums * self._factor))


def _per_pixel(
        observation: ObservationSky, unit: u.UnitBase, beam: Beam | None
) -> tuple[float | np.ndarray, u.UnitBase]:
    """
    Return the factor that turns the light of a pixel into its flux, and
    the unit of the flux. A brightness temperature (K) becomes K
    arcsec2.

    Parameters
    ----------
    observation : ObservationSky
        The observation of the pixels.
    unit : Unit
        The unit of the light.
    beam : Beam or None
        The beam, if the unit is per beam.

    Returns
    -------
    float or ndarray
        The factor. There is one for each channel if the beam changes
        with the channel.
    Unit
        The unit of the flux.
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
    Return the solid angle of a beam (arcsec^2). If the beam changes
    along the spectral axis, there is one for each channel of the
    observation.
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
    Return the width of the channels of an observation, and the unit of
    the width.

    The width is in km/s, except if the light is per wavelength. The
    width is then a wavelength, in the unit of length that the unit of
    the light has, and there is one for each channel.
    """
    convention, velocities, step = _channels(observation)
    if not unit.is_equivalent(u.erg / u.s / u.cm ** 2 / u.Angstrom):
        return step, u.km / u.s
    widths = convention.wavelength(velocities + step / 2) \
        - convention.wavelength(velocities - step / 2)
    length = next(
        (base for base, power in zip(unit.bases, unit.powers, strict=True)
         if power == -1 and base.is_equivalent(u.m)), u.Angstrom)
    return np.abs(widths) * u.m.to(length), length


def _channels(
        observation: ObservationSky
) -> tuple[VelocityConvention, np.ndarray, float]:
    """
    Return the convention of the velocities of the channels of a cube,
    the velocities (km/s), and the width of the channels (km/s).
    """
    axis = observation.spectral()
    assert axis is not None
    velocities, step = channel_velocities(axis), axis.step()
    assert velocities is not None and step is not None
    return (
        VelocityConvention.of(observation.grid().coords.spectral), velocities,
        abs(step))
