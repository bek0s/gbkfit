"""
Where the galaxies of a model are for its observations: their centres in
the fields, and their lines on the spectral axes (see Placement), and
those that are off them (see off_observations).
"""

import dataclasses
import math
from typing import Any

import numpy as np

from gbkfit.grid import sky_to_pixel
from gbkfit.model import Component, Galaxy, LinePlacement
from gbkfit.observation import ObservationGroup, ObservationSky
from gbkfit.params import ParamValues

from .observations import channels_of, field_of


__all__ = [
    'AxisLine',
    'Placement',
    'axis_line',
    'emits_lines',
    'galaxy_values',
    'line_at_rest',
    'line_factors',
    'middle_value',
    'moving_lines',
    'off_observations',
    'placement_of',
    'placing_component',
    'placing_frame',
    'systemic_velocity'
]


@dataclasses.dataclass
class Placement:
    """
    Where a galaxy is for an observation: its centre (x, y; arcsec, as
    the model measures positions), its position angle (degrees, as the
    posa of the models) and its systemic velocity as the spectral axis
    of the observation measures it (km/s; see AxisLine), with the name
    of its parameter, those of its first component with an orientation
    (its components share one), or of its first component (None for what
    it has not, e.g. no lines), of values for each ring the middle one
    (see middle_value); the least and the greatest position angle of its
    rings (None if they have one); and whether they are in the field and
    in the channels of the observation (None for what it or the galaxy
    has not).
    """
    centre: tuple[float, float] | None
    posa: float | None
    posa_range: tuple[float, float] | None
    velocity: float | None
    vsys: str | None
    in_field: bool | None
    in_channels: bool | None


def placement_of(
        galaxy: Galaxy, values: ParamValues, observation: Any,
        component: int | None = None
) -> Placement:
    """
    Return where a galaxy, or a component of it of the given index, is
    for an observation, at the values of its parameters (see Placement).
    """
    frame = placing_frame(galaxy) if component is None \
        else galaxy.component_frame_params(component)
    x, y, vsys = (None, None, None) if frame is None else (
        middle_value(values, name)
        for name in (frame.x, frame.y, frame.vsys))
    centre = None if x is None or y is None else (x, y)
    posa = posa_range = None
    if frame is not None and frame.posa is not None:
        # (rings of 359 and 1 deg are 2 deg apart)
        angles = np.unwrap(np.ravel(values[frame.posa]), period=360)
        posa = float(np.median(angles))
        if np.ptp(angles) > 0:
            posa_range = float(angles.min()), float(angles.max())
    line = None if vsys is None or not moving_lines(galaxy) \
        else axis_line(observation, galaxy, vsys)
    velocity = None if line is None else line.on_axis(vsys)
    in_field = None
    if centre is not None and field_of(observation) is not None:
        grid = observation.grid()
        matrix, offset = sky_to_pixel(grid)
        pixel = matrix @ np.asarray(centre) + offset
        in_field = all(
            -0.5 <= float(p) <= n - 0.5
            for p, n in zip(pixel, grid.size[:2], strict=True))
    in_channels = None
    channels = channels_of(observation)
    if velocity is not None and channels is not None:
        low, high = sorted((channels.first, channels.last))
        half = abs(channels.step) / 2
        in_channels = low - half <= velocity <= high + half
    return Placement(
        centre, posa, posa_range, velocity,
        None if frame is None else frame.vsys, in_field, in_channels)


def off_observations(
        group: ObservationGroup, values: ParamValues
) -> list[tuple[str, str]]:
    """
    Return where the galaxies of a group are off the observations that
    see them, at the values of its parameters (see Placement): for each,
    the name of the parameter that takes it there, and what it is off.
    """
    found = []
    for i, observation in enumerate(group.observations()):
        label, moved = group.observation_label(i), group.moved(i, values)
        for index in group.seen_galaxies(i):
            galaxy, names = group.galaxies()[index], group.mappings()[index]
            placement = placement_of(
                galaxy, galaxy_values(group, index, moved), observation)
            if placement.in_field is False:
                found.append((
                    names[placing_frame(galaxy).x],
                    f"the centre of the galaxy is outside the field of "
                    f"'{label}'"))
            channels, vsys = channels_of(observation), placement.vsys
            if placement.in_channels is False \
                    and channels is not None and vsys is not None:
                low, high = sorted((channels.first, channels.last))
                found.append((
                    names[vsys],
                    f"the galaxy is at {placement.velocity:.5g} km/s, "
                    f"outside the channels of '{label}' ({low:.5g} to "
                    f"{high:.5g} km/s)"))
    return found


@dataclasses.dataclass(frozen=True)
class AxisLine:
    """
    Where the light of a line of a galaxy lands on the spectral axis of
    an observation, in the convention of the axis: that of a velocity v
    of the galaxy (its systemic velocity and its motions, km/s) at
    offset + scale * v (km/s; see gbkfit.model.LinePlacement).
    """
    offset: float
    scale: float

    def on_axis(self, velocities: Any) -> Any:
        """
        Return the velocities of the axis (km/s) where the light of
        velocities of the galaxy (km/s) lands.
        """
        return self.offset + self.scale * velocities


def axis_line(
        observation: Any, galaxy: Galaxy, vsys: float
) -> AxisLine | None:
    """
    Return where the line of a galaxy at the rest of the spectral axis
    of an observation (one without a name is at it) lands on the axis,
    with the galaxy at a systemic velocity; None without an axis.
    """
    if not isinstance(observation, ObservationSky) \
            or observation.grid().spectral_axis is None:
        return None
    factors = np.array(
        list(line_factors(observation, galaxy).values()) or [1.0])
    placement = LinePlacement(factors, observation.grid().spectral())
    return AxisLine(*placement(vsys)[line_at_rest(factors, galaxy)].tolist())


def line_at_rest(factors: np.ndarray, galaxy: Galaxy) -> int:
    """
    Return which line of a galaxy is at the rest of a spectral axis, of
    the 1 + z of each on it (see line_factors): the rest is that of a
    line as emitted, or as observed.
    """
    shifts = np.log(factors)
    return int(np.argmin(np.minimum(
        np.abs(shifts), np.abs(shifts - math.log(1 + galaxy.redshift())))))


def line_factors(observation: Any, galaxy: Galaxy) -> dict[str, float]:
    """
    Return the lines of a galaxy that an observation sees, by name: the
    1 + z of each on its spectral axis, with the galaxy at rest (see
    gbkfit.model.Lines.factors).
    """
    axis = observation.grid().spectral()
    seen = observation.tracer().line_names()
    factors: dict[str, float] = {}
    for component in galaxy.components():
        light = component.light()
        lines = None if light is None else light.lines()
        if lines is None or lines.items() is None:
            continue
        for name, factor in zip(
                lines.names(), lines.factors(axis, galaxy.redshift()),
                strict=True):
            if seen is None or name in seen:
                factors.setdefault(name, float(factor))
    return factors


def placing_component(galaxy: Galaxy) -> int | None:
    """
    Return the index of the component that places a galaxy on the sky:
    its first with an orientation (its components share one), or its
    first; None without components.
    """
    indices = range(len(galaxy.components()))
    oriented = [
        index for index in indices
        if galaxy.component_frame_params(index).posa is not None]
    return next(iter(oriented or indices), None)


def placing_frame(galaxy: Galaxy) -> Any:
    """
    Return the parameters of the frame that places a galaxy on the sky
    (see gbkfit.model.Galaxy.component_frame_params), those of the
    component that places it (see placing_component); None without
    components.
    """
    index = placing_component(galaxy)
    return None if index is None else galaxy.component_frame_params(index)


def systemic_velocity(
        galaxy: Galaxy, values: ParamValues
) -> float | None:
    """
    Return the systemic velocity of a galaxy (km/s; see placing_frame),
    if it has one.
    """
    frame = placing_frame(galaxy)
    return None if frame is None else middle_value(values, frame.vsys)


def galaxy_values(
        group: ObservationGroup, index: int, values: ParamValues
) -> dict[str, Any]:
    """
    Return the values of the galaxy of the given index of a group, by
    its own names, of the values of the group (by the group's names).
    """
    return {
        own: values[name]
        for own, name in group.mappings()[index].items() if name in values}


def moving_lines(galaxy: Galaxy) -> list[Component]:
    """
    Return the components of a galaxy that emit lines and move, which a
    cube sees at their velocities.
    """
    return [c for c in galaxy.components() if emits_lines(c) and c.moves()]


def emits_lines(component: Component) -> bool:
    """Check whether a component emits lines."""
    light = component.light()
    return light is not None and light.lines() is not None


def middle_value(values: ParamValues, name: str | None) -> float | None:
    """
    Return the value of a parameter (None: none); of a vector, that of
    each ring of a disk, their median, as 3D Barolo places its cuts: the
    first ring holds little of the light, and can be far off the others.
    """
    if name is None:
        return None
    return float(np.median(np.asarray(values[name], dtype=float)))
