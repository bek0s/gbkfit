"""
The placement of galaxies in observations (see Placement): the centre of
a galaxy in the field, and its velocity on the spectral axis. A galaxy
can also be outside an observation (see off_observations).
"""

from typing import Any

import numpy as np

from gbkfit.grid import sky_to_pixel
from gbkfit.model import Galaxy
from gbkfit.observation import ObservationGroup
from gbkfit.params import ParamValues
from gbkfit_server.model import Model, Point

from .lines import axis_line, moving_lines
from .sampling import channels_of, field_of


__all__ = [
    'Placement',
    'galaxy_values',
    'middle_value',
    'off_observations',
    'placement_of',
    'placing_component',
    'placing_frame',
    'systemic_velocity'
]


class Placement(Model):
    """
    Where a galaxy is in an observation. The values are those of its
    first component that has an orientation, or of its first component
    if none has one. A field is null if the component has no such value,
    or if the observation has no field or no channels.
    """
    centre: Point | None
    """The centre on the sky, in arcsec."""
    position_angle: float | None
    """
    In degrees, as the galaxy is seen. The median if the rings have
    different angles.
    """
    position_angle_range: tuple[float, float] | None
    """
    The smallest and the largest position angle of the rings, in
    degrees. null if all rings have the same angle.
    """
    systemic_velocity: float | None
    """In km/s, on the spectral axis of the observation."""
    velocity_parameter: str | None
    """The name of the parameter of the systemic velocity."""
    is_in_field: bool | None
    """Whether the centre is in the field of the observation."""
    is_in_channels: bool | None
    """Whether the systemic velocity is in the channels."""


def placement_of(
        galaxy: Galaxy, values: ParamValues, observation: Any,
        component_index: int | None = None
) -> Placement:
    """
    Return the placement of a galaxy in an observation.

    Parameters
    ----------
    galaxy : Galaxy
        The galaxy.
    values : dict
        The values of the parameters of the galaxy.
    observation : Observation
        The observation.
    component_index : int, optional
        The index of the component whose placement is returned. The
        default is the component that places the galaxy (see
        placing_component).
    """
    frame = placing_frame(galaxy) if component_index is None \
        else galaxy.component_frame_params(component_index)
    x, y, vsys = (None, None, None) if frame is None else (
        middle_value(values, name)
        for name in (frame.x, frame.y, frame.vsys))
    centre = None if x is None or y is None else (x, y)
    posa = posa_range = None
    if frame is not None and frame.posa is not None \
            and frame.incl is not None:
        turn = galaxy.turn()
        angles = values[frame.posa] if turn is None \
            else turn.rings(values[frame.posa], values[frame.incl]).posa
        # Angles of 359 and 1 degrees are only 2 degrees apart
        angles = np.unwrap(np.ravel(angles), period=360)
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
        half = abs(channels.width) / 2
        in_channels = low - half <= velocity <= high + half
    return Placement(
        centre=centre, position_angle=posa, position_angle_range=posa_range,
        systemic_velocity=velocity,
        velocity_parameter=None if frame is None else frame.vsys,
        is_in_field=in_field, is_in_channels=in_channels)


def off_observations(
        group: ObservationGroup, values: ParamValues
) -> list[tuple[str, str]]:
    """
    Find the galaxies of a group that are outside the field or the
    channels of an observation that sees them (see Placement).

    Parameters
    ----------
    group : ObservationGroup
        The group.
    values : dict
        The values of the parameters of the group.

    Returns
    -------
    list of (str, str)
        For each case, the name of the parameter that is the cause, and
        a message for people.
    """
    found = []
    for i, observation in enumerate(group.observations()):
        label, moved = group.observation_label(i), group.moved(i, values)
        for index in group.seen_galaxies(i):
            galaxy, names = group.galaxies()[index], group.mappings()[index]
            placement = placement_of(
                galaxy, galaxy_values(group, index, moved), observation)
            if placement.is_in_field is False:
                found.append((
                    names[placing_frame(galaxy).x],
                    f"the centre of the galaxy is outside the field of "
                    f"'{label}'"))
            channels = channels_of(observation)
            vsys = placement.velocity_parameter
            if placement.is_in_channels is False \
                    and channels is not None and vsys is not None:
                low, high = sorted((channels.first, channels.last))
                found.append((
                    names[vsys],
                    f"the galaxy is at {placement.systemic_velocity:.5g} km/s, "
                    f"outside the channels of '{label}' ({low:.5g} to "
                    f"{high:.5g} km/s)"))
    return found


def placing_component(galaxy: Galaxy) -> int | None:
    """
    Return the index of the component that gives the position of a
    galaxy. This is the first component that has an orientation, because
    the components usually share one, or else the first component.
    Return None if the galaxy has no components.
    """
    indices = range(len(galaxy.components()))
    oriented = [
        index for index in indices
        if galaxy.component_frame_params(index).posa is not None]
    return next(iter(oriented or indices), None)


def placing_frame(galaxy: Galaxy) -> Any:
    """
    Return the names of the parameters of the position and the
    orientation of a galaxy, from its placing component (see
    placing_component, and Galaxy.component_frame_params of
    gbkfit.model). Return None if the galaxy has no components.
    """
    index = placing_component(galaxy)
    return None if index is None else galaxy.component_frame_params(index)


def systemic_velocity(
        galaxy: Galaxy, values: ParamValues
) -> float | None:
    """
    Return the systemic velocity of a galaxy (km/s), from its placing
    component (see placing_component). Return None if there is none.
    """
    frame = placing_frame(galaxy)
    return None if frame is None else middle_value(values, frame.vsys)


def galaxy_values(
        group: ObservationGroup, index: int, values: ParamValues
) -> dict[str, Any]:
    """
    Return the values of the parameters of a galaxy, by their names in
    the galaxy.

    Parameters
    ----------
    group : ObservationGroup
        The group of the galaxy.
    index : int
        The index of the galaxy in the group.
    values : dict
        The values of the parameters of the group, by their names in the
        group.
    """
    return {
        own: values[name]
        for own, name in group.mappings()[index].items() if name in values}


def middle_value(values: ParamValues, name: str | None) -> float | None:
    """
    Return the value of a parameter, or the median if the parameter has
    a value for each ring of a disk. Return None if the name is None.

    The first ring would be a worse choice than the median. It has
    little of the light, and its value can be far from the others. 3D
    Barolo also uses the median for its position-velocity diagrams.
    """
    if name is None:
        return None
    return float(np.median(np.asarray(values[name], dtype=float)))
