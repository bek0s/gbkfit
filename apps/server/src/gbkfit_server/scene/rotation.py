"""The rotation of a galaxy along its major axis."""

from typing import Any

import numpy as np

from gbkfit.model import Galaxy
from gbkfit.params import ParamValues
from gbkfit_server.errors import MISTAKES
from gbkfit_server.model import Model

from .lines import axis_line, moving_lines
from .placement import middle_value, placing_component
from .radius import largest_radius


__all__ = [
    'Rotation',
    'major_rotation'
]


# The number of radii of a rotation, on each side of the centre
_NROTATION = 16


class Rotation(Model):
    """
    The velocities along the line of sight at positions on the major
    axis of a galaxy.
    """
    positions: tuple[float, ...]
    """
    The distances from the centre of the galaxy, in arcsec. They are
    positive in the direction of the position angle.
    """
    velocities: tuple[float, ...]
    """
    In km/s, on the spectral axis of the observation. They are the
    systemic velocity plus v(R) sin i at positive positions, and minus
    v(R) sin i at negative positions.
    """


def major_rotation(
        galaxy: Galaxy, values: ParamValues, observation: Any
) -> Rotation | None:
    """
    Return the rotation of a galaxy along its major axis (see Rotation).

    It is the rotation of the component that places the galaxy (see
    placing_component), up to the largest radius of this rotation or of
    the galaxy, whichever is smaller. The inclination is that of each
    radius, because a disk can be warped.

    Parameters
    ----------
    galaxy : Galaxy
        The galaxy.
    values : dict
        The values of the parameters of the galaxy.
    observation : Observation
        The observation whose spectral axis the velocities are on.

    Returns
    -------
    Rotation or None
        None if the component does not rotate, or if the observation
        has no spectral axis with a line of the galaxy.
    """
    index = placing_component(galaxy)
    if index is None:
        return None
    frame = galaxy.component_frame_params(index)
    if frame.posa is None or frame.vsys is None or not moving_lines(galaxy):
        return None
    rotation = galaxy.component_function(index, 'rotation')
    orientation = galaxy.component_function(index, 'orientation')
    if rotation is None or orientation is None:
        return None
    vsys = middle_value(values, frame.vsys)
    line = None if vsys is None else axis_line(observation, galaxy, vsys)
    radius_range = galaxy.function_radius_range(rotation)
    if vsys is None or line is None or radius_range is None:
        return None
    try:
        # The rotation of a disk can be defined at any radius, also far
        # outside the galaxy
        reach = min(radius_range[1], largest_radius(galaxy))
        bound = galaxy.plan_functions().bind(values)
        radii = np.linspace(reach / _NROTATION, reach, _NROTATION)
        speed = np.asarray(bound[rotation](radii), dtype=float)
        incl = np.radians(np.asarray(
            bound[orientation](radii, 'incl'), dtype=float))
    except MISTAKES:
        return None
    projected = speed * np.sin(incl)
    positions = np.concatenate([-radii[::-1], radii])
    velocities = np.concatenate(
        [vsys - projected[::-1], vsys + projected])
    kept = np.isfinite(velocities)
    return Rotation(
        positions=tuple(positions[kept].tolist()),
        velocities=tuple(line.on_axis(velocities[kept]).tolist()))
