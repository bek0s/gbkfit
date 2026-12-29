"""The rotation of a galaxy along its major axis (see Rotation)."""

from typing import Any

import numpy as np
from pydantic import BaseModel

from gbkfit.model import Galaxy
from gbkfit.params import ParamValues
from gbkfit_server.errors import MISTAKES
from gbkfit_server.model import Model

from .lines import axis_line, moving_lines
from .placement import middle_value, placing_component
from .radius import largest_radius


__all__ = [
    'Rotation',
    'RotationInfo',
    'major_rotation'
]


# The radii the rotation along the major axis is given at, on each side
_NROTATION = 16


class RotationInfo(BaseModel):
    """
    The rotation of a galaxy along its major axis, as an observation
    sees it (see Rotation): at positions along the axis (arcsec from its
    centre, positive towards its position angle), its systemic velocity
    and its rotation on the line of sight, where its lines land on the
    channels (km/s).
    """
    positions: list[float]
    velocities: list[float]


class Rotation(Model):
    """
    The rotation of a galaxy along its major axis, on the line of sight,
    as an observation sees it.
    """
    positions: tuple[float, ...]
    """arcsec from its centre, positive towards its position angle."""
    velocities: tuple[float, ...]
    """
    km/s, as the spectral axis of the observation measures them: the
    systemic velocity and v(R) sin i, minus on the other side.
    """


def major_rotation(
        galaxy: Galaxy, values: ParamValues, observation: Any
) -> Rotation | None:
    """
    Return the rotation of a galaxy along its major axis for an
    observation (see Rotation), of the component that places it
    (see placement_of: its first with an orientation), at the values of
    its parameters (by its own names), to the largest radius of its
    rotation (within that of the galaxy, see largest_radius), at the
    inclination of each radius (of a disk that tilts, as it tilts
    there); None if that component does not rotate, or the observation
    sees none of its lines on a spectral axis.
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
        # To the largest radius of its rotation, within that of the
        # galaxy: that of a disk is of any radius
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
