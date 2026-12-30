"""
The lines of a galaxy on the spectral axis of an observation: their
position on the axis at any velocity (see AxisLine), and their channels
in a cube (see CubeLine).
"""

import dataclasses
import math
from typing import Any

import numpy as np

from gbkfit.model import Component, Galaxy, LinePlacement
from gbkfit.observation import ObservationSky


__all__ = [
    'AxisLine',
    'CubeLine',
    'axis_line',
    'emits_lines',
    'line_at_rest',
    'line_factors',
    'moving_lines'
]


@dataclasses.dataclass(frozen=True)
class AxisLine:
    """
    The position of a line of a galaxy on the spectral axis of an
    observation. Light with the velocity v appears at offset + scale * v
    on the axis (see gbkfit.model.LinePlacement). The velocity v is the
    systemic velocity of the galaxy plus its motions.

    Attributes
    ----------
    offset : float
        In km/s, in the convention of the axis.
    scale : float
        Without a unit.
    """
    offset: float
    scale: float

    def on_axis(self, velocities: Any) -> Any:
        """
        Return the velocities on the axis (km/s) at which light of the
        given velocities of the galaxy (km/s) appears.
        """
        return self.offset + self.scale * velocities


def axis_line(
        observation: Any, galaxy: Galaxy, vsys: float
) -> AxisLine | None:
    """
    Return the position of the line of a galaxy that is at the rest of
    the spectral axis (see line_at_rest). A galaxy whose line has no
    name has its line there.

    Parameters
    ----------
    observation : Observation
        The observation.
    galaxy : Galaxy
        The galaxy.
    vsys : float
        The systemic velocity of the galaxy, in km/s. The position is
        exact at this velocity.

    Returns
    -------
    AxisLine or None
        None if the observation has no spectral axis.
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
    Return the index of the line of a galaxy that is at the rest of a
    spectral axis. The rest can be that of the line as it is emitted, or
    as it is observed at the redshift of the galaxy.

    Parameters
    ----------
    factors : ndarray
        The 1 + z of each line on the axis (see line_factors).
    galaxy : Galaxy
        The galaxy.
    """
    shifts = np.log(factors)
    return int(np.argmin(np.minimum(
        np.abs(shifts), np.abs(shifts - math.log(1 + galaxy.redshift())))))


def line_factors(observation: Any, galaxy: Galaxy) -> dict[str, float]:
    """
    Return the lines of a galaxy that an observation sees. For each name
    of a line, the value is the 1 + z of the line on the spectral axis
    if the galaxy has a velocity of 0 (see gbkfit.model.Lines.factors).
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


def moving_lines(galaxy: Galaxy) -> list[Component]:
    """
    Return the components of a galaxy that emit lines and move. Only
    these components have velocities in a cube.
    """
    return [c for c in galaxy.components() if emits_lines(c) and c.moves()]


def emits_lines(component: Component) -> bool:
    """Return whether a component emits lines."""
    light = component.light()
    return light is not None and light.lines() is not None


@dataclasses.dataclass(frozen=True)
class CubeLine:
    """
    A line of a cube.

    Attributes
    ----------
    name : str
        The name of the line.
    channels : slice
        The channels around the line. They have more of its light than
        of the light of other lines.
    velocities : ndarray
        The velocities of these channels relative to the rest of the
        line, in km/s.
    """
    name: str
    channels: slice
    velocities: np.ndarray
