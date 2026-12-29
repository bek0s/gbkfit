"""
The lines of a model on the spectral axis of an observation: where they
are at rest (see AxisLine), how the motions of a galaxy move them, and
the channels of each in a cube (see CubeLine).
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


@dataclasses.dataclass(frozen=True)
class CubeLine:
    """
    One of the lines of a cube: its name, the channels about it, where
    its light is rather than that of the others, and their velocities as
    of its own rest (km/s).
    """
    name: str
    channels: slice
    velocities: np.ndarray
