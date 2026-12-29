"""The lines of a galaxy in the cube of an observation."""

import itertools
from typing import Any

import numpy as np

from gbkfit.model import Galaxy, LinePlacement
from gbkfit.params import ParamValues

from .lines import CubeLine, line_at_rest, line_factors
from .placement import systemic_velocity
from .sampling import channels_of


__all__ = [
    'lines_in_cube'
]


# Lines of a cube nearer to each other than this (km/s; e.g. [OII]) are
# not told apart by the motions of a galaxy: one, for its moments
_APART = 400.0


def lines_in_cube(
        observation: Any, galaxy: Galaxy, values: ParamValues
) -> tuple[CubeLine, ...]:
    """
    Return the lines of a galaxy, at the values of its parameters, in
    the cube an observation makes of it (see CubeLine): that at the rest
    of the channels first, then the others in their order. Each has the
    channels to half-way to the lines beside it, at the systemic
    velocity of the galaxy; those nearer than _APART are one, named by
    all of them ('a + b'), at the first of them.
    """
    channels = channels_of(observation)
    vsys = systemic_velocity(galaxy, values)
    if observation.type() != 'pixel_spectra' or channels is None \
            or vsys is None:
        return ()
    factors = line_factors(observation, galaxy)
    if not factors:
        return ()
    names, factors = list(factors), np.array(list(factors.values()))
    placement = LinePlacement(factors, observation.grid().spectral())
    offsets, scales = placement(vsys).T
    centres = placement.centres(vsys)
    at_rest = line_at_rest(factors, galaxy)
    # The lines from the lowest velocity, those near each other as one,
    # and the velocities half-way between them
    groups: list[list[int]] = []
    for i in np.argsort(centres):
        if groups and centres[i] - centres[groups[-1][-1]] < _APART:
            groups[-1].append(int(i))
        else:
            groups.append([int(i)])
    edges = [-np.inf] + [
        (centres[a[-1]] + centres[b[0]]) / 2
        for a, b in itertools.pairwise(groups)] + [np.inf]
    velocities = channels.first \
        + channels.width * np.arange(channels.nchannels)
    low, high = velocities.min(), velocities.max()
    found = {}
    for group, (start, end) in zip(
            groups, itertools.pairwise(edges), strict=True):
        within = np.flatnonzero((velocities >= start) & (velocities < end))
        if len(within) < 2 or not np.any(
                (centres[group] >= low) & (centres[group] <= high)):
            continue
        first = min(group)
        own = slice(int(within[0]), int(within[-1]) + 1)
        # The motions about it as those about the line at rest
        found[at_rest not in group, first] = CubeLine(
            ' + '.join(names[i] for i in sorted(group)), own,
            offsets[at_rest] + scales[at_rest] * (
                velocities[own] - offsets[first]) / scales[first])
    return tuple(found[key] for key in sorted(found))
