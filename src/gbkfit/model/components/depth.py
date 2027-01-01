"""
The depth axis along the line of sight through a galaxy (DepthAxis), and
the planes that a line of sight through one galaxy or more is evaluated
on (DepthLine).
"""

import itertools
import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np


__all__ = [
    'DepthAxis'
]


# The length of a plane that is not of voxels, over the distance of its
# near side from the nearest galaxy whose light is there: the light of
# an exponential disk at 82 degrees is within 0.1% with these, and the
# pixels of one of a value per ring within 10% (40% at 0.25)
_GROWTH = 0.12


class DepthAxis(NamedTuple):
    """
    An axis along the line of sight (z) through a galaxy, from its
    centre: its number of voxels, their size and the position of the
    first (arcsec), and how far from the centre its light goes beyond
    them (light_reach; 0 if it does not, see Fading). The line of sight
    goes on that far in longer planes if it goes on beyond the voxels
    (beyond; see DepthLine); otherwise it ends with them.
    """
    size: int
    step: float
    zero: float
    light_reach: float = 0.0
    beyond: bool = False


class DepthPlanes(NamedTuple):
    """
    The planes of a line of sight, one after the other: the positions of
    their middles and their lengths (arcsec).
    """
    positions: np.ndarray
    lengths: np.ndarray


class DepthLine(NamedTuple):
    """
    A line of sight through galaxies, each at a position along it and
    with a depth axis of its own (see depth_line): its planes, and for
    each galaxy, which of them are its voxels.

    There are voxels where any of the galaxies has some, and longer
    planes everywhere else, between the galaxies and beyond them: 12% as
    long as they are far from the nearest galaxy whose light is there,
    and one plane where there is no light.
    """
    planes: DepthPlanes
    voxels: tuple[slice, ...]


class _Light(NamedTuple):
    """The light of a galaxy: its centre and how far it goes."""
    centre: float
    reach: float


def depth_line(
        axes: Sequence[DepthAxis], positions: Sequence[float]
) -> DepthLine:
    """
    Return the line of sight through galaxies of the given depth axes
    (of voxels of one size) at the given positions (arcsec). The voxels
    of all of them are whole voxels apart: those of the first galaxy are
    where its axis has them, and the others have one more than theirs,
    which can be in between.
    """
    step = axes[0].step
    zero = positions[0] + axes[0].zero
    # The voxels of each galaxy, in voxels from the first of the first
    spans = []
    for axis, position in zip(axes, positions):
        start = math.floor((position + axis.zero - zero) / step + 1e-9)
        spans.append((start, start + axis.size + (1 if spans else 0)))
    runs = _runs(spans)
    sides = [
        (zero + (start - 0.5) * step, zero + (stop - 0.5) * step)
        for start, stop in runs]

    # The stretches in front of the voxels, between them and behind them
    lights = [
        _Light(position, axis.light_reach)
        for axis, position in zip(axes, positions)]
    outside = [light for axis, light in zip(axes, lights) if axis.beyond]
    stretches = [
        _long_planes(-math.inf, sides[0][0], outside, step),
        *(_long_planes(end, start, lights, step)
          for (_, end), (start, _) in itertools.pairwise(sides)),
        _long_planes(sides[-1][1], math.inf, outside, step)]

    pieces = [stretches[0]]
    voxels = [slice(0)] * len(axes)
    count = len(stretches[0].lengths)
    for (start, stop), stretch in zip(runs, stretches[1:]):
        for g, span in enumerate(spans):
            if start <= span[0] < stop:
                voxels[g] = slice(*(count + n - start for n in span))
        pieces += [DepthPlanes(
            zero + step * np.arange(start, stop),
            np.full(stop - start, step)), stretch]
        count += stop - start + len(stretch.lengths)
    return DepthLine(
        DepthPlanes(*map(np.concatenate, zip(*pieces))), tuple(voxels))


def most_planes(axes: Sequence[DepthAxis]) -> int:
    """
    Return the most planes that a line of sight through galaxies of the
    given depth axes has, wherever they are (see depth_line); through
    one galaxy, it has as many.
    """
    others = len(axes) - 1
    # Each galaxy after the first has one voxel more than its axis, and
    # between two galaxies, one plane is what those that the light of
    # each takes alone leave of the stretch
    return 2 * others + sum(
        axis.size + (_planes_beyond(axis) if others or axis.beyond else 0)
        for axis in axes)


def _runs(spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return the spans in order, those that touch joined."""
    runs: list[tuple[int, int]] = []
    for start, stop in sorted(spans):
        if runs and start <= runs[-1][1]:
            runs[-1] = (runs[-1][0], max(runs[-1][1], stop))
        else:
            runs.append((start, stop))
    return runs


def _long_planes(
        start: float, end: float, lights: Sequence[_Light], step: float
) -> DepthPlanes:
    """
    Return the planes of a stretch without voxels, from start to end:
    from both sides inwards, as long as the light of the nearest galaxy
    lets them (see _GROWTH), none shorter than step, and one where there
    is no light. In front of all the voxels (from -inf) and behind them
    (to inf), they go as far as the light.
    """
    def length(side: float, galaxies: Sequence[_Light]) -> float:
        """Return that of the plane from a side, away from galaxies."""
        return min((
            max(_GROWTH * abs(side - light.centre), step)
            for light in galaxies
            if abs(side - light.centre) < light.reach * (1 - 1e-9)),
            default=math.inf)

    before = [light for light in lights if light.centre < end]
    after = [light for light in lights if light.centre >= end]
    near, far = [start], [end]
    while True:
        forward = length(near[-1], before)
        back = length(far[-1], after)
        # (the rest is one plane, none shorter than half a voxel)
        if min(forward, back) >= far[-1] - near[-1] - step / 2:
            break
        if forward <= back:
            near.append(near[-1] + forward)
        else:
            far.append(far[-1] - back)
    sides = np.array([x for x in near + far[::-1] if math.isfinite(x)])
    return DepthPlanes((sides[1:] + sides[:-1]) / 2, np.diff(sides))


def _planes_beyond(axis: DepthAxis) -> int:
    """
    Return the number of planes that take the light of a galaxy alone
    beyond the voxels of its depth axis, on both sides.
    """
    count = 0
    front = axis.zero - axis.step / 2
    for side in (front, front + axis.size * axis.step):
        distance = abs(side)
        while distance < axis.light_reach:
            distance += max(_GROWTH * distance, axis.step)
            count += 1
    return count
