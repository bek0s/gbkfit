"""The light of a galaxy in 3d (see GalaxyVolume)."""

import dataclasses
import functools
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from .context import RenderContext, quiet
from .field import SIZE
from .ideal import evaluate_galaxy
from .orientation import turned_cube, view_turn


__all__ = [
    'GalaxyVolume',
    'render_volume'
]


@dataclasses.dataclass
class GalaxyVolume:
    """
    The light of a galaxy in 3d, face-on (see render_volume): its
    values (nz, ny, nx; the axis z along the axis of its reference
    plane, from below it to above it), the size of its voxels across
    (step) and along z (depth_step; arcsec), and the voxel of that plane
    along z (zero, 0-based; fractional).
    """
    step: float
    depth_step: float
    zero: float
    values: np.ndarray


def render_volume(
        context: RenderContext,
        project: str,
        options: Mapping[str, Any],
        properties: Mapping[str, Any],
        size: int = SIZE,
        progress: Callable[[str], None] | None = None
) -> GalaxyVolume:
    """
    Render the light of a galaxy in 3d: the brightness of each of
    its components in each voxel of the ideal observation that
    renders its maps (see galaxy), turned as a whole so that its
    reference plane is face-on, z along its axis (see view_turn); those
    without a depth axis (e.g. thin disks seen only in bands)
    face-on in the voxels of that plane. Telling progress the stage
    it reaches, if given.

    Raises
    ------
    NotFound
        If the project does not exist.
    Invalid
        If the galaxy or the values are not valid, or it cannot be
        rendered.
    """
    tell = progress or quiet
    seen = evaluate_galaxy(
        context, project, options, properties, 'sky', size, tell)
    tell('gathering the volume')
    cubes = [
        extra.value for extra in seen.extras
        if extra.name == 'bdata' and 'component' in extra.ids
        and np.ndim(extra.value.data) == 3]
    planes = [
        extra.value for extra in seen.extras
        if extra.name == 'bdata' and 'component' in extra.ids
        and np.ndim(extra.value.data) == 2]
    if cubes:
        coords = cubes[0].coords
        depth_step, zero = float(coords.step[2]), float(coords.rpix[2])
        light = turned_cube(
            functools.reduce(np.add, (
                np.asarray(cube.data, dtype=float) for cube in cubes)),
            coords, view_turn(seen.galaxy, seen.values, 'face-on'),
            np.array([*seen.centre, 0.0]))
    else:
        depth_step, zero = seen.step, 0.0
        light = np.zeros((1, size, size))
    if planes:
        # Without a depth axis, e.g. thin disks seen only in bands:
        # their light face-on, in the plane
        flat = evaluate_galaxy(
            context, project, options, properties, 'face-on', size, tell)
        plane = int(round(min(max(zero, 0), len(light) - 1)))
        for extra in flat.extras:
            if extra.name == 'bdata' and 'component' in extra.ids \
                    and np.ndim(extra.value.data) == 2:
                light[plane] += np.asarray(extra.value.data)
    return GalaxyVolume(
        seen.step, depth_step, zero, light.astype(np.float32))
