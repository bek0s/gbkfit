"""The light of a galaxy in 3d."""

import functools
from typing import Any

import numpy as np
from pydantic import Field

from gbkfit.model import Extras
from gbkfit_server.arrays import Arrays
from gbkfit_server.rendering.context import RenderContext
from gbkfit_server.rendering.task import RenderTask
from gbkfit_server.workspace.subjects import GalaxyModel

from .ideal import evaluate_galaxy
from .orientation import turned_cube, view_turn


__all__ = [
    'GalaxyVolume',
    'GalaxyVolumeRequest',
    'volume_task'
]


class GalaxyVolumeRequest(GalaxyModel):
    """A galaxy to draw in 3d."""
    size: int = Field(96, ge=16, le=512)
    """The voxels across."""


class GalaxyVolume(Arrays):
    """
    The light of a galaxy in 3d, face-on: the array 'light'
    (nz, ny, nx), from below its plane to above it.
    """
    pixel_scale: float
    """The size of the voxels across; arcsec."""
    depth_scale: float
    """Their size along z; arcsec."""
    plane: float
    """That of the plane of the galaxy along z, in voxels."""


def volume_task(
        asked: GalaxyVolumeRequest
) -> RenderTask[tuple[GalaxyVolume, dict[str, np.ndarray]]]:
    """Return the task of drawing the light of a galaxy in 3d."""
    return RenderTask(
        f"{asked.full_title} in 3d", functools.partial(_draw_volume, asked=asked))


def _draw_volume(
        context: RenderContext, asked: GalaxyVolumeRequest
) -> tuple[GalaxyVolume, dict[str, np.ndarray]]:
    """
    Draw the brightness of each component of a galaxy in each voxel of
    the ideal observation that gives its maps, turned as a whole so that
    its reference plane is face-on, z along its axis (see view_turn); of
    those without a depth axis (e.g. thin disks seen only in bands),
    face-on in the voxels of that plane.
    """
    seen = evaluate_galaxy(context, asked, 'sky', asked.size)
    context.tell('gathering the volume')
    lights = _component_lights(seen.extras)
    cubes = [light for light in lights if np.ndim(light.data) == 3]
    if cubes:
        coords = cubes[0].coords
        depth_scale, plane = float(coords.step[2]), float(coords.rpix[2])
        light = turned_cube(
            functools.reduce(np.add, (
                np.asarray(cube.data, dtype=float) for cube in cubes)),
            coords, view_turn(seen.galaxy, seen.values, 'face-on'),
            np.array([*seen.centre, 0.0]))
    else:
        depth_scale, plane = seen.step, 0.0
        light = np.zeros((1, asked.size, asked.size))
    if len(cubes) < len(lights):
        # Without a depth axis, e.g. thin disks seen only in bands:
        # their light face-on, in the plane
        flat = evaluate_galaxy(context, asked, 'face-on', asked.size)
        nearest = int(round(min(max(plane, 0), len(light) - 1)))
        for map_ in _component_lights(flat.extras):
            if np.ndim(map_.data) == 2:
                light[nearest] += np.asarray(map_.data)
    return GalaxyVolume(
        pixel_scale=seen.step, depth_scale=depth_scale, plane=plane
    ), dict(light=light)


def _component_lights(extras: Extras) -> list[Any]:
    """
    Return the light of each component, on its grid, among the extra
    outputs of an evaluation: a cube, or a map without a depth axis.
    """
    return [
        extra.value for extra in extras
        if extra.name == 'bdata' and 'component' in extra.ids]
