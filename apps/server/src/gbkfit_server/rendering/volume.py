"""The light of a galaxy in 3d (see GalaxyVolume)."""

import dataclasses
import functools
from typing import Any, ClassVar

import numpy as np
from pydantic import BaseModel

from gbkfit.model import Extras
from gbkfit_server.processes.arrays import Arrays

from .context import RenderContext
from .ideal import evaluate_galaxy
from .orientation import turned_cube, view_turn
from .request import galaxy_title


__all__ = [
    'GalaxyVolume',
    'GalaxyVolumeInfo',
    'GalaxyVolumeRequest'
]


class GalaxyVolumeInfo(Arrays):
    """
    The light of a galaxy in 3d, face-on: the array 'light'
    (nz, ny, nx).
    """
    step: float
    """The size of the voxels across; arcsec."""
    depth_step: float
    """Their size along z; arcsec."""
    zero: float
    """The voxel of the plane of the galaxy along z."""


@dataclasses.dataclass
class GalaxyVolume:
    """
    The light of a galaxy in 3d, face-on (see GalaxyVolumeRequest): its
    values (nz, ny, nx; the axis z along the axis of its reference
    plane, from below it to above it), the size of its voxels across
    (step) and along z (depth_step; arcsec), and the voxel of that plane
    along z (zero, 0-based; fractional).
    """
    step: float
    depth_step: float
    zero: float
    values: np.ndarray


class GalaxyVolumeRequest(BaseModel):
    """
    A galaxy to render in 3d (see Renders.volume): as
    GalaxyRenderRequest, but always face-on.
    """
    project: str
    galaxy: dict[str, Any]
    properties: dict[str, Any] = {}
    size: int = 96
    label: str | None = None

    kind: ClassVar[str] = 'volume'

    @property
    def title(self) -> str:
        return f"{galaxy_title(self.label)} in 3d"

    def render(self, context: RenderContext) -> GalaxyVolume:
        """
        Render the brightness of each component of the galaxy in each
        voxel of the ideal observation that gives its maps, turned as a
        whole so that its reference plane is face-on, z along its axis
        (see view_turn); of those without a depth axis (e.g. thin disks
        seen only in bands), face-on in the voxels of that plane.
        """
        seen = evaluate_galaxy(
            context, self.project, self.galaxy, self.properties, 'sky',
            self.size)
        context.tell('gathering the volume')
        lights = _component_lights(seen.extras)
        cubes = [light for light in lights if np.ndim(light.data) == 3]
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
            light = np.zeros((1, self.size, self.size))
        if len(cubes) < len(lights):
            # Without a depth axis, e.g. thin disks seen only in bands:
            # their light face-on, in the plane
            flat = evaluate_galaxy(
                context, self.project, self.galaxy, self.properties,
                'face-on', self.size)
            plane = int(round(min(max(zero, 0), len(light) - 1)))
            for map_ in _component_lights(flat.extras):
                if np.ndim(map_.data) == 2:
                    light[plane] += np.asarray(map_.data)
        return GalaxyVolume(
            seen.step, depth_step, zero, light.astype(np.float32))


def _component_lights(extras: Extras) -> list[Any]:
    """
    Return the light of each component, on its grid, among the extra
    outputs of an evaluation: a cube, or a map without a depth axis.
    """
    return [
        extra.value for extra in extras
        if extra.name == 'bdata' and 'component' in extra.ids]
