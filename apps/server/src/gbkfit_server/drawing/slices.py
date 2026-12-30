"""Slices through the light of a galaxy, parallel to its plane."""

import functools
import itertools
import math

import numpy as np
import scipy.ndimage
from pydantic import Field

from gbkfit.params import ParamValues
from gbkfit_server.arrays import Arrays
from gbkfit_server.errors import input_errors
from gbkfit_server.model import Point
from gbkfit_server.rendering.context import RenderContext
from gbkfit_server.rendering.task import RenderTask

from .field import field_width, galaxy_centre, values_of
from .laid_flat import FlatComponent, lay_flat
from .light import GalaxyLightModel, LoadedLight, light_key, load_light
from .light_box import Extent, extents_of
from .orientation import view_turn


__all__ = [
    'GalaxySlices',
    'GalaxySlicesRequest',
    'slices_task'
]


# The slices above the plane are where the light has fallen to these
# fractions of the light in the plane
_FRACTIONS = (0.5, 0.1)

# The light at each height is measured at every fourth pixel of a slice
_SPARSE = 4

# The points of a disk without thickness across a pixel of a slice
_POINTS = 4


class GalaxySlicesRequest(GalaxyLightModel):
    """A request for slices of the light of a galaxy."""
    size: int = Field(160, ge=16, le=256)
    """The number of pixels along each side."""


class GalaxySlices(Arrays):
    """
    Slices through the light of a galaxy, parallel to its plane and seen
    face-on, in the array `slices` (n, ny, nx). A slice is as thick as a
    pixel is wide. Its light is the part of the brightness of the maps
    that comes from this thickness, without the dust that dims it.

    The first slice is in the plane of the galaxy. The others are the
    first ones above it whose light has fallen to a half and to a tenth
    of the light in the plane, or the last one with light if none has.
    """
    heights: tuple[float, ...]
    """The height of each slice above the plane, in arcsec."""
    pixel_scale: float
    """The size of the pixels, in arcsec."""
    centre: Point
    """The centre of the field on the sky, in arcsec."""


def slices_task(
        asked: GalaxySlicesRequest
) -> RenderTask[tuple[GalaxySlices, dict[str, np.ndarray]]]:
    """Return the task that draws slices of the light of a galaxy."""
    return RenderTask(
        f"slices of {asked.full_title}",
        functools.partial(_draw_slices, asked=asked), light_key(asked))


def _draw_slices(
        context: RenderContext, asked: GalaxySlicesRequest
) -> tuple[GalaxySlices, dict[str, np.ndarray]]:
    """Draw slices of the light of a galaxy (see GalaxySlices)."""
    loaded = load_light(context, asked)
    galaxy = loaded.galaxy
    emitters = loaded.emitters(asked.component)
    values, _ = values_of(context, asked, galaxy)
    context.tell('evaluating')
    step = field_width(loaded.radius) / asked.size
    with input_errors():
        x, y = galaxy_centre(galaxy, values)
        turn = view_turn(galaxy, values, 'face-on')
        components = lay_flat(loaded, emitters, values, np.array([x, y]))
        extents = extents_of(loaded, components)
        layers = _Layers(
            asked.size, step, np.eye(3) if turn is None else turn,
            [extent for extent in extents if extent is not None])
        for component in components:
            if loaded.is_thin(component.index):
                layers.add_disk(loaded, component)
        thick = [i for i in emitters if not loaded.is_thin(i)]
        if thick:
            layers.add_volume(
                loaded, thick, values, np.array([x, y, 0.0]))
    chosen = layers.chosen()
    return GalaxySlices(
        heights=tuple(k * step for k in chosen), pixel_scale=step,
        centre=(x, y)), dict(slices=layers.slices(chosen))


class _Layers:
    """
    The light of a galaxy in layers parallel to its plane, seen face-on.
    A layer is as thick as a pixel is wide. The layer k is k times this
    thickness above the plane.

    Parameters
    ----------
    size : int
        The number of pixels along each side.
    step : float
        The size of the pixels, in arcsec.
    turn : ndarray
        The rotation (3, 3) that turns the galaxy face-on.
    extents : list of Extent
        The extents of the light. The last layer is above all light in
        the field that can be seen.
    """

    def __init__(
            self, size: int, step: float, turn: np.ndarray,
            extents: list[Extent]):
        self._size = size
        self._step = step
        self._turn = turn
        self._top = math.ceil(max(
            (self._height_of(extent) for extent in extents), default=0.0
        ) / step)
        # The points of the disks without thickness that are in the
        # field: the layer, the pixel and the light of each
        self._points: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        # The light of the other components in voxels as large as the
        # pixels, on the axes of the sky, and the centre of the first
        self._cube: np.ndarray | None = None
        self._first = np.zeros(3)

    def add_disk(self, loaded: LoadedLight, disk: FlatComponent) -> None:
        """Add a disk without thickness."""
        size, step = self._size, self._step / _POINTS
        # A disk can be turned about its axis, so it is wide enough for
        # the corners of the field. The points are centred on those of a
        # pixel, so that a disk that lies in the plane is exact.
        margin = math.ceil((math.sqrt(2) - 1) / 2 * size)
        n = _POINTS * (size + 2 * margin)
        first = -(n - 1) / 2 * step
        light = loaded.evaluate(
            disk.values, [disk.index], (n, n), (step, step),
            disk.centre + first)
        axis = first + step * np.arange(n)
        x, y = (points.ravel() for points in np.meshgrid(axis, axis))
        x, y, z = self._turn @ disk.lifted(
            np.stack([x, y, np.zeros(x.size)], axis=-1)).T
        i, j = (
            np.floor(u / self._step + size / 2).astype(int) for u in (x, y))
        k = np.rint(z / self._step).astype(int)
        is_in = (i >= 0) & (i < size) & (j >= 0) & (j < size) \
            & (k >= 0) & (k <= self._top)
        self._points.append((
            k[is_in], (j * size + i)[is_in],
            light.ravel()[is_in] / _POINTS ** 2))

    def add_volume(
            self, loaded: LoadedLight, components: list[int],
            values: ParamValues, centre: np.ndarray
    ) -> None:
        """
        Add components that have a thickness. `centre` is the centre of
        the galaxy (x, y, z), in arcsec.
        """
        half = self._step * self._size / 2
        corners = np.array(list(itertools.product(
            (-half, half), (-half, half), (0, self._top * self._step))))
        # The inverse of a rotation is its transpose. Every point of a
        # slice must lie between the centres of voxels.
        corners = corners @ self._turn
        low = corners.min(axis=0) - self._step / 2
        high = corners.max(axis=0) + self._step / 2
        shape = np.ceil((high - low) / self._step).astype(int)
        self._first = (low + high - (shape - 1) * self._step) / 2
        self._cube = loaded.evaluate(
            values, components, shape, (self._step,) * 3,
            self._first + centre)

    def chosen(self) -> list[int]:
        """Return the layers to show (see GalaxySlices)."""
        light = self._light()
        last = int(np.flatnonzero(light).max(initial=0))
        above = light[1:last + 1]
        layers = {0}
        for fraction in _FRACTIONS:
            fallen = np.flatnonzero(above <= fraction * light[0])
            layers.add(int(fallen[0]) + 1 if len(fallen) else last)
        return sorted(layers)

    def slices(self, layers: list[int]) -> np.ndarray:
        """Return the light of the pixels of some layers (n, ny, nx)."""
        size = self._size
        light = self._sampled(np.array(layers), size, 1)
        for k, pixel, value in self._points:
            for i, layer in enumerate(layers):
                light[i] += np.bincount(
                    pixel[k == layer], value[k == layer], size ** 2
                ).reshape(size, size)
        return light

    def _light(self) -> np.ndarray:
        """Return the light of each layer, from the plane upwards."""
        nlayers = self._top + 1
        light = _SPARSE ** 2 * self._sampled(
            np.arange(nlayers), self._size // _SPARSE, _SPARSE
        ).sum(axis=(1, 2))
        for k, _, value in self._points:
            light += np.bincount(k, value, nlayers)
        return light

    def _height_of(self, extent: Extent) -> float:
        """
        Return how high above the plane light can be seen in the field,
        in arcsec.
        """
        x, y, z = self._turn @ extent.points.T
        reach = self._step * self._size / 2 + extent.margin
        is_in = (np.abs(x) <= reach) & (np.abs(y) <= reach)
        return float(z.max(where=is_in, initial=0.0)) + extent.margin

    def _sampled(
            self, layers: np.ndarray, size: int, sparse: int) -> np.ndarray:
        """
        Return the light of the volume in some layers, at `size` by
        `size` points that are `sparse` pixels apart.
        """
        if self._cube is None:
            return np.zeros((len(layers), size, size))
        u = (np.arange(size) - (size - 1) / 2) * sparse * self._step
        z, y, x = np.meshgrid(layers * self._step, u, u, indexing='ij')
        points = np.stack([x, y, z], axis=-1) @ self._turn
        voxels = (points - self._first) / self._step
        return scipy.ndimage.map_coordinates(
            self._cube, np.moveaxis(voxels[..., ::-1], -1, 0), order=1,
            mode='nearest', prefilter=False)
