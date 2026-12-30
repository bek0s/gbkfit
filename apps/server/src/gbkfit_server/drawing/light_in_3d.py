"""
The light of a galaxy in 3d, to look at from any side.

The components with a thickness are drawn as light in voxels. A thin
disk has no thickness that voxels could show. It is drawn as a sheet:
its light seen face-on, and the place of each of its rings in space.

A disk has faint light far beyond its last ring. A client that shows a
part of the galaxy thus gets two grids: a fine one of the part, and one
of all the light. The light then has no edge where the part ends.
"""

import functools
import math

import numpy as np
from pydantic import Field

from gbkfit.params import ParamValues
from gbkfit_server.arrays import ByteArrays
from gbkfit_server.errors import input_errors
from gbkfit_server.model import Model, Point, Vector
from gbkfit_server.rendering.context import RenderContext
from gbkfit_server.rendering.task import RenderTask

from .field import field_width, galaxy_centre, values_of
from .laid_flat import FlatComponent, lay_flat
from .light import GalaxyLightModel, LoadedLight, light_key, load_light
from .light_box import Box, Extent, extents_of
from .orientation import view_turn


__all__ = [
    'GalaxyLight',
    'GalaxyLightRequest',
    'LightBox',
    'LightImage',
    'LightSheet',
    'LightVolume',
    'SheetRing',
    'light_task'
]


# An image of a sheet has this many times more pixels across than a
# volume has voxels
_PIXELS = 4

# The voxels (x, y, z) that find the brightest light on the sky. A map
# of the page has about as many pixels across.
_SKY_GRID = (128, 128, 64)

# The rings of a sheet that is bent, up to its last ring. The page draws
# straight lines between them.
_NRINGS = 96

# The points across a sheet that tell which of it is in the part
_NPOINTS = 129


class LightBox(Model):
    """A box, in arcsec from the centre of the galaxy."""
    low: Vector
    high: Vector


class GalaxyLightRequest(GalaxyLightModel):
    """A request for the light of a galaxy in 3d."""
    size: int = Field(64, ge=16, le=256)
    """The number of voxels along the longest side of the part."""
    subpixels: int = Field(1, ge=1, le=4)
    """
    The lines of sight through each voxel, along x and along y. The
    light of a voxel is the mean of them. With 1, a layer that is
    thinner than a voxel can show as stripes. The time grows with the
    square of this number.
    """
    part: LightBox | None = None
    """
    The part of the galaxy that is shown. If it is null, the part is the
    field of the maps, and as deep as it is wide.
    """


class LightVolume(Model):
    """
    Light in voxels, in an array (nz, ny, nx) of bytes. A byte b stands
    for the light `brightest` * (b / 255)^4.
    """
    array: str
    """The name of the array."""
    step: float
    """The size of the voxels, in arcsec."""
    first: Vector
    """The centre of the first voxel."""
    brightest: float
    """
    The brightest light, in the unit of the maps per arcsec along the
    line of sight.
    """


class LightImage(Model):
    """
    The light of a sheet seen face-on, in an array (ny, nx) of bytes. A
    byte b stands for the light `brightest` * (b / 255)^4.
    """
    array: str
    """The name of the array."""
    step: float
    """The size of the pixels, in arcsec."""
    first: Point
    """
    The centre of the first pixel, in arcsec from the centre of the
    sheet.
    """
    brightest: float
    """The brightest light, in the unit of the maps."""


class SheetRing(Model):
    """
    A ring of a sheet. The point (x, y) of the image of the sheet is at
    `centre` + x * `x_axis` + y * `y_axis`, for the ring at its distance
    from the centre of the image.
    """
    radius: float
    """In arcsec."""
    centre: Vector
    x_axis: Vector
    y_axis: Vector


class LightSheet(Model):
    """
    The light of a disk without thickness. Each piece of the sheet has
    the same light from any side. Seen at an angle, it covers a smaller
    area than in the image, and is brighter by the ratio of the two
    areas. The sheet is linear between two rings.
    """
    images: tuple[LightImage, ...]
    """
    The images, from the coarsest to the finest. Each lies inside the
    one before it.
    """
    rings: tuple[SheetRing, ...]
    """From the centre outwards."""


class GalaxyLight(ByteArrays):
    """
    The light of a galaxy in 3d, without the dust that dims it. Its
    brightness seen from a side is the sum along the line of sight, over
    the volume and the sheets. The positions are in arcsec from the
    centre of the galaxy, as the galaxy is on the sky.
    """
    volumes: tuple[LightVolume, ...]
    """
    The light of the components that have a thickness, from the coarsest
    volume to the finest. Each lies inside the one before it, and shows
    the same light. Empty if there is no such light.
    """
    sheets: tuple[LightSheet, ...]
    """The disks without thickness."""
    brightest: float
    """
    The brightest light of the galaxy as it is on the sky, in the unit
    of the maps. A thin disk that is edge-on shows no light there. If
    there is no other light, it is its brightest light seen face-on.
    """
    face_on: tuple[Vector, Vector, Vector]
    """
    The rows of the rotation that turns the galaxy face-on, for x, y and
    the line of sight.
    """
    field_width: float
    """The width of the field of the maps, in arcsec."""


def light_task(
        asked: GalaxyLightRequest
) -> RenderTask[tuple[GalaxyLight, dict[str, np.ndarray]]]:
    """Return the task that draws the light of a galaxy in 3d."""
    return RenderTask(
        f"{asked.full_title} in 3d",
        functools.partial(_draw_light, asked=asked), light_key(asked))


def _draw_light(
        context: RenderContext, asked: GalaxyLightRequest
) -> tuple[GalaxyLight, dict[str, np.ndarray]]:
    """Draw the light of a galaxy in 3d (see GalaxyLight)."""
    loaded = load_light(context, asked)
    galaxy = loaded.galaxy
    emitters = loaded.emitters(asked.component)
    values, _ = values_of(context, asked, galaxy)
    context.tell('evaluating')
    width = field_width(loaded.radius)
    part = Box(np.full(3, -width / 2), np.full(3, width / 2)) \
        if asked.part is None \
        else Box(np.array(asked.part.low), np.array(asked.part.high))
    arrays: dict[str, np.ndarray] = {}
    with input_errors():
        centre = np.array([*galaxy_centre(galaxy, values), 0.0])
        components = lay_flat(loaded, emitters, values, centre[:2])
        seen = [
            (component, extent) for component, extent in zip(
                components, extents_of(loaded, components), strict=True)
            if extent is not None]
        volumes = _volumes(
            loaded, values, centre,
            {component.index: extent.box for component, extent in seen
             if not loaded.is_thin(component.index)},
            part, asked.size, asked.subpixels, arrays)
        sheets = tuple(
            _sheet(loaded, component, extent, part, asked.size, arrays)
            for component, extent in seen if loaded.is_thin(component.index))
        brightest = _brightest_on_the_sky(
            loaded, emitters, values, centre, width, functools.reduce(
                Box.__or__, (extent.box for _, extent in seen))
        ) if seen else 0.0
        # A thin disk that is edge-on shows no light on the sky
        if brightest == 0:
            brightest = max(
                (image.brightest for sheet in sheets
                 for image in sheet.images), default=0.0)
        turn = view_turn(galaxy, values, 'face-on')
    return GalaxyLight(
        volumes=volumes, sheets=sheets, brightest=brightest,
        face_on=_vectors(np.eye(3) if turn is None else turn),
        field_width=width), arrays


def _brightest_on_the_sky(
        loaded: LoadedLight, components: list[int], values: ParamValues,
        centre: np.ndarray, width: float, whole: Box
) -> float:
    """
    Return the brightest light of components in the field of the maps.
    It does not depend on the grids of the answer, so that a client can
    draw a finer answer with the same colours.

    Parameters
    ----------
    loaded : LoadedLight
        The galaxy.
    components : list of int
        The indices of the components.
    values : dict
        The values of the parameters of the galaxy.
    centre : ndarray
        The centre of the galaxy (x, y, z), in arcsec.
    width : float
        The width of the field, in arcsec.
    whole : Box
        The box of all the light.
    """
    field = Box(
        np.array([-width / 2, -width / 2, whole.low[2]]),
        np.array([width / 2, width / 2, whole.high[2]]))
    step = field.size / _SKY_GRID
    light = loaded.evaluate(
        values, components, _SKY_GRID, step, field.low + step / 2 + centre)
    return float(light.sum(axis=0).max())


def _volumes(
        loaded: LoadedLight, values: ParamValues, centre: np.ndarray,
        boxes: dict[int, Box], part: Box, size: int, subpixels: int,
        arrays: dict[str, np.ndarray]
) -> tuple[LightVolume, ...]:
    """
    Return the volumes of the light of the components that have a
    thickness (see GalaxyLight), and add their arrays.

    Parameters
    ----------
    loaded : LoadedLight
        The galaxy.
    values : dict
        The values of the parameters of the galaxy.
    centre : ndarray
        The centre of the galaxy (x, y, z), in arcsec.
    boxes : dict of Box
        The box of the light of each component, by its index.
    part : Box
        The part that is shown.
    size : int
        The number of voxels along the longest side of the part.
    subpixels : int
        The lines of sight through each voxel, along x and along y.
    arrays : dict of ndarray
        The arrays of the answer.
    """
    if not boxes:
        return ()
    whole = functools.reduce(Box.__or__, boxes.values())
    drawn = [] if part.holds(whole) else [whole]
    if np.all((whole & part).size > 0):
        drawn.append(whole & part)
    volumes = []
    for box in drawn:
        step = float(box.size.max()) / size
        shape = np.maximum(np.ceil(box.size / step - 1e-6), 1).astype(int)
        first = (box.low + box.high - (shape - 1) * step) / 2
        light = _mean_light(
            loaded, values, list(boxes), shape, step, first + centre,
            subpixels)
        name = f'volume{len(volumes)}'
        arrays[name], brightest = _as_bytes(light)
        volumes.append(LightVolume(
            array=name, step=step, first=_vector(first),
            brightest=brightest / step))
    return tuple(volumes)


def _mean_light(
        loaded: LoadedLight, values: ParamValues, components: list[int],
        shape: np.ndarray, step: float, first: np.ndarray, subpixels: int
) -> np.ndarray:
    """
    Return the light of components on a grid of voxels (see
    LoadedLight.evaluate). It is the mean of several grids, one for each
    line of sight through a voxel (see GalaxyLightRequest).
    """
    moves = ((np.arange(subpixels) + 0.5) / subpixels - 0.5) * step
    grids = (
        loaded.evaluate(
            values, components, shape, (step,) * 3, first + (x, y, 0))
        for y in moves for x in moves)
    light = next(grids)
    for grid in grids:
        light += grid
    light /= subpixels ** 2
    return light


def _sheet(
        loaded: LoadedLight, component: FlatComponent, extent: Extent,
        part: Box, size: int, arrays: dict[str, np.ndarray]
) -> LightSheet:
    """
    Return the sheet of a disk without thickness (see GalaxyLight), and
    add the arrays of its images.
    """
    half = float(extent.half.max())
    squares = [(np.full(2, -half), 2 * half)]
    shown = _shown_square(component, half, part)
    if shown is not None:
        # The whole disk can be in the part
        if shown[1] >= 2 * half:
            squares = []
        squares.append(shown)
    npixels = size * _PIXELS
    images = []
    for low, width in squares:
        step = width / npixels
        first = low + step / 2
        name = f'sheet{component.index}/{len(images)}'
        arrays[name], brightest = _as_bytes(loaded.evaluate(
            component.values, [component.index], (npixels,) * 2,
            (step,) * 2, first + component.centre))
        images.append(LightImage(
            array=name, step=step, first=(float(first[0]), float(first[1])),
            brightest=brightest))
    # The corners of the images are the farthest
    farthest = math.sqrt(2) * half
    radii = np.array([0.0, farthest])
    if component.is_bent:
        # Beyond the last ring, the disk is flat
        last = min(component.radius, farthest)
        radii = np.unique([*np.linspace(0, last, _NRINGS + 1), farthest])
    lifts = component.lifts(radii)
    return LightSheet(images=tuple(images), rings=tuple(
        SheetRing(
            radius=float(radius), centre=_vector(centre),
            x_axis=_vector(turn[:, 0]), y_axis=_vector(turn[:, 1]))
        for radius, centre, turn in zip(radii, *lifts, strict=True)))


def _shown_square(
        component: FlatComponent, half: float, part: Box
) -> tuple[np.ndarray, float] | None:
    """
    Return the square of a disk laid flat that holds all that is in a
    part of the galaxy: its lowest corner (x, y) and its width, in
    arcsec. Return None if nothing is in the part.

    Parameters
    ----------
    component : FlatComponent
        The disk.
    half : float
        The half width of its light, in arcsec. The square is not larger
        than the light.
    part : Box
        The part of the galaxy.
    """
    points = np.linspace(-half, half, _NPOINTS)
    x, y = (axis.ravel() for axis in np.meshgrid(points, points))
    lifted = component.lifted(np.stack([x, y, np.zeros(x.size)], axis=-1))
    is_in = np.all((lifted >= part.low) & (lifted <= part.high), axis=-1)
    if not is_in.any():
        return None
    margin = points[1] - points[0]
    low = np.array([axis[is_in].min() for axis in (x, y)]) - margin
    high = np.array([axis[is_in].max() for axis in (x, y)]) + margin
    width = min(float((high - low).max()), 2 * half)
    low = np.clip((low + high - width) / 2, -half, half - width)
    return low, width


def _as_bytes(light: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Return light as bytes, and the brightest light (see LightVolume).
    The fourth root keeps faint light, which the logarithmic scale of
    the page shows. Negative light, which a model can have, is 0.
    """
    brightest = float(light.max(initial=0.0))
    if brightest <= 0:
        return np.zeros(light.shape, np.uint8), 0.0
    root = np.sqrt(np.sqrt(np.clip(light, 0, None) / brightest))
    return np.rint(255 * root).astype(np.uint8), brightest


def _vector(values: np.ndarray) -> Vector:
    """Return an array of three numbers as a vector."""
    x, y, z = values.tolist()
    return x, y, z


def _vectors(rows: np.ndarray) -> tuple[Vector, Vector, Vector]:
    """Return the rows of a matrix (3 by 3) as vectors."""
    x, y, z = (_vector(row) for row in rows)
    return x, y, z
