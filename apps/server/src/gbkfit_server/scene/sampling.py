"""
The sampling of an observation: its field, its slit or its regions on
the sky, and its channels (see Sampling).
"""

import dataclasses
import math
from typing import Any

import numpy as np
from pydantic import BaseModel

from gbkfit.grid import Grid, SpectralAxis, sky_positions
from gbkfit.observation import (
    ObservationRegionMoments,
    ObservationRegionSpectra,
    ObservationSky,
    ObservationSlitSpectra,
)


__all__ = [
    'Channels',
    'ChannelsInfo',
    'Field',
    'FieldInfo',
    'RegionMap',
    'RegionMapInfo',
    'Sampling',
    'SamplingInfo',
    'Slit',
    'SlitInfo',
    'channel_velocities',
    'channels_of',
    'field_of',
    'nregions_of',
    'regions_of',
    'slit_of'
]


class FieldInfo(BaseModel):
    """
    The field of an observation on the sky (see Field): its centre (x,
    y; arcsec, as the model measures positions, from its reference
    pixel, which can be off the image), its width and height (arcsec),
    the rotation of its pixels (degrees), and its pixels: how many
    across and up, and their size (arcsec).
    """
    centre: tuple[float, float]
    size: tuple[float, float]
    rota: float
    pixels: tuple[int, int]
    step: tuple[float, float]


class SlitInfo(BaseModel):
    """
    The slit of an observation on the sky (see Slit): its centre (x, y;
    arcsec), its length and width (arcsec), and its position angle, the
    way the positions along it increase (degrees).
    """
    centre: tuple[float, float]
    length: float
    width: float
    angle: float


class RegionMapInfo(BaseModel):
    """
    The regions of an observation of data in regions over its field: a
    map of it (its pixels across and up), and the region of each pixel
    (x fastest; 0-based, -1: in none; the smallest of those that
    overlap).
    """
    pixels: tuple[int, int]
    region: list[int]


class ChannelsInfo(BaseModel):
    """
    The channels of an observation: the velocities of the first and the
    last (km/s), their width (km/s) and their number.
    """
    first: float
    last: float
    step: float
    size: int


class SamplingInfo(BaseModel):
    """
    The sampling of an observation alone, as far as the library can make
    it (null for what it has not, or cannot be made): its field on the
    sky, its channels, its slit, and its regions and their number (of
    those of a setup, no slit and no map of the regions).
    """
    field: FieldInfo | None
    channels: ChannelsInfo | None
    slit: SlitInfo | None
    regions: RegionMapInfo | None
    nregions: int | None


@dataclasses.dataclass
class Field:
    """
    The field of an observation on the sky: its centre (x, y; arcsec, as
    the model measures positions: from the reference pixel of its grid,
    see sky_positions; not that pixel itself, which can be off the
    image), its width and height (arcsec), the rotation of its pixels on
    the sky (degrees; see Coords.rota), and its pixels: how many across
    and up, and their size (arcsec).
    """
    centre: tuple[float, float]
    size: tuple[float, float]
    rota: float
    pixels: tuple[int, int]
    step: tuple[float, float]


@dataclasses.dataclass
class Slit:
    """
    The slit of an observation on the sky: its centre (x, y; arcsec, as
    the model measures positions, see Field), its length and its width
    (arcsec), and its position angle, the way the positions along it
    increase (degrees).
    """
    centre: tuple[float, float]
    length: float
    width: float
    angle: float


@dataclasses.dataclass
class RegionMap:
    """
    The regions of an observation of data in regions over its field: a
    map of it of so many pixels across and up, and the region of each
    (x fastest; -1: in none).
    """
    pixels: tuple[int, int]
    region: list[int]


@dataclasses.dataclass
class Channels:
    """
    The channels of an observation: the velocities of the first and of
    the last (km/s, in the convention of its spectral axis), their width
    (km/s) and their number.
    """
    first: float
    last: float
    step: float
    size: int


@dataclasses.dataclass
class Sampling:
    """
    The sampling of an observation, as far as it is known (None for what
    it has not, or what cannot be known, e.g. of an observation with a
    problem): its field on the sky (of a grid of pixels on the sky), its
    channels, its slit, and its regions and their number.
    """
    field: Field | None = None
    channels: Channels | None = None
    slit: Slit | None = None
    regions: RegionMap | None = None
    nregions: int | None = None


# The pixels across a map of apertures, about: fine enough for the shape
# of a fibre of a few pixels of the observation (see RegionMap)
_MAP_PIXELS = 256

# The observations of data in regions
_IN_REGIONS = (ObservationRegionMoments, ObservationRegionSpectra)


def field_of(observation: Any) -> Field | None:
    """
    Return the field of an observation on the sky (see Field): of its
    grid of pixels on the sky, if it has one whose first two axes are x
    and y; else None.
    """
    if not isinstance(observation, ObservationSky):
        return None
    grid = observation.grid()
    spatial = [
        axis for axis in range(len(grid.size))
        if axis != grid.spectral_axis]
    if spatial[:2] != [0, 1]:
        return None
    x, y = sky_positions(grid)
    # The middle of the first and the last pixels: that of the field
    centre = (float(x[0, 0] + x[-1, -1]) / 2, float(y[0, 0] + y[-1, -1]) / 2)
    nx, ny = grid.size[:2]
    step = (abs(float(grid.coords.step[0])), abs(float(grid.coords.step[1])))
    return Field(
        centre, (nx * step[0], ny * step[1]), float(grid.coords.rota),
        (int(nx), int(ny)), step)


def channels_of(observation: Any) -> Channels | None:
    """
    Return the channels of an observation (see Channels), if it has a
    spectral axis of a known number of them; else None.
    """
    spectral = observation.spectral() \
        if isinstance(observation, ObservationSky) else None
    if spectral is None:
        return None
    velocities, step = channel_velocities(spectral), spectral.step()
    if velocities is None or step is None:
        return None
    return Channels(
        float(velocities[0]), float(velocities[-1]), step, len(velocities))


def channel_velocities(axis: SpectralAxis) -> np.ndarray | None:
    """
    Return the velocities of the channels of a spectral axis (km/s);
    None of one that does not give them all (e.g. that takes them from
    data).
    """
    size, step, rpix, rval = axis.size(), axis.step(), axis.rpix(), axis.rval()
    if size is None or step is None or rpix is None or rval is None:
        return None
    return rval + step * (np.arange(size) - rpix)


def nregions_of(observation: Any) -> int | None:
    """
    Return the number of the regions of an observation of data in
    regions; None of the others.
    """
    return observation.regions().nregions() \
        if isinstance(observation, _IN_REGIONS) else None


def slit_of(observation: Any) -> Slit | None:
    """Return the slit of an observation (see Slit), if it has one."""
    if not isinstance(observation, ObservationSlitSpectra):
        return None
    size, coords = observation.grid().size[0], observation.grid().coords
    step = float(coords.step[0])
    middle = float(coords.rval[0] + step * ((size - 1) / 2 - coords.rpix[0]))
    angle = np.radians(observation.slit_pa())
    # From north through east, x to the west
    return Slit(
        (float(-np.sin(angle)) * middle, float(np.cos(angle)) * middle),
        size * abs(step), float(observation.slit_width()),
        float(observation.slit_pa()))


def regions_of(observation: Any) -> RegionMap | None:
    """
    Return the regions of an observation of data in regions, on a map of
    its field (see RegionMap), None of the others: bins on their pixels,
    apertures on finer ones. A pixel is in the region that covers at
    least half of it, the smallest of those that overlap; a region too
    small for that has the pixel that it covers the most.
    """
    if not isinstance(observation, _IN_REGIONS):
        return None
    regions, grid = observation.regions(), observation.grid().spatial()
    if regions.grid() is None:
        grid = _finer(grid, max(1, _MAP_PIXELS // max(grid.size)))
    weights = regions.weights(grid)
    region = np.full(math.prod(grid.size), -1)
    areas = np.asarray(weights.sum(axis=1)).ravel()
    for i in np.argsort(-areas, kind='stable'):
        row = slice(weights.indptr[i], weights.indptr[i + 1])
        pixels, covered = weights.indices[row], weights.data[row]
        region[pixels[covered >= min(0.5, covered.max(initial=0))]] = i
    return RegionMap((int(grid.size[0]), int(grid.size[1])), region.tolist())


def _finer(grid: Grid, factor: int) -> Grid:
    """Return a grid, each side of its pixels divided by a factor."""
    coords = grid.coords
    return Grid(
        tuple(size * factor for size in grid.size), coords._replace(
            step=tuple(step / factor for step in coords.step),
            rpix=tuple(
                (rpix + 0.5) * factor - 0.5 for rpix in coords.rpix)),
        grid.spectral_axis)
