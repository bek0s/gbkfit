"""
The sampling of an observation: its field, its slit or its regions on
the sky, and its channels (see Sampling).
"""

import math
from typing import Any

import numpy as np

from gbkfit.grid import Grid, SpectralAxis, SpectralCoords, sky_positions
from gbkfit.observation import (
    ObservationRegionMoments,
    ObservationRegionSpectra,
    ObservationSky,
    ObservationSlitSpectra,
)
from gbkfit_server.model import Model, Point

from .axes import Channels, SpectralCoordinates, velocities_of


__all__ = [
    'NO_SAMPLING',
    'Sampling',
    'SkyField',
    'Slit',
    'channel_velocities',
    'channels_of',
    'field_of',
    'nregions_of',
    'region_map',
    'sampling_of',
    'spectral_coordinates'
]


class SkyField(Model):
    """
    The field of an observation on the sky, as the model measures
    positions: from the reference pixel of its grid, which can be off
    the image.
    """
    centre: Point
    """arcsec"""
    width: float
    """arcsec"""
    height: float
    """arcsec"""
    rotation: float
    """The position angle of its +y axis; degrees."""
    nx: int
    ny: int
    pixel_scale: Point
    """The size of its pixels; arcsec."""


class Slit(Model):
    """The slit of an observation on the sky."""
    centre: Point
    """arcsec, as the model measures positions."""
    length: float
    """arcsec"""
    width: float
    """arcsec"""
    position_angle: float
    """The way that the positions along it increase; degrees."""


class Sampling(Model):
    """
    What an observation samples; null: it has none, or it is not known
    (e.g. of an observation with an error).
    """
    field: SkyField | None
    channels: Channels | None
    slit: Slit | None
    nregions: int | None
    """The number of its regions."""


# That of an observation that cannot be made
NO_SAMPLING = Sampling(field=None, channels=None, slit=None, nregions=None)

# The pixels across a map of apertures, about: fine enough for the shape
# of a fibre of a few pixels of the observation (see region_map)
_MAP_PIXELS = 256

# The observations of data in regions
_IN_REGIONS = (ObservationRegionMoments, ObservationRegionSpectra)


def sampling_of(observation: Any) -> Sampling:
    """Return what an observation samples."""
    return Sampling(
        field=field_of(observation), channels=channels_of(observation),
        slit=_slit_of(observation), nregions=nregions_of(observation))


def field_of(observation: Any) -> SkyField | None:
    """
    Return the field of an observation on the sky: of its grid of pixels
    on the sky, if it has one whose first two axes are x and y; else
    None.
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
    return SkyField(
        centre=centre, width=nx * step[0], height=ny * step[1],
        rotation=float(grid.coords.rota), nx=int(nx), ny=int(ny),
        pixel_scale=step)


def channels_of(observation: Any) -> Channels | None:
    """
    Return the channels of an observation, of velocities, if it has a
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
        **dict(spectral_coordinates(spectral)), first=float(velocities[0]),
        last=float(velocities[-1]), width=step, nchannels=len(velocities))


def spectral_coordinates(axis: SpectralAxis) -> SpectralCoordinates:
    """Return what the velocities of a spectral axis are."""
    return velocities_of(SpectralCoords(
        axis.rest(), axis.medium(), axis.convention(), axis.frame()))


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


def _slit_of(observation: Any) -> Slit | None:
    """Return the slit of an observation, if it has one."""
    if not isinstance(observation, ObservationSlitSpectra):
        return None
    size, coords = observation.grid().size[0], observation.grid().coords
    step = float(coords.step[0])
    middle = float(coords.rval[0] + step * ((size - 1) / 2 - coords.rpix[0]))
    angle = np.radians(observation.slit_pa())
    # From north through east, x to the west
    return Slit(
        centre=(
            float(-np.sin(angle)) * middle, float(np.cos(angle)) * middle),
        length=size * abs(step), width=float(observation.slit_width()),
        position_angle=float(observation.slit_pa()))


def region_map(observation: Any) -> np.ndarray:
    """
    Return the region of each pixel of a map of the field of an
    observation of data in regions (ny, nx; 0-based, -1: in none; see
    nregions_of): bins on their pixels, apertures on finer ones. A
    pixel is in the region that covers at least half of it, the smallest
    of those that overlap; a region too small for that has the pixel
    that it covers the most.
    """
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
    return region.reshape(grid.size[1], grid.size[0])


def _finer(grid: Grid, factor: int) -> Grid:
    """Return a grid, each side of its pixels divided by a factor."""
    coords = grid.coords
    return Grid(
        tuple(size * factor for size in grid.size), coords._replace(
            step=tuple(step / factor for step in coords.step),
            rpix=tuple(
                (rpix + 0.5) * factor - 0.5 for rpix in coords.rpix)),
        grid.spectral_axis)
