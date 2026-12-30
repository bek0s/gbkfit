"""
The sampling of an observation (see Sampling): its field, its slit or
its regions on the sky, and its channels.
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
    The field of an observation on the sky. Positions are measured from
    the reference pixel of the grid, as in the model. This pixel can be
    outside the field.
    """
    centre: Point
    """In arcsec."""
    width: float
    """In arcsec."""
    height: float
    """In arcsec."""
    rotation: float
    """The position angle of the +y axis, in degrees."""
    nx: int
    """The number of pixels along x."""
    ny: int
    """The number of pixels along y."""
    pixel_scale: Point
    """The size of the pixels, in arcsec."""


class Slit(Model):
    """The slit of an observation on the sky."""
    centre: Point
    """In arcsec, from the same origin as positions in the model."""
    length: float
    """In arcsec."""
    width: float
    """In arcsec."""
    position_angle: float
    """
    The direction in which the positions along the slit increase, in
    degrees.
    """


class Sampling(Model):
    """
    The sampling of an observation. A field is null if the observation
    has no such thing, or if it is not known, e.g. because the
    observation has an error.
    """
    field: SkyField | None
    channels: Channels | None
    slit: Slit | None
    nregions: int | None
    """The number of regions."""


# The sampling of an observation that has an error
NO_SAMPLING = Sampling(field=None, channels=None, slit=None, nregions=None)

# About how many pixels a map of apertures has along its longer side
# (see region_map). This shows the shape of a fibre that is only a few
# pixels of the observation wide.
_MAP_PIXELS = 256

# The observations whose data are in regions
_IN_REGIONS = (ObservationRegionMoments, ObservationRegionSpectra)


def sampling_of(observation: Any) -> Sampling:
    """Return the sampling of an observation."""
    return Sampling(
        field=field_of(observation), channels=channels_of(observation),
        slit=_slit_of(observation), nregions=nregions_of(observation))


def field_of(observation: Any) -> SkyField | None:
    """
    Return the field of an observation on the sky. Return None if the
    observation has no grid with the axes x and y.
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
    # The centre is half-way from the first pixel to the last
    centre = (float(x[0, 0] + x[-1, -1]) / 2, float(y[0, 0] + y[-1, -1]) / 2)
    nx, ny = grid.size[:2]
    step = (abs(float(grid.coords.step[0])), abs(float(grid.coords.step[1])))
    return SkyField(
        centre=centre, width=nx * step[0], height=ny * step[1],
        rotation=float(grid.coords.rota), nx=int(nx), ny=int(ny),
        pixel_scale=step)


def channels_of(observation: Any) -> Channels | None:
    """
    Return the channels of an observation, in velocity. Return None if
    the observation has no spectral axis, or if its channels are not
    known (see channel_velocities).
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
    """Return the meaning of the velocities on a spectral axis."""
    return velocities_of(SpectralCoords(
        axis.rest(), axis.medium(), axis.convention(), axis.frame()))


def channel_velocities(axis: SpectralAxis) -> np.ndarray | None:
    """
    Return the velocities of the channels of a spectral axis (km/s).
    Return None if the options of the axis do not define them, e.g.
    because the axis takes them from data.
    """
    size, step, rpix, rval = axis.size(), axis.step(), axis.rpix(), axis.rval()
    if size is None or step is None or rpix is None or rval is None:
        return None
    return rval + step * (np.arange(size) - rpix)


def nregions_of(observation: Any) -> int | None:
    """
    Return the number of regions of an observation. Return None if its
    data are not in regions.
    """
    return observation.regions().nregions() \
        if isinstance(observation, _IN_REGIONS) else None


def _slit_of(observation: Any) -> Slit | None:
    """Return the slit of an observation; None if it has none."""
    if not isinstance(observation, ObservationSlitSpectra):
        return None
    size, coords = observation.grid().size[0], observation.grid().coords
    step = float(coords.step[0])
    middle = float(coords.rval[0] + step * ((size - 1) / 2 - coords.rpix[0]))
    angle = np.radians(observation.slit_pa())
    # The angle is from north through east, and x increases to the west
    return Slit(
        centre=(
            float(-np.sin(angle)) * middle, float(np.cos(angle)) * middle),
        length=size * abs(step), width=float(observation.slit_width()),
        position_angle=float(observation.slit_pa()))


def region_map(observation: Any) -> np.ndarray:
    """
    Return a map of the regions of an observation whose data are in
    regions (see nregions_of). The value of a pixel is the index of its
    region, or -1 if it is in no region.

    The map of bins has the pixels of the bins. The map of apertures has
    finer pixels than the observation. A pixel belongs to a region that
    covers at least half of it. If there are several such regions, it
    belongs to the smallest. A region that covers no pixel by half gets
    the pixel that it covers the most.

    Returns
    -------
    ndarray
        The indices of the regions (ny, nx).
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
    """Return a grid whose pixels are smaller by a factor."""
    coords = grid.coords
    return Grid(
        tuple(size * factor for size in grid.size), coords._replace(
            step=tuple(step / factor for step in coords.step),
            rpix=tuple(
                (rpix + 0.5) * factor - 0.5 for rpix in coords.rpix)),
        grid.spectral_axis)
