"""The routes of the views of cubes. Arrays are frames (see frames)."""

from typing import Literal

import numpy as np
from fastapi import APIRouter, Response

from gbkfit_server.api.dependencies import (
    FRAME_RESPONSES,
    ReadingDep,
    ServerDep,
)
from gbkfit_server.processes import frames
from gbkfit_server.views.measures import ProfilesView, SpectrumView


__all__ = [
    'router'
]


router = APIRouter()


@router.get(
    '/views/channel/{path:path}', response_class=Response,
    responses=FRAME_RESPONSES)
def view_channel(
        server: ServerDep, path: str, hdu: int, channel: int,
        reading: ReadingDep
) -> Response:
    """
    Return a channel of a cube (an array of a file of data, in the
    orientation of the model, its spectral axis read so, see _reading)
    as a frame of one array (ny, nx), with the number of channels of the
    cube, the coordinate of the channel along the spectral axis and its
    unit (null if unknown; see SpectrumView), the range of the values of
    the cube for colours, and the least and the greatest of its values
    (extent; null if it has none).
    """
    cube = server.views.cube(path, hdu, reading)
    plane = server.views.channel(path, hdu, channel, reading)
    spectral = None if cube.spectral is None \
        else float(cube.spectral[channel])
    header = dict(
        path=path, hdu=hdu, channel=channel,
        nchannels=cube.values.shape[0], spectral=spectral, unit=cube.unit,
        range=list(cube.range),
        extent=None if cube.extent is None else list(cube.extent))
    return Response(
        frames.array_frame(header, [({}, plane)]),
        media_type='application/octet-stream')


@router.get('/views/spectrum/{path:path}')
def view_spectrum(
        server: ServerDep, path: str, hdu: int, reading: ReadingDep,
        x: int | None = None, y: int | None = None, x0: int | None = None,
        x1: int | None = None, y0: int | None = None, y1: int | None = None,
        errors: Literal['sigma', 'variance', 'inverse_variance']
        | None = None
) -> SpectrumView:
    """
    Return the spectrum of a pixel (x, y) of a cube, or its total
    spectrum (the sum of its pixels in each channel): of all of them, or
    of a region (x0 to x1, y0 to y1, inclusive); of a cube of errors of
    a kind (errors), the error of that sum; its spectral axis read so
    (see _reading).
    """
    region = None
    if x0 is not None and x1 is not None \
            and y0 is not None and y1 is not None:
        region = x0, x1, y0, y1
    values = server.views.spectrum(path, hdu, x, y, region, reading, errors)
    cube = server.views.cube(path, hdu, reading)
    return SpectrumView(
        values=_listed(values),
        spectral=None if cube.spectral is None else cube.spectral.tolist(),
        unit=cube.unit)


@router.get(
    '/views/moments/{path:path}', response_class=Response,
    responses=FRAME_RESPONSES)
def view_moments(
        server: ServerDep, path: str, hdu: int, reading: ReadingDep,
        snr: float = 5,
        method: Literal['moments', 'gauss_hermite'] = 'moments',
        data: str | None = None, line: str | None = None,
        error: str | None = None,
        c0: int | None = None, c1: int | None = None
) -> Response:
    """
    Return the quick moment maps of a cube (NaN where they are not
    defined) as a frame of arrays (ny, nx), named so, of the voxels of
    the mask of its signal grown from seeds of signal-to-noise ratio snr
    (0: of all of them), or, of the model of the data of the cube at the
    path data, if given, where the data or the model has signal
    (see model_moments_of): measured as moments, its flux, velocity,
    dispersion, skewness and kurtosis; or of a Gauss-Hermite series
    fitted to each spectrum, its h3 and h4. The noise is that of the
    cube at the path error, if given, else measured. Its spectral axis
    is read so (see _reading): its channels must be velocities; all of
    them, or from c0 to c1 (inclusive), if given. Of a cube of an
    observation, they are about one of its lines, by name, if given (see
    ObservedInfo).
    """
    channels = None if c0 is None or c1 is None else (c0, c1)
    maps = server.views.moments(
        path, hdu, snr, method, reading, data, line, error, channels)
    arrays = [(dict(name=name), data) for name, data in maps.items()]
    return Response(
        frames.array_frame(dict(path=path, hdu=hdu), arrays),
        media_type='application/octet-stream')


@router.get('/views/profiles')
def view_profiles(
        server: ServerDep, data: str, model: str, error: str | None = None,
        snr: float = 5
) -> ProfilesView:
    """
    Return the global profiles of the data of an observation and its
    model, and the error of that of the data, if given: cubes of one
    shape, each at its path (its array 0, e.g. of
    /views/setup-observed), summed over the pixels of the footprint of
    the signal of the data (its mask grown from seeds of signal-to-noise
    ratio snr, in any channel; see Views.profiles), with the coordinates
    of the channels.
    """
    profiles = server.views.profiles(data, model, error, snr)
    return ProfilesView(
        data=_listed(profiles.data), model=_listed(profiles.model),
        error=None if profiles.error is None else _listed(profiles.error),
        npixels=profiles.npixels,
        spectral=None if profiles.spectral is None
        else profiles.spectral.tolist(),
        unit=profiles.unit)


def _listed(values: np.ndarray) -> list[float | None]:
    """Return values as a list, None where they are not finite."""
    return [float(v) if np.isfinite(v) else None for v in values]


@router.get(
    '/views/fits/{path:path}', response_class=Response,
    responses={200: {'content': {'application/fits': {}}}})
def view_fits(
        server: ServerDep, path: str, kind: str = 'model'
) -> Response:
    """
    Return a cube kept of an array of an observation (e.g. the model of
    /views/setup-observed) as a FITS file, as the observation records
    it, with its world coordinates, and the provenance of a product of
    the kind (see Views.fits).
    """
    return Response(
        server.views.fits(path, kind), media_type='application/fits')


@router.get(
    '/views/pv/{path:path}', response_class=Response,
    responses=FRAME_RESPONSES)
def view_pv(
        server: ServerDep, path: str, hdu: int, pa: float,
        reading: ReadingDep, x: float | None = None, y: float | None = None,
        width: int = 1
) -> Response:
    """
    Return the position-velocity diagram of a cube along a slit through
    the pixel (x, y; by default its centre) at the position angle pa
    (degrees, as the posa of the models), of the width (pixels;
    see Views.pv): a frame of one array, 'pv' (channels, positions; NaN
    where the slit has no pixel), whose header has the positions (pixels
    from the centre, positive towards pa), the coordinates of the
    channels and their unit (none without them), and the size of the
    pixels of the cube (arcsec; none if not known); its spectral axis
    read so (see _reading).
    """
    centre = None if x is None or y is None else (x, y)
    diagram = server.views.pv(path, hdu, pa, centre, width, reading)
    cube = server.views.cube(path, hdu, reading)
    header = dict(
        positions=diagram.positions.tolist(),
        spectral=diagram.velocities.tolist(),
        unit=cube.unit if cube.spectral is not None else None,
        step=cube.step)
    return Response(
        frames.array_frame(
            header, [(dict(name='pv'), diagram.data.astype(np.float32))]),
        media_type='application/octet-stream')
