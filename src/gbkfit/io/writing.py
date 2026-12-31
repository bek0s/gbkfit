"""
Writing data as FITS files with world coordinates: data on the grid of
the model (see write_data), and spectra of regions, of the model
(see write_spectra) or of data read from files (see spectra_header). The
headers are made here, and the FITS format writes them
(see formats.fits.write_image).
"""

from collections.abc import Mapping
from typing import Any

import astropy.io.fits
import astropy.wcs
import numpy as np

import gbkfit.units
from gbkfit.config import InputError
from gbkfit.grid import Coords, SkyProjection
from .beams import Beam, beam_keywords, beams_hdu
from .formats import write_image
from .headers import parse_wcs, with_shape
from .spectral import specsys, velocity_axis_keywords


__all__ = [
    'spectra_header',
    'write_data',
    'write_spectra'
]


# The axis along x of spectra of regions: the index of each, from 0
_REGIONS_AXIS = dict(
    CTYPE1='LINEAR',
    CRPIX1=1.0,
    CDELT1=1.0,
    CRVAL1=0.0)


def write_data(
        filename: str,
        data: np.ndarray,
        coords: Coords,
        spectral_axis: int | None = None,
        *,
        unit: gbkfit.units.AnyUnit | None = None,
        beam: Beam | None = None,
        cards: Mapping[str, Any] | None = None,
        checksum: bool = False,
        overwrite: bool = False
) -> None:
    """
    Write data with the world coordinates of the model to a FITS file.

    The axes of the data are the x and y axes of the sky (in the
    projection of the coordinates, see SkyProjection), alone
    (spectral_axis = None) or followed by the spectral axis
    (spectral_axis = 2, a velocity) or by a position along the line of
    sight (spectral_axis = None, in arcsec); or a position along a slit
    (in arcsec from its reference pixel) followed by the spectral axis
    (spectral_axis = 1); or the spectral axis alone (spectral_axis = 0).

    Parameters
    ----------
    filename : str
        The name of the file.
    data : np.ndarray
        The data.
    coords : Coords
        Their world coordinates.
    spectral_axis : int, optional
        The index of their spectral axis (FITS order, from 0), if any.
    beam : Beam, optional
        Their beam, if known: its keywords (see beam_keywords), or, of a
        beam for each channel, the table of them of CASA (BEAMS). Data
        without a spectral axis have no place for the latter.
    unit, cards, checksum, overwrite : optional
        As write_image.

    Raises
    ------
    ValueError
        For data of another layout.
    """
    header = _header_from_coords(coords, data.ndim, spectral_axis)
    write_image(
        filename, data, header, unit=unit, cards=cards,
        tables=_add_beam(header, beam, spectral_axis is not None),
        checksum=checksum, overwrite=overwrite)


def write_spectra(
        filename: str,
        data: np.ndarray,
        coords: Coords,
        *,
        unit: gbkfit.units.AnyUnit | None = None,
        beam: Beam | None = None,
        cards: Mapping[str, Any] | None = None,
        checksum: bool = False,
        overwrite: bool = False
) -> None:
    """
    Write spectra of regions to a FITS file.

    The regions are along x (their index, from 0), and the velocity
    along y (see SpectraData).

    Parameters
    ----------
    filename : str
        The name of the file.
    data : np.ndarray
        The spectra, of shape (nchannels, nregions).
    coords : Coords
        The world coordinates of their spectral axis (of one axis).
    beam : Beam, optional
        Their beam, if known (see write_data).
    unit, cards, checksum, overwrite : optional
        As write_image.
    """
    header = _spectra_header_from_coords(coords)
    write_image(
        filename, data, header, unit=unit, cards=cards,
        tables=_add_beam(header, beam, True), checksum=checksum,
        overwrite=overwrite)


def spectra_header(
        source: str, header: astropy.io.fits.Header, nregions: int
) -> astropy.io.fits.Header:
    """
    Return the header of the spectra of regions of the data of a header,
    as write_spectra writes them: the regions along x (their index, from
    0), and the spectral axis of the data along y, as the header states
    it (e.g. of logarithmic wavelengths, WAVE-LOG), with its rest, its
    frame and the medium of its wavelengths.

    Parameters
    ----------
    source : str
        The file of the header, for messages.
    header : Header
        The header of the data.
    nregions : int
        The number of regions.

    Returns
    -------
    Header
        The header of the spectra.

    Raises
    ------
    ValueError
        If the data have no spectral axis.
    """
    wcs = parse_wcs(source, header)
    if wcs.wcs.spec < 0:
        raise InputError(f"{source}: the data have no spectral axis")
    spectral = wcs.sub([wcs.wcs.spec + 1])
    spectra = astropy.wcs.WCS(
        astropy.io.fits.Header({'WCSAXES': 2, **_REGIONS_AXIS}))
    spectra.wcs.ctype[1] = spectral.wcs.ctype[0]
    spectra.wcs.cunit[1] = spectral.wcs.cunit[0]
    spectra.wcs.crpix[1] = spectral.wcs.crpix[0]
    spectra.wcs.crval[1] = spectral.wcs.crval[0]
    spectra.wcs.cdelt[1] = spectral.pixel_scale_matrix[0, 0]
    spectra.wcs.restfrq, spectra.wcs.restwav = (
        spectral.wcs.restfrq, spectral.wcs.restwav)
    spectra.wcs.specsys = spectral.wcs.specsys
    result = spectra.to_header()
    if 'AIRORVAC' in header:
        result['AIRORVAC'] = header['AIRORVAC']
    nchannels = int(header[f'NAXIS{wcs.wcs.spec + 1}'])
    return with_shape(result, (nchannels, nregions))


def _header_from_coords(
        coords: Coords, ndim: int, spectral_axis: int | None
) -> astropy.io.fits.Header:
    """
    Return the header of the world coordinates of the model (see Coords)
    of data of ndim axes, of which the spectral axis is spectral_axis
    (see write_data), with the frame of their velocities (SPECSYS).

    Raises
    ------
    ValueError
        For data of another layout.
    """
    header = astropy.io.fits.Header()
    if spectral_axis == 0 and ndim == 1:
        header.update(velocity_axis_keywords(coords, 1))
    elif spectral_axis is None and ndim == 2:
        header.update(_sky_keywords(coords))
    elif spectral_axis == 2 and ndim == 3:
        header.update(_sky_keywords(coords))
        header.update(velocity_axis_keywords(coords, 3))
    elif spectral_axis is None and ndim == 3:
        header.update(_sky_keywords(coords))
        header.update(_offset_keywords(
            3, coords.step[2], coords.rpix[2], coords.rval[2]))
    elif spectral_axis == 1 and ndim == 2:
        # The position along the slit is an offset from its reference
        header.update(_offset_keywords(
            1, coords.step[0], coords.rpix[0], 0.0))
        header.update(velocity_axis_keywords(coords, 2))
    else:
        raise ValueError(
            f"unsupported data: {ndim} axes, of which the spectral "
            f"axis is {spectral_axis}")
    return _with_frame(header, coords)


def _spectra_header_from_coords(coords: Coords) -> astropy.io.fits.Header:
    """
    Return the header of spectra of regions (see write_spectra): the
    regions along x (see _REGIONS_AXIS), and the world coordinates of
    their spectral axis (of one axis) along y, with the frame of their
    velocities (SPECSYS).
    """
    return _with_frame(
        astropy.io.fits.Header(
            {**_REGIONS_AXIS, **velocity_axis_keywords(coords, 2, 0)}),
        coords)


def _add_beam(
        header: astropy.io.fits.Header, beam: Beam | None, channels: bool
) -> list[astropy.io.fits.BinTableHDU]:
    """
    Add the beam of data, if any, to their header, and return the tables
    to write after them: of a beam for each channel, the one of those of
    data with channels (see write_data).
    """
    if beam is None:
        return []
    if np.ndim(beam.bmaj) == 0:
        header.update(beam_keywords(beam))
        return []
    if not channels:
        return []
    header['CASAMBM'] = (True, 'the beams of the channels are in BEAMS')
    return [beams_hdu(beam)]


def _with_frame(
        header: astropy.io.fits.Header, coords: Coords
) -> astropy.io.fits.Header:
    """
    Return a header with the frame of the velocities of world
    coordinates (SPECSYS), if they have one.
    """
    if coords.spectral is not None and coords.spectral.frame is not None:
        header['SPECSYS'] = specsys(coords.spectral.frame)
    return header


def _sky_keywords(coords: Coords) -> dict[str, float | str]:
    """
    Return the header keywords of the x and y axes on the sky, of the
    projection of the coordinates (see SkyProjection).
    """
    projection = coords.projection or _gnomonic(coords)
    step, rpix = np.array(coords.step[:2]), np.array(coords.rpix[:2])
    crpix = rpix + np.array(projection.centre) / step + 1
    # The rows of the PC matrix are scaled by CDELT, so PC is a rotation
    # only for square pixels
    cdelt = np.array([-step[0], step[1]]) / 3600
    pc = np.array(projection.matrix) * step / cdelt[:, None]
    return dict(projection.keywords) | dict(
        CRPIX1=crpix[0], CRPIX2=crpix[1], CDELT1=cdelt[0], CDELT2=cdelt[1],
        PC1_1=pc[0, 0], PC1_2=pc[0, 1], PC2_1=pc[1, 0], PC2_2=pc[1, 1])


def _gnomonic(coords: Coords) -> SkyProjection:
    """
    Return the gnomonic projection (TAN) of ICRS around the reference
    pixel of world coordinates.
    """
    # The +y axis points to the position angle rota, and the +x axis to
    # rota - 90 (east is to the left of north). Intermediate world x
    # points east and y north.
    rota = np.radians(coords.rota)
    matrix = np.array([
        [-np.cos(rota), np.sin(rota)], [np.sin(rota), np.cos(rota)]]) / 3600
    return SkyProjection(
        (('CTYPE1', 'RA---TAN'), ('CTYPE2', 'DEC--TAN'),
         ('CUNIT1', 'deg'), ('CUNIT2', 'deg'),
         ('CRVAL1', coords.rval[0]), ('CRVAL2', coords.rval[1]),
         ('RADESYS', 'ICRS')),
        (0.0, 0.0), tuple(tuple(row) for row in matrix.tolist()))


def _offset_keywords(
        n: int,
        step: float,
        rpix: float,
        rval: float
) -> dict[str, float | str]:
    """
    Return the header keywords of an offset in arcsec, FITS axis n.
    """
    return {
        f'CTYPE{n}': 'OFFSET', f'CUNIT{n}': 'arcsec', f'CDELT{n}': step,
        f'CRPIX{n}': rpix + 1, f'CRVAL{n}': rval}
