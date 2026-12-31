"""
Files of data for the tests of their preparation.
"""

import os

import astropy.io.fits as fits
import astropy.wcs
import numpy as np

from gbkfit.tasks import prep


# A spectral cube with a degenerate Stokes axis, as radio cubes often
# have: RA/Dec rotated by 30 degrees, and a radio velocity axis
SHAPE = (1, 12, 20, 24)


HEADER = {
    'CTYPE1': 'RA---TAN', 'CRVAL1': 150.0, 'CRPIX1': 12.5,
    'CDELT1': -1 / 3600, 'CUNIT1': 'deg',
    'CTYPE2': 'DEC--TAN', 'CRVAL2': 2.0, 'CRPIX2': 10.5,
    'CDELT2': 1 / 3600, 'CUNIT2': 'deg',
    'PC1_1': np.cos(np.radians(30)), 'PC1_2': -np.sin(np.radians(30)),
    'PC2_1': np.sin(np.radians(30)), 'PC2_2': np.cos(np.radians(30)),
    'CTYPE3': 'VRAD', 'CRVAL3': 1500.0, 'CRPIX3': 6.0,
    'CDELT3': 10.0, 'CUNIT3': 'km/s',
    'CTYPE4': 'STOKES', 'CRVAL4': 1.0, 'CRPIX4': 1.0, 'CDELT4': 1.0,
    'BUNIT': 'Jy/beam'}


# The options of the prep of data that leave them as they are: no crop,
# clipping or padding; and those of spectra, which have channels too
UNCHANGED = dict.fromkeys([
    'roi_spat', 'clip_min', 'clip_max', 'ccl_lcount', 'ccl_pcount',
    'ccl_lratio', 'sclip_sigma', 'nanpad'], None) | dict(
        minify=False, dtype='float32')


UNCHANGED_SPECTRA = UNCHANGED | dict(roi_spec=None)


def write_cube(filename, header=HEADER):
    # A bright blob away from the centre, on a faint background
    z, y, x = np.indices(SHAPE[1:])
    blob = np.exp(-((x - 15) ** 2 + (y - 8) ** 2 + (z - 5) ** 2) / 8)
    data = (blob + 0.01)[None].astype(np.float32)
    fits.writeto(filename, data, fits.Header(header))


def prep_pixel_spectra(filename, **options):
    prep.prep_pixel_spectra(
        filename, None, None, **(UNCHANGED_SPECTRA | options))
    return fits.getdata('prep_cube.fits'), fits.getheader('prep_cube.fits')


def assert_same_world(header_in, header_out, offset):
    """
    The pixel (x, y, z) of the output is the pixel (x, y, z) + offset of
    the input (whose Stokes axis was dropped), at the same world
    coordinates.
    """
    wcs_in = astropy.wcs.WCS(header_in).dropaxis(3)
    wcs_out = astropy.wcs.WCS(header_out)
    pixel = np.array([[0, 0, 0], [3, 2, 1], [7, 5, 4]], float).T
    world_out = wcs_out.pixel_to_world_values(*pixel)
    world_in = wcs_in.pixel_to_world_values(*(pixel + np.c_[offset]))
    np.testing.assert_allclose(world_out, world_in, rtol=0, atol=1e-9)


def written(**files):
    """The files that a task of prep returns: by option, absolute."""
    def path(name):
        return name and os.path.abspath(name)
    return {
        key: [path(name) for name in value] if isinstance(value, list)
        else path(value) for key, value in files.items()}
