"""
Tests for the data preparation tasks (gbkfit.tasks.prep): the prepared
files keep the world coordinates of the data they were cut from.
"""

import json
import os
from pathlib import Path

import astropy.io.fits as fits
import astropy.wcs
import numpy as np
import pytest
import scipy.ndimage

from gbkfit.config import ConfigError, InputError
from gbkfit.grid import VelocityConvention
from gbkfit.io import read_data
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


def test_crop_keeps_the_world_coordinates():
    write_cube('cube.fits')
    data, header = prep_pixel_spectra(
        'cube.fits', roi_spat=[4, 20, 3, 17], roi_spec=[2, 10])
    assert data.shape == (8, 14, 16)
    assert_same_world(HEADER, header, offset=[4, 3, 2])


def test_minify_keeps_the_world_coordinates():
    write_cube('cube.fits')
    data, header = prep_pixel_spectra('cube.fits', clip_min=0.5, minify=True)
    # The pixels above 0.5 are within 2 pixels of the blob centre
    assert data.shape == (5, 5, 5)
    assert_same_world(HEADER, header, offset=[13, 6, 3])


def test_nanpad_pads_and_keeps_the_world_coordinates():
    write_cube('cube.fits')
    data, header = prep_pixel_spectra('cube.fits', nanpad=2)
    assert data.shape == (16, 24, 28)
    assert np.isnan(data[:2]).all() and np.isnan(data[:, :, -2:]).all()
    np.testing.assert_allclose(data[2:-2, 2:-2, 2:-2].max(), 1.01, rtol=1e-6)
    assert_same_world(HEADER, header, offset=[-2, -2, -2])


def test_squeezed_axes_are_dropped_from_the_header():
    write_cube('cube.fits')
    data, header = prep_pixel_spectra('cube.fits')
    assert data.ndim == 3
    assert header['NAXIS'] == 3
    assert astropy.wcs.WCS(header).naxis == 3
    assert 'CTYPE4' not in header
    # The keywords that are not about coordinates are kept, and the unit
    # is written as gbkfit writes units
    assert header['BUNIT'] == 'Jy beam-1'
    assert_same_world(HEADER, header, offset=[0, 0, 0])


def test_headers_without_coordinates_get_none():
    write_cube('cube.fits', header={'BUNIT': 'Jy/beam'})
    _, header = prep_pixel_spectra('cube.fits', roi_spat=[4, 20, 3, 17])
    assert 'CRPIX1' not in header and 'CTYPE1' not in header
    assert header['BUNIT'] == 'Jy beam-1'


@pytest.mark.parametrize('nanpad', [None, 1])
def test_image_crop_keeps_the_world_coordinates(nanpad):
    header_in = {
        k: v for k, v in HEADER.items()
        if k[-1] in '12' or k == 'BUNIT'}
    image = np.ones((20, 24), np.float32)
    fits.writeto('image.fits', image, fits.Header(header_in))
    prep_pixel_brightness('image.fits', roi_spat=[4, 20, 3, 17], nanpad=nanpad)
    header = fits.getheader('prep_image.fits')
    pad = nanpad or 0
    pixel = np.array([[0, 0], [5, 7]], float).T
    world_out = astropy.wcs.WCS(header).pixel_to_world_values(*pixel)
    world_in = astropy.wcs.WCS(fits.Header(header_in)).pixel_to_world_values(
        *(pixel + np.c_[[4 - pad, 3 - pad]]))
    np.testing.assert_allclose(world_out, world_in, rtol=0, atol=1e-9)


def test_pixel_moments_crop_and_nanpad_keep_the_world_coordinates():
    header_in = fits.Header({
        k: v for k, v in HEADER.items() if k[-1] in '12'})
    for name in ['moment0', 'moment1']:
        fits.writeto(f'{name}.fits', np.ones((20, 24), np.float32), header_in)
    prep_pixel_moments(
        ['moment0.fits', 'moment1.fits'], roi_spat=[4, 20, 3, 17], nanpad=1)
    pixel = np.array([[0, 0], [5, 7]], float).T
    world_in = astropy.wcs.WCS(header_in).pixel_to_world_values(
        *(pixel + np.c_[[3, 2]]))
    for name in ['moment0', 'moment1']:
        data = fits.getdata(f'prep_{name}.fits')
        header = fits.getheader(f'prep_{name}.fits')
        assert data.shape == (16, 18)
        assert np.isnan(data[0]).all()
        world_out = astropy.wcs.WCS(header).pixel_to_world_values(*pixel)
        np.testing.assert_allclose(world_out, world_in, rtol=0, atol=1e-9)


def written(**files):
    """The files that a task of prep returns: by option, absolute."""
    def path(name):
        return name and os.path.abspath(name)
    return {
        key: [path(name) for name in value] if isinstance(value, list)
        else path(value) for key, value in files.items()}


def prep_pixel_brightness(filename, **options):
    options = UNCHANGED | options
    file_m = options.pop('file_m', None)
    prep.prep_pixel_brightness(filename, None, file_m, **options)
    return fits.getdata('prep_image.fits')


def prep_pixel_moments(filenames, **options):
    prep.prep_pixel_moments(filenames, None, None, **(UNCHANGED | options))


def test_the_files_written_are_returned_by_the_options_of_their_inputs():
    # The errors also when the task makes them (of the noise it adds);
    # of moment maps, a list each, None for a map without, and the
    # footprint, one for all
    header = fits.Header({k: v for k, v in HEADER.items() if k[-1] in '12'})
    for name in ['mom0', 'mom1', 'emom1', 'field']:
        fits.writeto(f'{name}.fits', np.ones((20, 24), np.float32), header)
    assert prep.prep_pixel_brightness(
        'mom0.fits', None, None, add_noise=0.1, seed=1, **UNCHANGED
    ) == written(file_d='prep_mom0.fits', file_e='prep_mom0_error.fits')
    assert prep.prep_pixel_moments(
        ['mom0.fits', 'mom1.fits'], [None, 'emom1.fits'], None,
        file_f='field.fits', **UNCHANGED
    ) == written(
        file_d=['prep_mom0.fits', 'prep_mom1.fits'],
        file_e=[None, 'prep_mom1_error.fits'],
        file_f='prep_mom0_footprint.fits')


def test_sigma_clipping_removes_the_outliers():
    data = np.random.default_rng(1).normal(size=(32, 32)).astype(np.float32)
    data[5, 5] = 50
    fits.writeto('image.fits', data)
    prepared = prep_pixel_brightness('image.fits', sclip_sigma=3, sclip_iters=5)
    assert np.isnan(prepared[5, 5])
    assert np.isfinite(prepared).sum() > 1000


def test_the_mask_file_is_applied():
    fits.writeto('image.fits', np.ones((8, 8), np.float32))
    mask = np.ones((8, 8), np.float32)
    mask[:, :4] = 0
    fits.writeto('mask.fits', mask)
    prepared = prep_pixel_brightness('image.fits', file_m='mask.fits')
    assert np.isnan(prepared[:, :4]).all()
    assert np.isfinite(prepared[:, 4:]).all()


def test_connected_components_see_the_clipping():
    # Two islands above a background that clip_min removes: the largest
    # island only is kept
    data = np.full((16, 16), -1, np.float32)
    data[2:8, 2:8] = 5
    data[10:13, 10:13] = 5
    fits.writeto('image.fits', data)
    prepared = prep_pixel_brightness('image.fits', clip_min=0, ccl_lcount=1)
    assert np.isfinite(prepared).sum() == 36
    # No island large enough: everything is masked, without an error
    prepared = prep_pixel_brightness('image.fits', clip_min=0, ccl_pcount=100,
                          ccl_lratio=0.5)
    assert np.isnan(prepared).all()


def test_sigma_clipping_sees_the_kept_pixels_only():
    # A source of values from 9.9 to 10.1 (no outliers) above a
    # background of -1 that clip_min removes: the sigma clipping of the
    # source alone keeps it all (with the background in its statistics,
    # it clipped it)
    data = np.full((30, 30), -1, np.float32)
    data[10:20, 10:20] = np.linspace(9.9, 10.1, 100).reshape(10, 10)
    fits.writeto('image.fits', data)
    prepared = prep_pixel_brightness('image.fits', clip_min=0, sclip_sigma=3)
    assert np.isfinite(prepared).sum() == 100


def test_minify_without_valid_pixels_is_an_error():
    fits.writeto('image.fits', np.full((8, 8), -1, np.float32))
    with pytest.raises(Exception, match="no valid pixels"):
        prep_pixel_brightness('image.fits', clip_min=0, minify=True)


def test_pixel_moments_use_the_sigma_clipping_of_each_map():
    rng = np.random.default_rng(1)
    for name in ['moment0', 'moment1']:
        data = rng.normal(size=(32, 32)).astype(np.float32)
        data[5, 5] = 50
        fits.writeto(f'{name}.fits', data)
    prep_pixel_moments(
        ['moment0.fits', 'moment1.fits'], sclip_sigma=[3, 3],
        sclip_iters=[5, 5])
    for name in ['moment0', 'moment1']:
        prepared = fits.getdata(f'prep_{name}.fits')
        assert np.isnan(prepared[5, 5])
        assert np.isfinite(prepared).sum() > 1000


def with_cd(header):
    """
    The header with CDi_j (CDELTi times PCi_j) instead of PC and CDELT.
    """
    out = {
        k: v for k, v in header.items() if not k.startswith(('PC', 'CDELT'))}
    for i in range(1, 5):
        for j in range(1, 5):
            pc = header.get(f'PC{i}_{j}', float(i == j))
            if pc:
                out[f'CD{i}_{j}'] = header[f'CDELT{i}'] * pc
    return out


@pytest.mark.parametrize('header', [
    dict(HEADER, CDELT3=-10.0), with_cd(dict(HEADER, CDELT3=-10.0))],
    ids=['pc', 'cd'])
def test_decreasing_velocity_is_reversed(header):
    # The model needs increasing velocities; each channel keeps its
    # velocity (and each pixel its position on the sky)
    write_cube('cube.fits', header)
    data, header_out = prep_pixel_spectra('cube.fits')
    np.testing.assert_array_equal(data, fits.getdata('cube.fits')[0, ::-1])
    nz = SHAPE[1]
    pixel = np.array([[0, 0, 0], [3, 2, 4], [7, 5, nz - 1]], float).T
    flipped = pixel.copy()
    flipped[2] = nz - 1 - pixel[2]
    world_out = astropy.wcs.WCS(header_out).pixel_to_world_values(*pixel)
    world_in = astropy.wcs.WCS(fits.Header(header)).dropaxis(3) \
        .pixel_to_world_values(*flipped)
    np.testing.assert_allclose(world_out, world_in, rtol=0, atol=1e-9)
    # The model reads the prepared cube
    _, coords = read_data('prep_cube.fits')
    assert coords.step[2] == pytest.approx(10)


def test_a_missing_reference_pixel_of_the_sky_is_refused():
    # FITS would take 0, GBKFIT none; prep has no option of it: the
    # file is corrected
    header = {
        k: v for k, v in HEADER.items()
        if k[-1] in '12' and not k.startswith('CRPIX')}
    fits.writeto('image.fits', np.ones((20, 24), np.float32),
                 fits.Header(header))
    with pytest.raises(ExceptionGroup) as e:
        prep_pixel_brightness('image.fits')
    assert [(x.config_path, x.message) for x in e.value.exceptions] \
        == [(['rpix'], 'image.fits: CRPIX1 missing'),
            (['rpix'], 'image.fits: CRPIX2 missing')]


C = 299792.458


def test_crops_keep_the_pixels_of_the_ranges():
    # The world coordinates of the crops are tested above
    data = np.arange(np.prod(SHAPE), dtype=np.float32).reshape(SHAPE)
    fits.writeto('cube.fits', data, fits.Header(HEADER))
    prepared, _ = prep_pixel_spectra(
        'cube.fits', roi_spat=[4, 20, 3, 17], roi_spec=[2, 10])
    np.testing.assert_array_equal(prepared, data[0, 2:10, 3:17, 4:20])


def test_crops_are_of_the_pixels_that_the_model_sees():
    # The channels of decreasing velocities are reversed first, as the
    # model reads them
    data = np.arange(np.prod(SHAPE), dtype=np.float32).reshape(SHAPE)
    fits.writeto('cube.fits', data, fits.Header(dict(HEADER, CDELT3=-10.0)))
    prepared, _ = prep_pixel_spectra('cube.fits', roi_spec=[2, 10])
    np.testing.assert_array_equal(prepared, data[0, ::-1][2:10])


@pytest.mark.parametrize('cd', [False, True], ids=['pc', 'cd'])
def test_wavelength_axis_to_optical_velocities(cd):
    # Each channel of a linear wavelength axis gets the optical velocity
    # c (w / rest - 1) of its wavelength, exactly
    header = dict(
        HEADER, CTYPE3='WAVE', CUNIT3='Angstrom', CRVAL3=6500.0,
        CRPIX3=1.0, CDELT3=1.25)
    write_cube('cube.fits', with_cd(header) if cd else header)
    _, header_out = prep_pixel_spectra(
        'cube.fits', spectral=dict(rest='6562.8 Angstrom'))
    assert header_out['CTYPE3'] == 'VOPT'
    data, coords = read_data('prep_cube.fits')
    np.testing.assert_allclose(coords.spectral.rest.to_value('Angstrom'), 6562.8)
    wavelength = 6500 + 1.25 * np.arange(SHAPE[1])
    velocity = coords.rval[2] + (np.arange(SHAPE[1]) - coords.rpix[2]) \
        * coords.step[2]
    np.testing.assert_allclose(
        velocity, C * (wavelength / 6562.8 - 1), rtol=0, atol=1e-6)


@pytest.mark.parametrize('ctype, medium', [
    ('WAVE', 'vacuum'), ('AWAV', 'air')])
def test_wavelength_axis_keeps_its_medium(ctype, medium):
    # The velocities and the rest of air wavelengths are in air
    header = dict(
        HEADER, CTYPE3=ctype, CUNIT3='Angstrom', CRVAL3=6500.0,
        CRPIX3=1.0, CDELT3=1.25)
    write_cube('cube.fits', header)
    prep_pixel_spectra('cube.fits', spectral=dict(rest='6562.8 Angstrom'))
    _, coords = read_data('prep_cube.fits')
    assert coords.spectral.medium == medium


@pytest.mark.parametrize('medium, airorvac', [
    ('vacuum', 'vac'), ('air', 'air')])
def test_optical_velocities_keep_the_medium_given(medium, airorvac):
    # An axis of optical velocities whose header does not state the
    # medium of its wavelengths (AIRORVAC) is in the medium given, which
    # the prepared file states
    write_cube('cube.fits', dict(HEADER, CTYPE3='VOPT', RESTWAV=6562.8e-10))
    _, header_out = prep_pixel_spectra(
        'cube.fits', spectral=dict(medium=medium))
    assert header_out['AIRORVAC'] == airorvac
    _, coords = read_data('prep_cube.fits')
    assert coords.spectral.medium == medium


def test_frequency_axis_to_radio_velocities():
    # A frequency that increases along the axis gives decreasing radio
    # velocities c (1 - f / rest), so the axis is reversed too
    header = dict(
        HEADER, CTYPE3='FREQ', CUNIT3='Hz', CRVAL3=1.419e9, CRPIX3=1.0,
        CDELT3=2e4)
    write_cube('cube.fits', header)
    data, _ = prep_pixel_spectra(
        'cube.fits', spectral=dict(rest='1420.405752 MHz'))
    np.testing.assert_array_equal(data, fits.getdata('cube.fits')[0, ::-1])
    _, coords = read_data('prep_cube.fits')
    np.testing.assert_allclose(coords.spectral.rest.to_value('Hz'), 1.420405752e9)
    frequency = (1.419e9 + 2e4 * np.arange(SHAPE[1]))[::-1]
    velocity = coords.rval[2] + (np.arange(SHAPE[1]) - coords.rpix[2]) \
        * coords.step[2]
    np.testing.assert_allclose(
        velocity, C * (1 - frequency / 1.420405752e9), rtol=0, atol=1e-6)


def test_error_and_mask_are_reversed_with_the_data():
    # The error and mask files (here without world coordinates) are
    # reversed with the data: each channel keeps its error and mask
    header = dict(
        HEADER, CTYPE3='FREQ', CUNIT3='Hz', CRVAL3=1.419e9, CRPIX3=1.0,
        CDELT3=2e4)
    write_cube('cube.fits', header)
    data = fits.getdata('cube.fits')
    fits.writeto('error.fits', data + 100)
    mask = np.ones_like(data)
    mask[0, 0] = 0
    fits.writeto('mask.fits', mask)
    prep.prep_pixel_spectra(
        'cube.fits', 'error.fits', 'mask.fits', **UNCHANGED_SPECTRA,
        spectral=dict(rest='1420.405752 MHz'))
    data_out = fits.getdata('prep_cube.fits')
    error_out = fits.getdata('prep_cube_error.fits')
    mask_out = fits.getdata('prep_cube_mask.fits')
    np.testing.assert_allclose(error_out, data_out + 100, rtol=1e-6)
    np.testing.assert_array_equal(mask_out[-1], 0)
    np.testing.assert_array_equal(mask_out[:-1], 1)


def test_channels_are_those_of_the_axis_in_velocities():
    # A frequency axis becomes radio velocities before the crop: the
    # channels (roi_spec) are those of the velocities, increasing, the
    # last ones of the frequencies
    header = dict(
        HEADER, CTYPE3='FREQ', CUNIT3='Hz', CRVAL3=1.419e9, CRPIX3=1.0,
        CDELT3=2e4)
    write_cube('cube.fits', header)
    data, _ = prep_pixel_spectra(
        'cube.fits', spectral=dict(rest='1420.405752 MHz'), roi_spec=[0, 3])
    np.testing.assert_array_equal(data, fits.getdata('cube.fits')[0, :-4:-1])


def test_inputs_of_one_name_are_an_error():
    # Their prepared files would overwrite each other
    for folder in ('a', 'b'):
        os.makedirs(folder)
        fits.writeto(f'{folder}/vel.fits', np.ones((4, 5), np.float32))
    with pytest.raises(ConfigError, match="two inputs"):
        prep_pixel_moments(['a/vel.fits', 'b/vel.fits'])


def test_data_in_an_extension_keep_their_world_coordinates():
    # The data and the world coordinates come from the same HDU: here
    # the extension after an empty primary HDU (as in MUSE and JWST
    # cubes)
    header = {k: v for k, v in HEADER.items() if not k.endswith('4')}
    data = np.ones(SHAPE[1:], np.float32)
    fits.HDUList([
        fits.PrimaryHDU(),
        fits.ImageHDU(data, fits.Header(header), name='DATA')]).writeto(
            'cube.fits')
    prep_pixel_spectra('cube.fits', roi_spat=[2, 22, 2, 18])
    _, coords = read_data('prep_cube.fits')
    np.testing.assert_allclose(coords.step, (1, 1, 10))


def test_each_prepared_file_of_data_has_the_record_of_its_preparation():
    # Beside it, with paths relative to it, so that it follows the files
    # as they move; read, its paths are absolute, and its files of data
    # as configurations give them
    write_cube('cube.fits')
    os.mkdir('out')
    prep.prep_pixel_spectra(
        ('cube.fits', 0), None, None,
        **(UNCHANGED_SPECTRA | dict(roi_spec=(2, 8), output_dir='out')))
    record = json.loads(
        Path('out/prep_cube_0.json').read_text(encoding='utf-8'))
    assert record['format'] == 'gbkfit-prep'
    assert record['task'] == 'prep_pixel_spectra'
    assert record['options']['file_d'] == {'file': '../cube.fits', 'hdu': 0}
    assert 'output_dir' not in record['options']
    assert record['files'] == {'file_d': 'prep_cube_0.fits'}
    os.rename('out', 'moved')
    preparation = prep.read_preparation('moved/prep_cube_0.fits')
    assert preparation.options['file_d'] == {
        'file': os.path.abspath('cube.fits'), 'hdu': 0}
    assert preparation.options['roi_spec'] == [2, 8]
    assert preparation.files == written(file_d='moved/prep_cube_0.fits')
    assert prep.read_preparation('cube.fits') is None


def test_each_moment_map_has_the_record_of_their_preparation():
    header = fits.Header({k: v for k, v in HEADER.items() if k[-1] in '12'})
    for name in ['mom0', 'mom1']:
        fits.writeto(f'{name}.fits', np.ones((20, 24), np.float32), header)
    files = prep.prep_pixel_moments(
        ['mom0.fits', 'mom1.fits'], None, None, **UNCHANGED)
    first, second = (
        prep.read_preparation(file) for file in files['file_d'])
    assert first == second
    assert first.files == files


def test_the_files_written_have_their_preparation_in_their_history():
    # With no time: the files of a preparation done again are the same
    write_cube('cube.fits')
    options = UNCHANGED_SPECTRA | dict(roi_spec=[2, 8])
    files = prep.prep_pixel_spectra('cube.fits', None, None, **options)
    history = list(fits.getheader(files['file_d'])['HISTORY'])
    assert history[0].startswith('GBKFIT ')
    assert history[0].endswith(': prep_pixel_spectra')
    assert {'file_d: "cube.fits"', 'roi_spec: [2, 8]'} <= set(history)
    before = Path(files['file_d']).read_bytes()
    prep.prep_pixel_spectra('cube.fits', None, None, **options)
    assert Path(files['file_d']).read_bytes() == before


def test_data_and_errors_can_be_hdus_of_one_file():
    # The data and their variances, in extensions (as in MUSE cubes):
    # the prepared errors are standard deviations, in the unit of the
    # data; the unit of the variances (BUNIT) is checked against their
    # kind
    header = {k: v for k, v in HEADER.items() if not k.endswith('4')}
    data = np.ones(SHAPE[1:], np.float32)
    fits.HDUList([
        fits.PrimaryHDU(),
        fits.ImageHDU(data, fits.Header(header), name='DATA'),
        fits.ImageHDU(
            2 * data, fits.Header(dict(BUNIT='Jy2 / beam2')),
            name='STAT')]).writeto('cube.fits')
    files = ('cube.fits', 'DATA'), ('cube.fits', 'STAT'), None
    prepared = prep.prep_pixel_spectra(
        *files, **UNCHANGED_SPECTRA, error_kind='variance')
    assert prepared == written(
        file_d='prep_cube_DATA.fits', file_e='prep_cube_DATA_error.fits')
    np.testing.assert_array_equal(fits.getdata(prepared['file_d']), 1)
    np.testing.assert_allclose(fits.getdata(prepared['file_e']), np.sqrt(2))
    assert fits.getheader(prepared['file_e'])['BUNIT'] == 'Jy beam-1'
    with pytest.raises(ValueError, match="unit of 'variance'"):
        prep.prep_pixel_spectra(*files, **UNCHANGED_SPECTRA)


def test_the_footprint_of_the_sky_of_a_cube_is_cropped_with_it():
    # Written as a map of the sky, with its world coordinates; a
    # dataset of the prepared files reads it
    from gbkfit.dataset import dataset_parser
    write_cube('cube.fits')
    footprint = np.zeros(SHAPE[2:], np.float32)
    footprint[4:16, 2:20] = 1
    fits.writeto('field.fits', footprint, fits.Header(
        {k: v for k, v in HEADER.items() if k[-1] in '12'}))
    prep_pixel_spectra(
        'cube.fits', roi_spat=[3, 21, 2, 18], file_f='field.fits')
    written = fits.getdata('prep_cube_footprint.fits')
    assert written.shape == (16, 18)
    np.testing.assert_array_equal(written, footprint[2:18, 3:21])
    dataset = dataset_parser.load(dict(
        type='pixel_spectra', data='prep_cube.fits',
        footprint='prep_cube_footprint.fits'))
    np.testing.assert_array_equal(dataset.footprint(), written)


def test_velocity_axis_gets_the_rest():
    write_cube('cube.fits')
    _, header_out = prep_pixel_spectra(
        'cube.fits', spectral=dict(rest='21.106 cm'))
    assert header_out['CTYPE3'] == 'VRAD'
    assert header_out['RESTFRQ'] == pytest.approx(
        C * 1e3 / 0.21106, rel=1e-9)
    _, coords = read_data('prep_cube.fits')
    assert coords.rval[2] == pytest.approx(HEADER['CRVAL3'])


def test_velocity_axis_takes_another_rest_exactly():
    # A velocity axis with a rest refers to it: the same one changes
    # nothing, and another one turns its velocities into those of the
    # new rest, at the same frequencies (relabelling would move every
    # line)
    write_cube('cube.fits', dict(HEADER, RESTFRQ=1.420405752e9))
    channels = np.arange(SHAPE[1])

    def velocities(header):
        # Km/s; astropy gives m/s
        spectral = astropy.wcs.WCS(fits.Header(header)).spectral
        return spectral.pixel_to_world_values(channels) / 1e3
    _, header_out = prep_pixel_spectra(
        'cube.fits', spectral=dict(rest='1420.405752 MHz'))
    assert header_out['RESTFRQ'] == pytest.approx(1.420405752e9, rel=1e-9)
    np.testing.assert_allclose(velocities(header_out), velocities(HEADER))
    _, header_out = prep_pixel_spectra(
        'cube.fits', spectral=dict(rest='115.271 GHz'))
    assert header_out['RESTFRQ'] == pytest.approx(115.271e9, rel=1e-9)
    np.testing.assert_allclose(
        115.271e9 * (1 - velocities(header_out) / C),
        1.420405752e9 * (1 - velocities(HEADER) / C), rtol=1e-12)


def test_converted_axis_keeps_no_old_rest():
    # The rest of the converted axis replaces the old rest keywords
    # (also in their old forms), which would otherwise be read instead
    header = dict(
        HEADER, CTYPE3='FREQ', CUNIT3='Hz', CRVAL3=1.15e11, CRPIX3=1.0,
        CDELT3=-1e6, RESTWAV=2.6e-3, RESTFREQ=1.42e9)
    write_cube('cube.fits', header)
    _, header_out = prep_pixel_spectra(
        'cube.fits', spectral=dict(rest='115.271 GHz'))
    assert 'RESTWAV' not in header_out and 'RESTFREQ' not in header_out
    _, coords = read_data('prep_cube.fits')
    np.testing.assert_allclose(coords.spectral.rest.to_value('GHz'), 115.271)


def test_rest_of_the_convention_of_the_axis_first():
    # A header with both rests gives that of the convention of its axis
    write_cube('cube.fits', dict(
        HEADER, CTYPE3='VRAD', RESTWAV=2.6e-3, RESTFRQ=1.420405752e9))
    _, coords = read_data('cube.fits')
    np.testing.assert_allclose(coords.spectral.rest.to_value('Hz'), 1.420405752e9)


@pytest.mark.parametrize('velocity, ctype', [
    ('radio', 'VRAD'), ('optical', 'VOPT')])
def test_aips_velocity_axes_need_their_convention(velocity, ctype):
    # VELO-HEL without VELREF is optical to AIPS (and astropy), radio to
    # MIRIAD (e.g. LVHIS): reading it is an error, and prep takes it (a
    # header that states its convention keeps it)
    header = dict(
        HEADER, CTYPE3='VELO-HEL', CUNIT3='m/s', CRVAL3=1.5e6, CDELT3=1e4,
        RESTFREQ=1.420405752e9)
    write_cube('cube.fits', header)
    for read in (read_data, prep_pixel_spectra):
        with pytest.raises(Exception, match="VELREF missing"):
            read('cube.fits')
    _, header_out = prep_pixel_spectra(
        'cube.fits', spectral=dict(convention=velocity))
    assert header_out['CTYPE3'] == ctype
    _, coords = read_data('prep_cube.fits')
    assert coords.step[2] == pytest.approx(10)


def test_an_axis_of_no_type_is_prepared_as_the_type_given():
    # CTYPE3 left out (and CUNIT3): refused, as nothing says what its
    # values are; of the type and the unit given, prepared with both in
    # the header of the prepared file, which reads as it is
    header = {
        key: value for key, value in HEADER.items()
        if key not in ('CTYPE3', 'CUNIT3')}
    write_cube('cube.fits', header)
    with pytest.raises(Exception, match='CTYPE3 missing'):
        prep_pixel_spectra('cube.fits')
    _, header_out = prep_pixel_spectra(
        'cube.fits', spectral=dict(kind='radio_velocity', unit='km/s'))
    assert header_out['CTYPE3'] == 'VRAD'
    _, coords = read_data('prep_cube.fits')
    assert coords.step[2] == pytest.approx(10)
    assert coords.rval[2] + (0 - coords.rpix[2]) * coords.step[2] == \
        pytest.approx(1450)


@pytest.mark.parametrize('header, message', [
    (dict(HEADER, CTYPE3='STOKES'), "no spectral axis"),
    (dict(HEADER, CTYPE3='VELO-F2V', RESTWAV=6.5628e-7), "not linear")])
def test_spectral_axes_that_cannot_be_converted(header, message):
    write_cube('cube.fits', header)
    with pytest.raises(Exception, match=message):
        prep_pixel_spectra('cube.fits', spectral=dict(rest='6562.8 Angstrom'))


def test_integer_data_are_prepared():
    # Integer data (here with an invalid error of 0) become floats,
    # which hold the NaN of invalid pixels
    header = {k: v for k, v in HEADER.items() if k[-1] in '12'}
    fits.writeto('image.fits', np.arange(480, dtype=np.int32).reshape(
        20, 24), fits.Header(header))
    error = np.ones((20, 24), np.int16)
    error[0, 0] = 0
    fits.writeto('error.fits', error)
    prep.prep_pixel_brightness('image.fits', 'error.fits', None, **UNCHANGED)
    data = fits.getdata('prep_image.fits')
    assert np.isnan(data[0, 0]) and data[0, 1] == 1


def test_slit_spectra_crops_positions_and_channels():
    # A slit of 40 positions (FITS x) and 8 channels (FITS y): roi_spat
    # crops the positions and roi_spec the channels, and the prepared
    # slit keeps the world coordinates of the pixels it was cut from
    header = fits.Header(dict(
        CTYPE1='LINEAR', CRVAL1=0.0, CRPIX1=20.5, CDELT1=0.5,
        CTYPE2='VRAD', CUNIT2='km/s', CRVAL2=1500.0, CRPIX2=4.5,
        CDELT2=10.0))
    fits.writeto('slit.fits', np.ones((8, 40), np.float32), header)
    prep.prep_slit_spectra(
        'slit.fits', None, None,
        **UNCHANGED_SPECTRA | dict(roi_spat=[10, 30], roi_spec=[2, 6]))
    assert fits.getdata('prep_slit.fits').shape == (4, 20)
    _, coords_in = read_data('slit.fits')
    _, coords_out = read_data('prep_slit.fits')
    np.testing.assert_allclose(
        coords_out.rpix, np.subtract(coords_in.rpix, (10, 2)))


def test_binned_maps_to_one_value_per_bin():
    # Maps whose pixels hold the value of their bin (as DAP and GIST
    # write them) become a vector of one value per bin; the bins are
    # numbered from 0 in the order of their numbers
    bins = np.full((8, 10), -1)
    bins[1:4, 1:5] = 7
    bins[4:7, 2:9] = 3
    bins[0, 9] = 12
    velocity = np.where(bins == 7, 120.0, np.where(bins == 3, -40.0, 5.0))
    velocity[bins < 0] = np.nan
    error = np.where(bins == 7, 2.0, 3.0)
    mask = np.ones_like(velocity)
    mask[0, 9] = 0                          # bin 12 is masked
    header = {k: v for k, v in HEADER.items() if k[-1] in '12' or k == 'BUNIT'}
    fits.writeto('bins.fits', bins.astype(np.int32), fits.Header(header))
    fits.writeto('vel.fits', velocity.astype(np.float32))
    fits.writeto('evel.fits', error.astype(np.float32))
    fits.writeto('mvel.fits', mask.astype(np.float32))
    files = prep.prep_region_moments(
        'bins.fits', ['vel.fits'], ['evel.fits'], ['mvel.fits'], 'float32')
    assert files == written(
        file_bins='prep_bins.fits', file_d=['prep_vel.fits'],
        file_e=['prep_vel_error.fits'])
    np.testing.assert_array_equal(
        fits.getdata('prep_bins.fits'),
        np.searchsorted([3, 7, 12], bins) * (bins >= 0) - (bins < 0))
    np.testing.assert_array_equal(fits.getdata('prep_vel.fits'), [-40, 120, np.nan])
    from gbkfit.dataset import dataset_parser
    dataset = dataset_parser.load(dict(
        type='region_moments',
        regions=dict(type='bins', file='prep_bins.fits'),
        moment1=dict(data='prep_vel.fits', error='prep_vel_error.fits')))
    assert dataset.regions().nregions() == 3
    np.testing.assert_array_equal(dataset['moment1'].mask(), [1, 1, 0])
    np.testing.assert_array_equal(dataset['moment1'].error()[:2], [3, 2])
    # The world coordinates of the bins are kept
    _, coords = read_data('prep_bins.fits')
    assert coords.rpix == (11.5, 9.5)


def test_prep_refuses_data_of_a_bunit_that_is_not_a_unit():
    # Prep reads data as they are: it corrects no unit
    fits.writeto('bins.fits', np.zeros((2, 2), np.int32))
    fits.writeto('vel.fits', np.ones((2, 2)),
                 fits.Header(dict(BUNIT='METR/SEC')))
    with pytest.raises(ValueError, match="BUNIT 'METR/SEC' invalid$"):
        prep.prep_region_moments(
            'bins.fits', ['vel.fits'], [None], None, 'float32')


def test_binned_maps_keep_their_unit():
    # A moment 1 in m/s: without its unit, it would be read in km/s
    bins = np.array([[0, 0], [1, 1]])
    fits.writeto('bins.fits', bins.astype(np.int32))
    fits.writeto('vel.fits', np.array([[1e5, 1e5], [2e5, 2e5]]),
                 fits.Header(dict(BUNIT='m/s')))
    fits.writeto('evel.fits', np.full((2, 2), 5e3))
    prep.prep_region_moments(
        'bins.fits', ['vel.fits'], ['evel.fits'], None, 'float32')
    assert fits.getheader('prep_vel.fits')['BUNIT'] == 'm s-1'
    assert fits.getheader('prep_vel_error.fits')['BUNIT'] == 'm s-1'
    from gbkfit.dataset import dataset_parser
    dataset = dataset_parser.load(dict(
        type='region_moments',
        regions=dict(type='bins', file='prep_bins.fits'),
        moment1=dict(data='prep_vel.fits', error='prep_vel_error.fits')))
    np.testing.assert_allclose(dataset['moment1'].data(), [100, 200])
    np.testing.assert_allclose(dataset['moment1'].error(), [5, 5])


def test_bins_of_a_plane_of_a_file_of_planes():
    # e.g. the BINID of the MAPS of MaNGA's DAP: the bins of each step
    # of its analysis, a plane each along the last axis
    sky = dict(
        CTYPE1='RA---TAN', CUNIT1='deg', CRVAL1=150.0, CRPIX1=5.0,
        CDELT1=-1 / 3600, CTYPE2='DEC--TAN', CUNIT2='deg', CRVAL2=2.0,
        CRPIX2=4.0, CDELT2=1 / 3600)
    halves = np.where(np.arange(10) < 5, 0, 1) * np.ones((8, 1), np.int32)
    fits.writeto('binid.fits', np.stack([np.zeros_like(halves), halves]),
                 fits.Header(sky | dict(WCSAXES=3, CRPIX3=1.0, CDELT3=1.0)))
    fits.writeto(
        'vel.fits', np.where(halves == 0, 100.0, 200.0), fits.Header(sky))
    prep.prep_region_moments(
        ('binid.fits', None, 1), ['vel.fits'], None, None, 'float64')
    np.testing.assert_array_equal(fits.getdata('prep_vel.fits'), [100, 200])
    with pytest.raises(ValueError, match="plane 2 is not one"):
        prep.prep_region_moments(
            ('binid.fits', None, 2), ['vel.fits'], None, None, 'float64')


@pytest.mark.parametrize('cdelt1', [-1 / 3600, 1 / 3600])
def test_bins_without_world_coordinates_are_on_the_pixels_of_the_file(
        cdelt1):
    # Bins without world coordinates (as vorbin often writes them) are
    # on the pixels of the file of the data: of a cube or a map with
    # east to the right of north too (CDELT1 > 0), which reading
    # mirrors, each bin takes its own pixels of the file, not those of
    # the mirrored bin
    sky = dict(
        CTYPE1='RA---TAN', CUNIT1='deg', CRVAL1=150.0, CRPIX1=5.0,
        CDELT1=cdelt1, CTYPE2='DEC--TAN', CUNIT2='deg', CRVAL2=2.0,
        CRPIX2=4.0, CDELT2=1 / 3600)
    bins = np.where(np.arange(10) < 5, 0, 1) * np.ones((8, 1), np.int32)
    fits.writeto('bins.fits', bins)
    cube = np.random.default_rng(2).uniform(0, 1, (6, 8, 10))
    fits.writeto('cube.fits', cube, fits.Header(sky | dict(
        CTYPE3='VRAD', CUNIT3='km/s', CRVAL3=1000.0, CRPIX3=1.0,
        CDELT3=10.0)))
    fits.writeto(
        'map.fits', np.where(bins == 0, 100.0, 200.0), fits.Header(sky))
    prep.prep_region_spectra(
        'bins.fits', 'cube.fits', None, None, None, 'float64')
    np.testing.assert_allclose(
        fits.getdata('prep_cube.fits'),
        np.stack([cube[:, bins == k].sum(axis=1) for k in (0, 1)], axis=1))
    prep.prep_region_moments('bins.fits', ['map.fits'], None, None, 'float64')
    np.testing.assert_array_equal(fits.getdata('prep_map.fits'), [100, 200])


def test_binned_maps_must_hold_one_value_per_bin():
    bins = np.zeros((4, 4))
    values = np.ones((4, 4))
    values[0, 0] = 2
    fits.writeto('bins.fits', bins)
    fits.writeto('vel.fits', values)
    with pytest.raises(Exception, match="bin 0 hold different values"):
        prep.prep_region_moments('bins.fits', ['vel.fits'], None, None, 'float32')


def test_the_moments_of_the_gauss_hermite_series_of_a_table():
    # The mean and the dispersion of the series of each row (e.g. of
    # pPXF), exactly those of the series (here by quadrature), and their
    # errors to first order (here by finite differences)
    import astropy.units as u
    from astropy.table import Table
    rows = [(10.0, 143.22, 0.0, -0.0096), (-50.0, 120.0, 0.08, 0.05)]
    errors = [2.0, 3.0, 0.02, 0.03]
    kms = u.km / u.s
    v, sigma, h3, h4 = np.transpose(rows)
    Table(dict(
        V=v * kms, SIGMA=sigma * kms, H3=h3, H4=h4, EV=[2.0] * 2 * kms,
        ES=[3.0] * 2 * kms, EH3=[0.02] * 2, EH4=[0.03] * 2,
    )).write('kinematics.fits')
    prep.prep_gauss_hermite_moments(
        'kinematics.fits', ['V', 'SIGMA', 'H3', 'H4'],
        ['EV', 'ES', 'EH3', 'EH4'])
    table = Table.read('prep_kinematics.ecsv')
    assert table['dispersion'].unit == kms
    velocity = np.linspace(-3000, 3000, 600001)

    def moments(coefficients):
        v0, s, c3, c4 = coefficients
        w = (velocity - v0) / s
        series = np.exp(-w ** 2 / 2) * (
            1 + c3 * (2 * w ** 3 - 3 * w) / np.sqrt(3)
            + c4 * (4 * w ** 4 - 12 * w ** 2 + 3) / (2 * np.sqrt(6)))
        total = np.trapezoid(series, velocity)
        mean = np.trapezoid(series * velocity, velocity) / total
        return np.array([mean, np.sqrt(np.trapezoid(
            series * (velocity - mean) ** 2, velocity) / total)])

    for i, row in enumerate(rows):
        np.testing.assert_allclose(
            [table['mean'][i], table['dispersion'][i]], moments(row),
            rtol=1e-9, atol=1e-9)
        steps = np.diag([1e-5, 1e-5, 1e-7, 1e-7])
        partials = [
            (moments(row + step) - moments(row - step)) / (2 * step.sum())
            for step in steps]
        expected = np.sqrt(np.sum(
            (np.array(partials) * np.array(errors)[:, None]) ** 2, axis=0))
        np.testing.assert_allclose(
            [table['mean_error'][i], table['dispersion_error'][i]],
            expected, rtol=1e-4)


@pytest.mark.parametrize('keywords', [
    # FWHM = 0.8 - 2e-5 (w - 7000) arcsec, beta = 2.5 (of MPDAF: the
    # wavelength normalised to [-0.5, 0.5] from 5000 to 9000 Angstrom)
    dict(FSFMODE='MOFFAT1', FSF00BET=2.5, FSF00FWA=0.94, FSF00FWB=-2e-5),
    dict(FSFMODE='MOFFAT2', FSFLB1=5000, FSFLB2=9000, FSF00FNC=2,
         FSF00F00=-0.08, FSF00F01=0.8, FSF00BNC=1, FSF00B00=2.5),
    # As MPDAF writes its mode 2: the integer
    dict(FSFMODE=2, FSFLB1=5000, FSFLB2=9000, FSF00FNC=2,
         FSF00F00=-0.08, FSF00F01=0.8, FSF00BNC=1, FSF00B00=2.5)])
def test_psf_of_muse(tmp_path, keywords):
    import astropy.units as u
    from gbkfit.instrument import psf_parser
    # In the primary header of the cube, which has no array: its cube
    # is in the HDU after it
    path = tmp_path / 'cube.fits'
    fits.HDUList([
        fits.PrimaryHDU(header=fits.Header(keywords)),
        fits.ImageHDU(np.zeros((2, 2, 2)), name='DATA')]).writeto(path)
    prep.prep_psf_muse(str(path), str(tmp_path))
    table = str(tmp_path / 'prep_psf.ecsv')
    psf = psf_parser.load(dict(
        type='moffat',
        fwhm=dict(file=table, points='wavelength', column='fwhm'),
        beta=dict(file=table, points='wavelength', column='beta')))
    moffat, = psf.at([7000] * u.AA)
    assert moffat.dump()['beta'] == pytest.approx(2.5)
    assert moffat.dump()['fwhm'] == pytest.approx(0.8)


def test_lsf_of_muse(tmp_path):
    import astropy.units as u
    from gbkfit.instrument import lsf_parser
    table = prep.prep_lsf_muse(str(tmp_path))
    assert table == str(tmp_path / 'prep_lsf.ecsv')
    lsf = lsf_parser.load(dict(
        type='gauss',
        fwhm=dict(file=table, points='wavelength', column='fwhm')))
    # A FWHM of 2.48 Angstrom at 7000 Angstrom, which spans c FWHM /
    # 7000 km/s of an axis of optical velocities of a rest of
    # 7000 Angstrom
    from gbkfit.instrument import VelocityChannel
    gauss, = lsf.at([7000] * u.AA)
    fwhm = 5.866e-8 * 7000 ** 2 - 9.187e-4 * 7000 + 6.040
    from gbkfit.units import parse_quantity
    assert u.isclose(parse_quantity(gauss.dump()['fwhm']), fwhm * u.AA)
    channel = VelocityChannel(0.0, 10.0, VelocityConvention(7000 * u.AA))
    assert channel.span(gauss._scale) == pytest.approx(
        299792.458 * fwhm / 7000 / np.sqrt(8 * np.log(2)))


def test_beams_of_casa(tmp_path):
    import astropy.units as u
    from gbkfit.instrument import psf_parser
    header = fits.Header(dict(
        CTYPE1='RA---SIN', CDELT1=-1 / 3600, CUNIT1='deg',
        CTYPE2='DEC--SIN', CDELT2=1 / 3600, CUNIT2='deg',
        CTYPE3='FREQ', CRVAL3=1.42e9, CDELT3=1e5, CRPIX3=1, CUNIT3='Hz',
        CASAMBM=True))
    beams = fits.BinTableHDU.from_columns([
        fits.Column(name='BMAJ', format='E', unit='arcsec',
                    array=[10.0, 12.0, 14.0]),
        fits.Column(name='BMIN', format='E', unit='arcsec',
                    array=[8.0, 9.0, 10.0]),
        fits.Column(name='BPA', format='E', unit='deg',
                    array=[30.0, 31.0, 32.0]),
        fits.Column(name='CHAN', format='J', array=[0, 1, 2]),
        fits.Column(name='POL', format='J', array=[0, 0, 0])], name='BEAMS')
    path = tmp_path / 'cube.fits'
    fits.HDUList(
        [fits.PrimaryHDU(np.zeros((3, 2, 2)), header), beams]).writeto(path)
    prep.prep_psf_casa_beams(str(path), str(tmp_path))
    table = str(tmp_path / 'prep_psf.ecsv')
    psf = psf_parser.load(dict(type='gauss', **{
        name: dict(file=table, points='frequency', column=name)
        for name in ('bmaj', 'bmin', 'bpa')}))
    # The frequency of the second channel
    beam, = psf.at([1.4201e9] * u.Hz)
    assert beam.dump() == pytest.approx(
        dict(type='gauss', bmaj=12, bmin=9, bpa=31))


def test_region_spectra_keep_the_spectral_axis_of_the_cube():
    # Logarithmic wavelengths (e.g. MaNGA's LOGCUBE): the wavelengths of
    # the spectra are those of the channels of the cube, all of them
    # (not the linear axis of the first two), and the frame is kept
    sky = {k: v for k, v in HEADER.items() if k[-1] in '12'}
    nw = 400
    cube = sky | dict(
        CTYPE3='WAVE-LOG', CUNIT3='m', CRVAL3=6e-7, CDELT3=6e-7 * 1e-3,
        CRPIX3=1, SPECSYS='BARYCENT')
    fits.writeto('cube.fits', np.ones((nw, 20, 24)), fits.Header(cube))
    fits.writeto('bins.fits', np.zeros((20, 24)), fits.Header(sky))
    prep.prep_region_spectra(
        'bins.fits', 'cube.fits', None, None, None, 'float64')
    header = fits.getheader('prep_cube.fits')
    assert header['SPECSYS'] == 'BARYCENT'
    channels = np.arange(nw)
    out = astropy.wcs.WCS(header).sub([2]).pixel_to_world_values(channels)
    expected = astropy.wcs.WCS(fits.Header(cube)).sub([3]) \
        .pixel_to_world_values(channels)
    np.testing.assert_allclose(out, expected, rtol=1e-12)


def test_region_spectra_are_the_sums_of_the_spectra_of_their_bins():
    # Bins 7 (left), 3 (right) and none (the first column): their
    # spectra are the sums of the fluxes of their valid pixels, with the
    # errors of the sums, and the velocities of the cube; in Jy/beam,
    # the flux of a pixel (of 1 arcsec^2) is its value over the beam (in
    # arcsec^2), whose sums are in Jy
    write_cube('cube.fits', HEADER | dict(BMAJ=4 / 3600, BMIN=2 / 3600))
    per_beam = 1 / (np.pi / (4 * np.log(2)) * 4 * 2)
    cube = fits.getdata('cube.fits')[0].astype(float) * per_beam
    error = np.full(SHAPE, 0.1)
    error[0, :, 2, 5] = np.nan  # An invalid pixel, left out
    fits.writeto('error.fits', error)
    bins = np.full(SHAPE[2:], 7.0)
    bins[:, 12:] = 3
    bins[:, 0] = -1
    header = {k: v for k, v in HEADER.items() if k[-1] in '12' or k == 'BUNIT'}
    fits.writeto('bins.fits', bins, fits.Header(header))
    files = prep.prep_region_spectra(
        'bins.fits', 'cube.fits', 'error.fits', None, None, 'float64')
    assert files == written(
        file_bins='prep_bins.fits', file_d='prep_cube.fits',
        file_e='prep_cube_error.fits', valid='prep_cube_valid.fits')
    index = fits.getdata('prep_bins.fits')
    assert set(np.unique(index)) == {-1, 0, 1}
    spectra = fits.getdata('prep_cube.fits')
    errors = fits.getdata('prep_cube_error.fits')
    assert spectra.shape == (SHAPE[1], 2)
    left = (bins == 7)
    left[2, 5] = False
    np.testing.assert_allclose(spectra[:, 1], cube[:, left].sum(axis=1))
    # The noise of two pixels has the correlation of the beam, whose
    # major axis is to the north, 30 degrees from the y axis
    y, x = np.nonzero(left)
    dy, dx, angle = y - y[:, None], x - x[:, None], np.radians(30)
    major = dy * np.cos(angle) - dx * np.sin(angle)
    minor = dx * np.cos(angle) + dy * np.sin(angle)
    correlation = np.exp(
        -4 * np.log(2) * ((major / 4) ** 2 + (minor / 2) ** 2))
    np.testing.assert_allclose(
        errors[:, 1], 0.1 * per_beam * np.sqrt(correlation.sum()), rtol=1e-3)
    np.testing.assert_allclose(spectra[:, 0], cube[:, bins == 3].sum(axis=1))
    assert fits.getheader('prep_cube.fits')['BUNIT'] == 'Jy'
    # The pixels valid in each channel, which the model then sums
    # alike
    valid = fits.getdata('prep_cube_valid.fits')
    assert valid.shape == cube.shape and valid[:, 2, 5].sum() == 0
    assert valid.sum() == valid.size - len(cube)

    _, coords = read_data('prep_cube.fits')
    np.testing.assert_allclose(
        coords.rval[1] + coords.step[1] * (np.arange(3) - coords.rpix[1]),
        1500 + 10 * (np.arange(3) - 5))


@pytest.mark.parametrize('unit, factor, flux', [
    # Pixels of 2 arcsec: 4 arcsec^2
    ('1e-20 erg/s/cm2/Angstrom', 1, '1e-20 erg/s/cm2/Angstrom'),
    ('Jy/pixel', 1, 'Jy'),
    ('1e-17 erg/s/cm2/Angstrom/arcsec2', 4, '1e-17 erg/s/cm2/Angstrom'),
    ('MJy/sr', 4 / 206264.806 ** 2, 'MJy')])
def test_the_flux_of_a_pixel(unit, factor, flux):
    # In an extension after an empty primary HDU, as in MUSE and JWST
    from gbkfit.prep import FitsArrays, pixel_fluxes
    from gbkfit.units import parse_unit
    header = HEADER | dict(CDELT1=-2 / 3600, CDELT2=2 / 3600, BUNIT=unit)
    write_cube('one.fits', header)
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(
        fits.getdata('one.fits'), fits.getheader('one.fits'))]).writeto(
        'cube.fits')
    cube = FitsArrays.read('cube.fits')
    scale, flux_unit = pixel_fluxes(
        cube.header, cube.unit, cube.beam, 'cube.fits')
    assert scale == pytest.approx(factor, rel=1e-9)
    assert (1 * flux_unit).to_value(parse_unit(flux)) == pytest.approx(1)


def test_the_noise_of_a_cube_is_that_of_its_negative_values():
    # A blob of 1 on noise of 0.01 to 0.1 from channel to channel: the
    # error of each channel is its noise (the faint wings of the blob,
    # which sigma clipping keeps, raised the dispersion of all the
    # values by up to 17% on smaller channels), to its scatter (1.5%
    # here)
    from gbkfit.prep import noise_errors
    rng = np.random.default_rng(1)
    z, y, x = np.indices((6, 100, 100))
    sigma = np.linspace(0.01, 0.1, 6)[:, None, None]
    blob = np.exp(-((x - 50) ** 2 + (y - 40) ** 2) / 50)
    data = blob + sigma * rng.standard_normal(z.shape)
    errors = noise_errors(data)
    np.testing.assert_allclose(
        errors, np.broadcast_to(sigma, errors.shape), rtol=0.08)


def test_the_errors_of_a_prepared_cube_can_be_its_noise():
    write_cube('cube.fits')
    data = fits.getdata('cube.fits')
    noisy = data + 0.05 * np.random.default_rng(2).standard_normal(data.shape)
    fits.writeto('cube.fits', noisy.astype(np.float32), overwrite=True)
    prep_pixel_spectra('cube.fits', noise_error=True)
    np.testing.assert_allclose(
        fits.getdata('prep_cube_error.fits'), 0.05, rtol=0.3)
    with pytest.raises(ConfigError, match="one of"):
        prep.prep_pixel_spectra(
            'cube.fits', 'errors.fits', None, **UNCHANGED_SPECTRA,
            noise_error=True)


def test_the_noise_of_a_cube_is_measured_whatever_is_cropped_or_masked():
    # A mask of the source, or a crop to it, leaves its light, which
    # hides the noise; but flagged values (of -9 here) are no noise
    z, y, x = np.indices((4, 60, 60))
    source = np.hypot(x - 30, y - 30) < 12
    noise = 0.05 * np.random.default_rng(3).standard_normal(z.shape)
    data = (noise + 0.2 * source).astype(np.float32)
    flags = x < 20
    fits.writeto('cube.fits', data)
    fits.writeto('source.fits', source.astype(np.uint8))
    fits.writeto('flagged.fits', np.where(flags, -9, data))
    fits.writeto('flags.fits', flags.astype(np.uint8))
    for name, mask, options in (
            ('cube', 'source.fits', {}),
            ('cube', None, dict(roi_spat=[24, 37, 24, 37])),
            ('flagged', 'flags.fits', dict(mask_kind='invalid'))):
        prep.prep_pixel_spectra(
            f'{name}.fits', None, mask, noise_error=True,
            **UNCHANGED_SPECTRA | options)
        errors = fits.getdata(f'prep_{name}_error.fits')
        np.testing.assert_allclose(
            errors[np.isfinite(errors)], 0.05, rtol=0.1)


def test_noise_can_be_added_to_a_cube_without_it():
    # E.g. to a simulation: Gaussian noise of the dispersion given,
    # which is then the errors; of a seed, the same from run to run; the
    # errors come from one place at most
    write_cube('cube.fits')
    clean, _ = prep_pixel_spectra('cube.fits')
    noisy, _ = prep_pixel_spectra('cube.fits', add_noise=0.05, seed=1)
    errors = fits.getdata('prep_cube_error.fits')
    valid = np.isfinite(noisy)
    np.testing.assert_allclose(errors[valid], 0.05)
    assert np.std(noisy[valid] - clean[valid]) == pytest.approx(0.05, rel=0.1)
    again, _ = prep_pixel_spectra('cube.fits', add_noise=0.05, seed=1)
    np.testing.assert_array_equal(again, noisy)
    with pytest.raises(ConfigError, match="one of"):
        prep_pixel_spectra('cube.fits', add_noise=0.05, noise_error=True)
    with pytest.raises(ConfigError, match="above 0"):
        prep_pixel_spectra('cube.fits', add_noise=0)


def test_grown_masks_keep_faint_values_next_to_bright_ones():
    # From the seeds (S/N >= 5), the values of S/N >= 2 that touch them;
    # not those apart
    import gbkfit.prep
    snr = np.zeros((7, 9))
    snr[3, 2] = 6
    snr[3, 3:6] = 3
    snr[0, 8] = 3
    mask = gbkfit.prep.grown_mask(snr, 5, 2)
    assert mask[3, 2:6].all() and mask.sum() == 4
    with pytest.raises(ValueError, match="at least the threshold"):
        gbkfit.prep.grown_mask(snr, 1, 2)


def test_the_continuum_of_spectra_is_subtracted():
    # A line on a linear continuum, different in each spectrum: fitted
    # outside the line, the continuum goes, the line stays
    import gbkfit.prep
    z = np.arange(40)[:, None, None]
    rng = np.random.default_rng(3)
    slope, offset = rng.uniform(-1, 1, (2, 1, 3, 4))
    line = 5 * np.exp(-0.5 * ((z - 20) / 2) ** 2)
    cube = line + slope * z + offset
    cube[0, 1, 1] = np.nan
    channels = np.abs(np.arange(40) - 20) <= 12
    less, continuum = gbkfit.prep.subtract_continuum(cube, channels, 1)
    good = np.isfinite(cube)
    np.testing.assert_allclose(less[good], np.broadcast_to(line, cube.shape)[good],
                               atol=1e-6)


@pytest.mark.parametrize('tessellation', ['wvt', 'cvt'])
def test_voronoi_bins_are_of_the_target_sn(tessellation):
    # An exponential disk on noise, in a circle: each pixel of the
    # circle in one bin, of connected pixels, the bins of about the
    # target S/N (to some 10%: Cappellari & Copin 2003)
    import gbkfit.prep
    rng = np.random.default_rng(4)
    y, x = np.indices((60, 60)) - 29.5
    r = np.hypot(x, 1.4 * y)
    signal = 100 * np.exp(-r / 6) + 2 * rng.standard_normal(r.shape)
    signal[r > 27] = np.nan
    noise = np.full(r.shape, 2.0)
    bins = gbkfit.prep.voronoi_bins(signal, noise, 20, tessellation)
    assert np.array_equal(bins >= 0, np.isfinite(signal))
    nbins = bins.max() + 1
    for i in range(nbins):
        assert scipy.ndimage.label(bins == i, np.ones((3, 3)))[1] == 1
    binned = bins >= 0
    sn = (np.bincount(bins[binned], signal[binned])
          / np.sqrt(np.bincount(bins[binned], noise[binned] ** 2)))
    assert np.median(sn) == pytest.approx(20, rel=0.1)
    assert sn.min() > 0.6 * 20
    with pytest.raises(ValueError, match="below the target"):
        gbkfit.prep.voronoi_bins(signal, noise, 1e6)


def test_voronoi_bins_are_the_regions_of_spectra():
    # Bins of the summed cube (of no unit: its spectra are sums),
    # written with its spatial coordinates: the bins of region spectra,
    # of every pixel
    import gbkfit.prep
    from gbkfit.dataset import RegionsBins
    write_cube('cube.fits', {k: v for k, v in HEADER.items() if k != 'BUNIT'})
    cube = fits.getdata('cube.fits')[0].astype(float)
    signal = cube.sum(axis=0)
    bins = gbkfit.prep.voronoi_bins(signal, np.full(signal.shape, 0.05), 30)
    header = {k: v for k, v in HEADER.items() if k[-1] in '12'}
    fits.writeto('bins.fits', bins, fits.Header(header))
    prep.prep_region_spectra(
        'bins.fits', 'cube.fits', None, None, None, 'float64')
    nbins = bins.max() + 1
    spectra = fits.getdata('prep_cube.fits')
    assert nbins > 1 and spectra.shape == (SHAPE[1], nbins)
    np.testing.assert_allclose(spectra.sum(axis=1), cube.sum(axis=(1, 2)))
    regions = RegionsBins.load(dict(file='prep_bins.fits'))
    assert regions.nregions() == nbins


def test_logarithmic_wavelengths_get_the_rest():
    # A WAVE-LOG axis keeps its type and gets the rest, which the
    # reading takes as the log velocities c ln(w / rest)
    header = {k: v for k, v in HEADER.items() if k[-1] != '4'} | dict(
        CTYPE3='WAVE-LOG', CUNIT3='m', CRVAL3=6600e-10, CRPIX3=6,
        CDELT3=1e-13)
    del header['BUNIT']
    fits.writeto('cube.fits', np.ones(SHAPE[1:], np.float32),
                 fits.Header(header))
    prep_pixel_spectra('cube.fits', spectral=dict(rest='6564.61 Angstrom'))
    out = fits.getheader('prep_cube.fits')
    assert out['CTYPE3'] == 'WAVE-LOG'
    assert out['RESTWAV'] == pytest.approx(6564.61e-10)
    _, coords = read_data('prep_cube.fits')
    assert coords.spectral.convention == 'log'
    assert coords.step[2] == pytest.approx(
        299792.458 * 1e-13 / 6600e-10, rel=1e-9)


@pytest.mark.skipif(
    'GBKFIT_TEST_NIRSPEC_CAL' not in os.environ,
    reason="needs a cal file of a source of NIRSpec MSA (e.g. "
           "jw01210-o001_s000009382_nirspec_f290lp-g395m_cal.fits of MAST) "
           "in GBKFIT_TEST_NIRSPEC_CAL")
def test_nirspec_msa_spectra_of_a_source_in_a_slitlet():
    # A source in a slitlet of 3 shutters, observed at 3 nods, whose
    # background is the other nods: each exposure has the others, of the
    # sky moved by one or two pitches along the slit, of weights -1/2
    pytest.importorskip('stdatamodels')
    import gbkfit.prep
    spectra = gbkfit.prep.nirspec_msa_spectra(
        os.environ['GBKFIT_TEST_NIRSPEC_CAL'])
    assert len(spectra) == 3
    for slitlet in spectra:
        shutters = slitlet.slit_mask.rectangles()
        pitch = shutters[1, 2] - shutters[0, 2]
        assert [e.weight() for e in slitlet.exposures] == [1, -0.5, -0.5]
        # Nods of about a pitch: the source within 1% of a pitch of the
        # same place in its shutters
        nods = np.array([e.sky_offset() for e in slitlet.exposures[1:]])
        np.testing.assert_allclose(
            np.round(nods[:, 1] / pitch), nods[:, 1] / pitch, atol=0.02)
        np.testing.assert_allclose(nods[:, 0], 0, atol=0.01)
        # The centre of the shutter of the source is the reference
        # pixel
        assert np.any(
            (shutters[:, 0] < 0) & (shutters[:, 1] > 0)
            & (shutters[:, 2] < 0) & (shutters[:, 3] > 0))
        # Light from across the shutter lands moved along the
        # dispersion, about a pixel of the detector for each pixel of
        # the image: as that of other wavelengths
        coords = slitlet.dataset.grid().coords
        x, y = coords.rpix
        wave = 4e-6
        dx, _ = slitlet.trace.offsets(wave, [x, x + 0.5], [y, y])
        assert (x + 0.5 + dx[1]) - (x + dx[0]) == pytest.approx(0.5, abs=0.02)


@pytest.mark.skipif(
    not {'GBKFIT_TEST_NIRSPEC_CAL', 'GBKFIT_TEST_NIRSPEC_S2D'} <= set(
        os.environ),
    reason="needs the cal and s2d files of a source of NIRSpec MSA in "
           "GBKFIT_TEST_NIRSPEC_CAL and GBKFIT_TEST_NIRSPEC_S2D")
def test_nirspec_msa_rectified_spectra_of_a_source_in_a_slitlet():
    # The s2d of 3 nods, each the background of the others, aligned on
    # the sky: each nod moved back to the sky, of weight 1/3, and the
    # others subtracted from it, of weights -1/6
    pytest.importorskip('stdatamodels')
    import gbkfit.prep
    spectra = gbkfit.prep.nirspec_msa_rectified(
        os.environ['GBKFIT_TEST_NIRSPEC_S2D'],
        os.environ['GBKFIT_TEST_NIRSPEC_CAL'])
    assert spectra.resampled
    weights = [e.weight() for e in spectra.exposures]
    np.testing.assert_allclose(weights, [1 / 3, -1 / 6, -1 / 6] * 3)
    for exposure in spectra.exposures:
        if exposure.weight() > 0:
            np.testing.assert_allclose(
                exposure.image_offset(), np.negative(exposure.sky_offset()))


def test_lsf_of_resolving_powers(tmp_path):
    # A Gaussian of a FWHM of c / R km/s of the light, at the points of
    # the table (of a CSV file, whose points have no unit of their own)
    import astropy.units as u
    from gbkfit.instrument import lsf_parser
    path = tmp_path / 'r.csv'
    path.write_text('wave,R\n1.0,2000\n2.0,3000\n')
    with pytest.raises(InputError, match="'wave', has no unit"):
        prep.prep_lsf_resolving_power(str(path), 'wave', 'R', None, None,
                                      str(tmp_path))
    prep.prep_lsf_resolving_power(
        str(path), 'wave', 'R', points_unit='um', output_dir=str(tmp_path))
    lsf = lsf_parser.load(dict(type='gauss', fwhm=dict(
        file=str(tmp_path / 'prep_lsf.ecsv'), points='wave',
        column='fwhm')))
    assert u.isclose(lsf.at([1.5] * u.um)[0]._scale * np.sqrt(8 * np.log(2)),
                     (299792.458 / 2000 + 299792.458 / 3000) / 2 * u.km / u.s)
    # A resolving power is a number
    import astropy.table
    wrong = tmp_path / 'r.ecsv'
    astropy.table.QTable(dict(
        wave=[1.0, 2.0] * u.um, R=[1.0, 2.0] * u.AA)).write(wrong)
    with pytest.raises(InputError, match="'R', has a unit"):
        prep.prep_lsf_resolving_power(
            str(wrong), 'wave', 'R', output_dir=str(tmp_path))


def test_resolving_powers_are_checked():
    # One at each point, each positive (the message says which is wrong,
    # not every power); the column of the points is named for their kind
    import astropy.units as u
    from gbkfit.prep import resolving_power_lsf_table
    with pytest.raises(
            ValueError, match=r"\(1000,\), the resolving powers \(999,\)"):
        resolving_power_lsf_table(
            np.linspace(1, 2, 1000) * u.um, np.full(999, 3000.0))
    with pytest.raises(ValueError, match="positive; the lowest is -1$"):
        resolving_power_lsf_table([1, 2] * u.um, [3000, -1])
    assert resolving_power_lsf_table(
        [1, 2] * u.GHz, [10, 20]).colnames == ['frequency', 'fwhm']


def kmos3d_file(path):
    """
    A cube of KMOS3D: its keywords of the resolving power and the PSF.
    """
    primary = fits.PrimaryHDU(header=fits.Header({
        'ESO K3D RES ORDER': 1, 'ESO K3D RES COEFF0': 1000.0,
        'ESO K3D RES COEFF1': 1500.0}))
    cube = fits.ImageHDU(np.zeros((11, 3, 3)), fits.Header(dict(
        CTYPE3='WAVE', CUNIT3='um', CRVAL3=2.0, CDELT3=0.05, CRPIX3=1)),
        name='X flux')
    psf = fits.ImageHDU(np.zeros((5, 5)), fits.Header({
        'ESO K3D PSF MOFFAT FWHM_MAJ': 0.5, 'ESO K3D PSF MOFFAT FWHM_MIN': 0.4,
        'ESO K3D PSF MOFFAT BETA': 2.5, 'ESO K3D PSF MOFFAT PA': 30.0}),
        name='X PSF')
    fits.HDUList([primary, cube, psf]).writeto(path)


def test_psf_and_lsf_of_kmos3d(tmp_path):
    # The PSF: the Moffat its header fits, by its FWHM; the LSF: of the
    # resolving power, a polynomial of the wavelength in micron
    import astropy.units as u
    import ruamel.yaml
    from gbkfit.instrument import lsf_parser, psf_parser
    path = tmp_path / 'cube.fits'
    kmos3d_file(path)
    prep.prep_psf_kmos3d(str(path), str(tmp_path / 'psf'))
    with open(tmp_path / 'psf' / 'prep_psf.yaml', encoding='utf-8') as f:
        options = dict(ruamel.yaml.YAML(typ='safe').load(f))
    assert options == dict(
        type='moffat', fwhm=0.5, beta=2.5, ratio=pytest.approx(0.8),
        posa=30.0)
    psf_parser.load(options)
    prep.prep_lsf_kmos3d(str(path), str(tmp_path / 'lsf'))
    lsf = lsf_parser.load(dict(type='gauss', fwhm=dict(
        file=str(tmp_path / 'lsf' / 'prep_lsf.ecsv'), points='wavelength',
        column='fwhm')))
    # R = 1000 + 1500 x 2.2 at 2.2 micron
    assert u.isclose(lsf.at([2.2] * u.um)[0]._scale * np.sqrt(8 * np.log(2)),
                     299792.458 / 4300 * u.km / u.s)


# Code review 2026-12 (tasks pass)

@pytest.mark.parametrize('options, option', [
    (dict(roi_spec=[5]), 'roi_spec'),
    (dict(roi_spat=[0, 10, 0]), 'roi_spat'),
    (dict(roi_spat=[10, 5, 0, 8]), 'roi_spat')])
def test_regions_of_interest_are_checked(options, option):
    # roi_spec [5] cropped to channels 0-4
    write_cube('cube.fits')
    with pytest.raises(ConfigError, match="pixel indices") as error:
        prep_pixel_spectra('cube.fits', **options)
    assert error.value.config_path == [option]


def test_a_prep_that_cannot_read_makes_no_folder(tmp_path):
    # Each failed attempt left an empty folder (with 'unique', a new
    # one)
    output_dir = str(tmp_path / 'out')
    with pytest.raises(OSError):
        prep_pixel_spectra('missing.fits', output_dir=output_dir)
    assert not (tmp_path / 'out').exists()


# Code review 2026-12 (prep pass)

def test_a_unit_per_solid_angle_of_no_angle_is_per_steradian():
    # The rayleigh: 1e10 / (4 pi) photons / s / m2 / sr (it failed to
    # make a factor of the area of a pixel in deg2)
    import astropy.units as u
    from gbkfit.prep import FitsArrays, pixel_fluxes
    write_cube('cube.fits', HEADER | dict(
        CDELT1=-2 / 3600, CDELT2=2 / 3600, BUNIT='R'))
    cube = FitsArrays.read('cube.fits')
    scale, flux_unit = pixel_fluxes(
        cube.header, cube.unit, cube.beam, 'cube.fits')
    assert scale == pytest.approx(4 / 206264.806 ** 2, rel=1e-9)
    assert flux_unit == u.R * u.sr


def test_a_crop_takes_one_slice_of_step_1_for_each_axis():
    # One slice shifted the reference pixel of every axis by its start;
    # a step was ignored
    from gbkfit.prep import FitsArrays
    write_cube('cube.fits')
    cube = FitsArrays.read('cube.fits')
    with pytest.raises(ValueError, match="one slice for each of the 3 axes"):
        cube.crop((slice(1, 3),))
    with pytest.raises(ValueError, match="of step 1"):
        cube.crop((slice(None), slice(None, None, 2), slice(None)))


def test_voronoi_bins_need_a_pixel_of_signal_and_noise():
    # Not "an S/N of nan, below the target"
    import gbkfit.prep
    with pytest.raises(ValueError, match="no pixel has finite signal"):
        gbkfit.prep.voronoi_bins(
            np.full((4, 4), np.nan), np.ones((4, 4)), 5)


def test_the_values_of_bins_are_those_of_their_pixels():
    # NaN for a bin without finite pixels; pixels of a bin that differ
    # are an error that names the bin
    from gbkfit.prep import bin_values
    index = np.array([[0, 0, -1], [2, 2, 1]])
    data = np.array([[3.0, 3.0, 7.0], [5.0, 5.0, np.nan]])
    np.testing.assert_array_equal(
        bin_values(index, 3, data), [3, np.nan, 5])
    data[1, 1] = 6
    with pytest.raises(ValueError, match="bin 2 hold different values"):
        bin_values(index, 3, data)


def test_the_bounding_box_of_a_mask_without_pixels_is_an_error():
    # The message is of the mask, not of the options of the prep task
    from gbkfit.prep import bounding_box
    assert bounding_box(np.eye(4)[1:3]) == (slice(0, 2), slice(1, 3))
    with pytest.raises(ValueError, match="^the mask keeps no pixel$"):
        bounding_box(np.zeros((3, 3)))


def test_the_continuum_checks_its_options_and_keeps_the_type():
    # Each check says what is wrong; a cube of float32 stays so
    import gbkfit.prep
    cube = np.ones((10, 2, 2), np.float32)
    with pytest.raises(ValueError, match="10 channels; it has shape"):
        gbkfit.prep.subtract_continuum(cube, np.zeros(9, bool))
    with pytest.raises(ValueError, match="at least 0, not -1"):
        gbkfit.prep.subtract_continuum(cube, np.zeros(10, bool), -1)
    less, continuum = gbkfit.prep.subtract_continuum(
        cube, np.zeros(10, bool))
    assert less.dtype == continuum.dtype == np.float32
    np.testing.assert_allclose(continuum, 1)


@pytest.mark.parametrize('keywords, message', [
    (dict(FSFMODE='MOFFAT3'), "MOFFAT1 or MOFFAT2; it is 'MOFFAT3'"),
    (dict(FSFMODE='MOFFAT1'), "FSFMODE MOFFAT1, but no field"),
    # A KeyError before
    (dict(FSFMODE='MOFFAT1', FSF00BET=2.5, FSF00FWA=0.9),
     "incomplete: .*FSF00FWB"),
    (dict(FSFMODE='MOFFAT1', FSF00FNC=2), "incomplete: .*FSF00FWA")])
def test_psf_of_muse_says_what_the_header_lacks(keywords, message):
    from gbkfit.prep import muse_psf_table
    with pytest.raises(ValueError, match=message):
        muse_psf_table(fits.Header(keywords))


def test_keywords_that_kmos3d_lacks_are_named():
    # A KeyError before
    from gbkfit.prep import kmos3d_lsf_table, kmos3d_psf
    with pytest.raises(ValueError, match="lacks ESO K3D RES COEFF1$"):
        kmos3d_lsf_table(fits.Header({
            'ESO K3D RES ORDER': 1, 'ESO K3D RES COEFF0': 1000.0}),
            fits.Header())
    with pytest.raises(
            ValueError,
            match="lacks ESO K3D PSF MOFFAT BETA, ESO K3D PSF MOFFAT PA$"):
        kmos3d_psf(fits.Header({
            'ESO K3D PSF MOFFAT FWHM_MAJ': 0.5,
            'ESO K3D PSF MOFFAT FWHM_MIN': 0.4}))
