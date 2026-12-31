"""
Tests for the data preparation tasks (gbkfit.tasks.prep): the prepared
files keep the world coordinates of the data they were cut from.
"""

import json
import os
from pathlib import Path

import astropy.io.fits as fits
import astropy.units as u
import astropy.wcs
import numpy as np
import pytest

from gbkfit.config import ConfigError
from gbkfit.dataset import dataset_parser
from gbkfit.io import read_data
from gbkfit.prep import FitsArrays, bounding_box, pixel_fluxes
from gbkfit.tasks import prep
from gbkfit.units import parse_unit
from support.prep import (
    HEADER, SHAPE, UNCHANGED, UNCHANGED_SPECTRA, assert_same_world,
    prep_pixel_spectra, write_cube, written)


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


def test_prep_refuses_data_of_a_bunit_that_is_not_a_unit():
    # Prep reads data as they are: it corrects no unit
    fits.writeto('bins.fits', np.zeros((2, 2), np.int32))
    fits.writeto('vel.fits', np.ones((2, 2)),
                 fits.Header(dict(BUNIT='METR/SEC')))
    with pytest.raises(ValueError, match="BUNIT 'METR/SEC' invalid$"):
        prep.prep_region_moments(
            'bins.fits', ['vel.fits'], [None], None, 'float32')


@pytest.mark.parametrize('unit, factor, flux', [
    # Pixels of 2 arcsec: 4 arcsec^2
    ('1e-20 erg/s/cm2/Angstrom', 1, '1e-20 erg/s/cm2/Angstrom'),
    ('Jy/pixel', 1, 'Jy'),
    ('1e-17 erg/s/cm2/Angstrom/arcsec2', 4, '1e-17 erg/s/cm2/Angstrom'),
    ('MJy/sr', 4 / 206264.806 ** 2, 'MJy')])
def test_the_flux_of_a_pixel(unit, factor, flux):
    # In an extension after an empty primary HDU, as in MUSE and JWST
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


def test_a_unit_per_solid_angle_of_no_angle_is_per_steradian():
    # The rayleigh: 1e10 / (4 pi) photons / s / m2 / sr (it failed to
    # make a factor of the area of a pixel in deg2)
    write_cube('cube.fits', HEADER | dict(
        CDELT1=-2 / 3600, CDELT2=2 / 3600, BUNIT='R'))
    cube = FitsArrays.read('cube.fits')
    scale, flux_unit = pixel_fluxes(
        cube.header, cube.unit, cube.beam, 'cube.fits')
    assert scale == pytest.approx(4 / 206264.806 ** 2, rel=1e-9)
    assert flux_unit == u.R * u.sr


def test_the_bounding_box_of_a_mask_without_pixels_is_an_error():
    # The message is of the mask, not of the options of the prep task
    assert bounding_box(np.eye(4)[1:3]) == (slice(0, 2), slice(1, 3))
    with pytest.raises(ValueError, match="^the mask keeps no pixel$"):
        bounding_box(np.zeros((3, 3)))
