
import copy
import logging

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits
from astropy.utils.masked import Masked

from gbkfit.config import ConfigError
from gbkfit.dataset import *
from gbkfit.grid import Coords, SpectralAxis, make_grid


def test_data():
    shape = (2, 5)
    data_d = np.full(shape, 10.0)
    data_m = np.full(shape, 1.0)
    data_e = np.full(shape, 2.0)
    # Default value tests
    data01 = Data(data_d)
    assert data01.data() is not data_d
    assert data01.dtype() == np.float64
    assert np.array_equal(data01.data(), data_d)
    assert np.array_equal(data01.mask(), np.ones(shape))
    assert data01.error() is None
    assert data01.size() == data_d.size
    assert data01.ndim() == 2
    assert data01.shape() == shape
    # Data tests
    data02 = Data(data_d, mask=data_m, error=data_e)
    assert data02.data() is not data_d
    assert data02.mask() is not data_m
    assert data02.error() is not data_e
    assert np.array_equal(data02.data(), data_d)
    assert np.array_equal(data02.mask(), data_m)
    assert np.array_equal(data02.error(), data_e)


def test_dataset_grid():
    data = Data(np.full((2, 5), 10.0))
    # Default value tests
    grid = DatasetPixelBrightness(data).grid()
    assert grid.size == (5, 2)
    assert grid.coords == Coords((1, 1), (2.0, 0.5), (0, 0), 0)
    assert grid.zero() == (-2.0, -0.5)
    # Scalar value tests
    grid = DatasetPixelBrightness(data, step=2, rpix=3, rval=4, rota=5).grid()
    assert grid.coords == Coords((2, 2), (3, 3), (4, 4), 5)
    # Vector value tests
    grid = DatasetPixelBrightness(
        data, step=(1, 2), rpix=(3, 4), rval=(5, 6), rota=7).grid()
    assert grid.coords == Coords((1, 2), (3, 4), (5, 6), 7)


def test_dataset_pixel_brightness(tmp_path):
    shape = (2, 5)
    data = Data(np.full(shape, 10.0), np.ones(shape), np.full(shape, 2.0))
    image01 = DatasetPixelBrightness(data)
    assert image01.shape() == data.shape()
    assert image01.dtype() == data.dtype()
    # Dump tests
    prefix = str(tmp_path / '')
    image01_info_dumped = dataset_parser.dump(
        image01, prefix=prefix, overwrite=True)
    # The options of its one data item are flat
    image01_info = dict(
        type='pixel_brightness',
        data=f'{prefix}brightness_d.fits',
        mask=f'{prefix}brightness_m.fits',
        error=f'{prefix}brightness_e.fits',
        step=(1, 1),
        rpix=(2.0, 0.5),
        rval=(0, 0),
        rota=0)
    assert image01_info_dumped == image01_info
    # Load tests
    image01_loaded = dataset_parser.load(image01_info)
    assert image01_loaded.grid().size == image01.grid().size
    np.testing.assert_allclose(
        image01_loaded.grid().coords.step, image01.grid().coords.step)
    assert image01_loaded.grid().coords.rpix == image01.grid().coords.rpix
    assert image01_loaded.grid().coords.rota == image01.grid().coords.rota
    np.testing.assert_array_equal(image01_loaded['brightness'].error(), 2)


def test_dataset_pixel_moments(tmp_path):
    # Every moment map, from moment0 to moment7, can be loaded from a
    # file
    for name in ['moment0', 'moment7']:
        fits.writeto(tmp_path / f'{name}.fits', np.ones((8, 20)))
    dataset = dataset_parser.load(dict(
        type='pixel_moments',
        moment0=dict(data=str(tmp_path / 'moment0.fits')),
        moment7=dict(data=str(tmp_path / 'moment7.fits'))))
    assert set(dataset.keys()) == {'moment0', 'moment7'}
    assert dataset.grid().size == (20, 8)


def test_dataset_items_must_have_the_same_world_coordinates(tmp_path):
    fits.writeto(tmp_path / 'moment0.fits', np.ones((8, 20)))
    fits.writeto(
        tmp_path / 'moment1.fits', np.ones((8, 20)), fits.Header(dict(CRPIX1=3)))
    with pytest.raises(Exception, match="map off the pixels of that of moment 0"):
        dataset_parser.load(dict(
            type='pixel_moments',
            moment0=dict(data=str(tmp_path / 'moment0.fits')),
            moment1=dict(data=str(tmp_path / 'moment1.fits'))))


@pytest.mark.parametrize('moment1, same', [
    # A step written to 8 digits: 8e-10 of it apart
    (dict(CDELT1=float(f'{-1 / 3600:.8E}')), True),
    # The spectral axis of one channel of a cube, of another frame
    (dict(NAXIS=3, CTYPE3='VRAD', CUNIT3='km/s', CDELT3=5.0, CRPIX3=1,
          CRVAL3=0.0, RESTFRQ=1.420405752e9, SPECSYS='BARYCENT'), True),
    # Half a pixel away
    (dict(CRPIX1=3.5), False)])
def test_maps_of_moments_on_the_same_pixels_are_one_grid(
        tmp_path, moment1, same):
    sky = dict(
        CTYPE1='RA---TAN', CUNIT1='deg', CDELT1=-1 / 3600, CRPIX1=3,
        CRVAL1=10.0, CTYPE2='DEC--TAN', CUNIT2='deg', CDELT2=1 / 3600,
        CRPIX2=2, CRVAL2=20.0)
    fits.writeto(tmp_path / 'moment0.fits', np.ones((4, 6)), fits.Header(sky))
    shape = (1, 4, 6) if 'NAXIS' in moment1 else (4, 6)
    fits.writeto(
        tmp_path / 'moment1.fits', np.ones(shape),
        fits.Header(sky | moment1))
    info = dict(
        type='pixel_moments',
        moment0=dict(data=str(tmp_path / 'moment0.fits'), error=1.0),
        moment1=dict(data=str(tmp_path / 'moment1.fits'), error=1.0))
    if not same:
        with pytest.raises(Exception, match="map off the pixels of that of moment 0"):
            dataset_parser.load(info)
        return
    grid = dataset_parser.load(info).grid()
    assert grid.size == (6, 4)
    np.testing.assert_allclose(grid.coords.rval, (10, 20))


def test_dataset_items_must_have_the_same_shape():
    with pytest.raises(ValueError, match="must have one shape"):
        DatasetPixelMoments(
            {0: Data(np.ones((8, 20))), 1: Data(np.ones((8, 21)))})


def test_dataset_reference_pixel_from_fits_header(tmp_path):
    # The FITS reference pixel (CRPIX) is 1-based; gbkfit's is 0-based.
    # Axes without a reference pixel use their centre.
    header = fits.Header(dict(CRPIX1=10, CDELT1=1, CDELT2=1))
    fits.writeto(tmp_path / 'data.fits', np.zeros((8, 20)), header)
    dataset = dataset_parser.load(dict(
        type='pixel_brightness', data=str(tmp_path / 'data.fits')))
    assert dataset.grid().coords.rpix == (9, 3.5)


def test_a_dataset_reads_a_mask_of_bad_pixels(tmp_path):
    # E.g. CALIFA's BADPIX: nonzero where the values are bad
    fits.writeto(tmp_path / 'data.fits', np.ones((8, 20)))
    bad = np.zeros((8, 20))
    bad[0, :5] = 1
    fits.writeto(tmp_path / 'bad.fits', bad)
    dataset = dataset_parser.load(dict(
        type='pixel_brightness', data=str(tmp_path / 'data.fits'),
        mask=str(tmp_path / 'bad.fits'), mask_kind='invalid'))
    assert dataset['brightness'].mask().sum() == 8 * 20 - 5


def test_dataset_reference_pixel_without_fits_header(tmp_path):
    fits.writeto(tmp_path / 'data.fits', np.zeros((8, 20)))
    dataset = dataset_parser.load(dict(
        type='pixel_brightness', data=str(tmp_path / 'data.fits')))
    assert dataset.grid().coords.rpix == (9.5, 3.5)


def test_dataset_reference_pixel_survives_fits_round_trip(tmp_path):
    dataset = DatasetPixelBrightness(Data(np.zeros((8, 20))), rpix=(3, 4), step=(2, 3))
    info = dataset.dump(prefix=str(tmp_path / ''))
    for key in ('step', 'rpix', 'rval', 'rota'):
        info.pop(key)
    loaded = dataset_parser.load(info)
    assert loaded.grid().coords.rpix == (3, 4)
    np.testing.assert_allclose(loaded.grid().coords.step, (2, 3), rtol=1e-12)


def test_dataset_round_trip_keeps_the_footprint(tmp_path):
    # One for the dataset: of a map, of the sky of a cube (for every
    # channel), and of moment maps (for all of them); its items are
    # masked outside it
    footprint = np.ones((8, 20))
    footprint[:, :3] = 0
    datasets = [
        DatasetPixelBrightness(Data(np.zeros((8, 20))), footprint=footprint),
        DatasetPixelSpectra(
            Data(np.zeros((6, 8, 20))), spectral=SpectralAxis(step=10),
            footprint=footprint),
        DatasetPixelMoments(
            {0: Data(np.zeros((8, 20))), 1: Data(np.zeros((8, 20)))},
            footprint=footprint)]
    for i, dataset in enumerate(datasets):
        for key, item in dataset.items():
            np.testing.assert_array_equal(
                item.mask(), np.broadcast_to(footprint, item.shape()))
        loaded = dataset_parser.load(
            dataset.dump(prefix=str(tmp_path / f'{i}_')))
        np.testing.assert_array_equal(loaded.footprint(), footprint)


def test_a_footprint_is_of_the_items_or_of_the_sky_of_a_cube():
    with pytest.raises(ValueError, match="shape of the data items"):
        DatasetPixelBrightness(Data(np.zeros((8, 20))), footprint=np.ones(5))
    cube = DatasetPixelSpectra(
        Data(np.zeros((6, 8, 20))), spectral=SpectralAxis(step=10),
        footprint=np.ones((6, 8, 20)))
    assert cube.footprint_of('spectra').shape == (6, 8, 20)


def test_a_footprint_is_inside_where_it_is_not_0():
    # E.g. the number of fibres on each pixel
    dataset = DatasetPixelBrightness(
        Data(np.zeros((2, 2))), footprint=np.array([[0, 3], [0.5, 0]]))
    np.testing.assert_array_equal(dataset.footprint(), [[0, 1], [1, 0]])


def test_a_slit_is_oriented_by_its_position_angle(tmp_path):
    # Its slit_pa, of its +x axis, is 90 degrees less than the rotation
    # of its grid (of +y, across it); files of a slit, without axes of
    # the sky, do not orient it: -90 (the rotation 0) unless given; a
    # dump and its load keep it
    spectral = SpectralAxis(step=10, convention='relativistic')
    slit = DatasetSlitSpectra(
        Data(np.ones((5, 8))), slit_pa=12.3, spectral=spectral)
    assert slit.grid().coords.rota == pytest.approx(102.3)
    info = slit.dump(prefix=str(tmp_path / ''))
    assert info['slit_pa'] == 12.3 and 'rota' not in info
    assert dataset_parser.load(copy.deepcopy(info)).slit_pa() == 12.3
    del info['slit_pa']
    loaded = dataset_parser.load(info)
    assert loaded.slit_pa() == -90 and loaded.grid().coords.rota == 0


def test_dataset_round_trip_keeps_the_rotation_and_the_velocities(tmp_path):
    dataset = DatasetPixelSpectra(
        Data(np.zeros((6, 8, 20))), step=(2, 2), rpix=(3, 4), rval=(150, 2),
        spectral=SpectralAxis(step=10, rpix=2, rval=1500), rota=30)
    info = dataset.dump(prefix=str(tmp_path / ''))
    for key in ('step', 'rpix', 'rval', 'rota'):
        info.pop(key)
    loaded = dataset_parser.load(info).grid()
    np.testing.assert_allclose(loaded.coords.rota, 30, atol=1e-9)
    np.testing.assert_allclose(
        loaded.coords.rval, (150, 2, 1500), rtol=1e-12)
    np.testing.assert_allclose(
        loaded.zero(), dataset.grid().zero(), atol=1e-9)
    # The spatial axes are measured from the reference pixel
    np.testing.assert_allclose(loaded.zero(), (-6, -8, 1480), atol=1e-9)


def test_dataset_options_replace_the_world_coordinates_of_files(tmp_path):
    # step and rota replace those of the headers of the data files; rpix
    # replaces the reference pixel, with the world position of the
    # header there as rval, and rval the reference value, at its pixel
    dataset = DatasetPixelSpectra(
        Data(np.zeros((6, 8, 20))), step=(2, 2), rpix=(3, 4), rval=(150, 2),
        spectral=SpectralAxis(step=10, rpix=2, rval=1500), rota=30)
    info = dataset.dump(prefix=str(tmp_path / ''))
    for key in ('step', 'rpix', 'rval', 'rota', 'spectral'):
        info.pop(key)
    coords = dataset_parser.load(info | dict(
        step=(1, 1), rota=45, spectral=dict(step=5))).grid().coords
    np.testing.assert_allclose(coords.step, (1, 1, 5))
    assert coords.rota == 45
    coords = dataset_parser.load(info | dict(
        rpix=(5, 6), spectral=dict(rpix=3))).grid().coords
    assert coords.rpix == (5, 6, 3)
    assert coords.rval[2] == pytest.approx(1510)
    coords = dataset_parser.load(info | dict(
        rval=(150, 2), spectral=dict(rval=1520))).grid().coords
    np.testing.assert_allclose(coords.rpix, (3, 4, 4), atol=1e-6)
    np.testing.assert_allclose(coords.rval, (150, 2, 1520))
    # The reference pixel of the sky and the value of the spectral
    # axis
    coords = dataset_parser.load(info | dict(
        rpix=(5, 6), spectral=dict(rval=1520))).grid().coords
    np.testing.assert_allclose(coords.rpix, (5, 6, 4), atol=1e-6)
    assert coords.rval[2] == 1520


def test_data_can_be_read_from_extensions(tmp_path):
    # e.g. JWST data, with the data in SCI and the error in ERR
    fits.HDUList([
        fits.PrimaryHDU(),
        fits.ImageHDU(np.full((8, 20), 3.0), name='SCI'),
        fits.ImageHDU(np.full((8, 20), 0.5), name='ERR')
    ]).writeto(tmp_path / 'data.fits')
    filename = str(tmp_path / 'data.fits')
    data, _ = Data.from_files((filename, 'SCI'), error=(filename, 'ERR'))
    assert data.data().mean() == 3.0
    assert data.error().mean() == 0.5


def test_files_of_errors_and_masks_without_coordinates_follow_the_data(
        tmp_path):
    # A cube of decreasing velocities (reversed on reading), with error
    # and mask files without world coordinates, in the axes of its file:
    # their values stay on the channels of the data
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CRVAL1=150.0, CRPIX1=2.0, CUNIT1='deg',
        CDELT1=-1 / 3600, CTYPE2='DEC--TAN', CRVAL2=2.0, CRPIX2=2.0,
        CUNIT2='deg', CDELT2=1 / 3600, CTYPE3='VRAD', CUNIT3='km/s',
        CRVAL3=1500.0, CRPIX3=1.0, CDELT3=-10.0))
    channel = np.arange(4.0)[:, None, None] * np.ones((4, 3, 3))
    fits.writeto(tmp_path / 'data.fits', channel, header)
    fits.writeto(tmp_path / 'error.fits', channel + 1)
    fits.writeto(tmp_path / 'mask.fits', (channel != 0).astype(float))
    data, _ = Data.from_files(
        str(tmp_path / 'data.fits'), mask=str(tmp_path / 'mask.fits'),
        error=str(tmp_path / 'error.fits'))
    np.testing.assert_array_equal(data.data()[:3, 0, 0], [3, 2, 1])
    np.testing.assert_array_equal(data.error()[:3, 0, 0], [4, 3, 2])
    np.testing.assert_array_equal(data.mask()[:, 0, 0], [1, 1, 1, 0])
    # They must be of the shape of the data, in the axes of its file
    fits.writeto(tmp_path / 'bad.fits', np.ones((3, 3, 4)))
    with pytest.raises(
            ValueError, match="errors 4×3×3 · must match the data, 3×3×4"):
        Data.from_files(
            str(tmp_path / 'data.fits'), error=str(tmp_path / 'bad.fits'))


def test_data_does_not_change_the_callers_arrays():
    data = np.ones((4, 4))
    data[0, 0] = np.nan
    error = np.ones((4, 4))
    Data(data, error=error)
    assert error[0, 0] == 1


def test_data_mask_errors_of_0_and_reject_negative_ones():
    # 0 is common for blank pixels of error maps; negative is wrong
    error = np.ones((2, 3))
    error[0, 0] = 0
    error[0, 1] = np.nan
    data = Data(np.ones((2, 3)), error=error)
    assert data.mask().sum() == 4
    assert np.isnan(data.data()[0, :2]).all()
    error[0, 1] = -1
    with pytest.raises(ValueError, match="errors cannot be negative"):
        Data(np.ones((2, 3)), error=error)


def test_data_take_one_error_for_all_their_values():
    values = np.array([[1.0, 2.0], [np.nan, 4.0]])
    data = Data(values, error=0.5, unit='Jy')
    np.testing.assert_array_equal(data.error(), [[0.5, 0.5], [np.nan, 0.5]])
    # With a unit, in that of the values
    data = Data(values, error=500 * u.mJy, unit='Jy')
    assert data.error()[0, 0] == 0.5
    with pytest.raises(ValueError, match="cannot be negative"):
        Data(values, error=-1.0)


def test_data_take_any_error_of_the_values_left_out():
    # An error map can mark the values left out (not finite or masked)
    # with a negative error, e.g. -1
    values = np.ones((2, 3))
    values[0, 0] = np.nan
    mask = np.ones((2, 3))
    mask[0, 1:] = 0
    error = np.ones((2, 3))
    error[0] = -1
    data = Data(values, mask, error)
    np.testing.assert_array_equal(data.mask(), [[0, 0, 0], [1, 1, 1]])
    assert np.isnan(data.error()[0]).all()


@pytest.mark.parametrize('masked', [np.ma.array, Masked])
def test_data_leave_out_the_values_of_masked_arrays(masked):
    values = np.array([1, 2, 3, 4], np.float32)
    data = Data(
        masked(values, mask=[True, False, False, False]),
        error=masked(values, mask=[False, False, True, False]))
    np.testing.assert_array_equal(data.mask(), [0, 1, 0, 1])
    np.testing.assert_array_equal(data.data(), [np.nan, 2, np.nan, 4])
    assert data.dtype() == np.float32
    # Masked integers too, which hold no NaN
    counts = Data(masked(np.arange(3), mask=[False, True, False]))
    np.testing.assert_array_equal(counts.data(), [0, np.nan, 2])


def test_data_of_arrays_with_a_unit():
    values = np.array([1.0, 2.0])
    data = Data(values * u.Jy, error=values * u.mJy)
    assert data.unit() == u.Jy
    np.testing.assert_allclose(data.error(), values * 1e-3)
    data = Data(values * u.Jy, error=values, unit='mJy')
    assert data.unit() == u.mJy
    np.testing.assert_allclose(data.data(), values * 1e3)
    np.testing.assert_array_equal(data.error(), values)
    for kwargs, message in (
            (dict(data=values * u.Jy, unit='K'), "cannot be converted to 'K'"),
            (dict(data=values, error=values * u.Jy), "the data have no unit")):
        with pytest.raises(ValueError, match=message):
            Data(**kwargs)


def test_data_keep_their_precision(tmp_path):
    # Floats keep their type, and the others become float64, in native
    # byte order (FITS files are big-endian); the mask and the error
    # take the type of the values. A scalar error is not rounded.
    fits.writeto(tmp_path / 'data.fits', np.ones((8, 20), np.int16))
    data, _ = Data.from_files(str(tmp_path / 'data.fits'), error=0.5)
    assert data.dtype() == np.float64 and data.error()[0, 0] == 0.5
    assert Data(np.ones(3, np.float32)).dtype() == np.float32
    data = Data(
        np.ones(3, '>f8'), mask=np.ones(3, int), error=np.ones(3, np.float32))
    assert data.data().dtype == data.mask().dtype == data.error().dtype == (
        np.dtype(np.float64))


def test_observations_have_their_own_dtype(tmp_path):
    # The data are converted to it when they are sent to the device
    from gbkfit.observation import observation_parser
    fits.writeto(tmp_path / 'image.fits', np.ones((8, 20), np.float64))
    dataset = dataset_parser.load(dict(
        type='pixel_brightness', data=str(tmp_path / 'image.fits')))
    observation = observation_parser.load(
        dict(type='pixel_brightness'), dataset=dataset)
    assert observation.dtype() == np.float32
    assert dataset.dtype() == np.float64
    assert observation.size() == (20, 8)


def test_dataset_steps_must_be_positive():
    with pytest.raises(ValueError, match="must be greater than 0"):
        DatasetPixelBrightness(Data(np.ones((8, 20))), step=(1, -1))


@pytest.mark.parametrize('dataset_type, shape', [
    ('pixel_brightness', (3, 8, 20)), ('pixel_moments', (3, 8, 20)),
    ('pixel_spectra', (8, 20)), ('slit_spectra', (3, 8, 20)),
    ('slitless_spectra', (3, 8, 20))])
def test_datasets_check_the_number_of_axes(tmp_path, dataset_type, shape):
    # e.g. a cube loaded as an image
    fits.writeto(tmp_path / 'data.fits', np.ones(shape, np.float32))
    # Datasets of one data item take its options flat
    data = dict(data=str(tmp_path / 'data.fits'))
    if dataset_type == 'pixel_moments':
        data = dict(moment0=data)
    with pytest.raises(Exception, match="axes"):
        dataset_parser.load(dict(type=dataset_type) | data)


def test_files_are_read_without_their_axes_of_length_1(tmp_path):
    # e.g. a radio cube with an axis of Stokes
    fits.writeto(tmp_path / 'data.fits', np.ones((1, 3, 8, 20), np.float32))
    dataset = dataset_parser.load(
        dict(type='pixel_spectra', data=str(tmp_path / 'data.fits')))
    assert dataset.shape() == (3, 8, 20)


def test_datasets_read_ambiguous_velocities_by_their_convention(tmp_path):
    # A cube of MIRIAD (e.g. of LVHIS): VELO-HEL without VELREF
    header = fits.Header(dict(
        CTYPE1='RA---SIN', CDELT1=-1 / 3600, CTYPE2='DEC--SIN',
        CDELT2=1 / 3600, CRVAL1=150.0, CRPIX1=4.0, CRVAL2=2.0, CRPIX2=3.0,
        CTYPE3='VELO-HEL', CRVAL3=1e6, CDELT3=1e4,
        CRPIX3=1, CUNIT3='m/s'))
    fits.writeto(
        tmp_path / 'cube.fits', np.ones((5, 6, 7), np.float32), header)
    info = dict(type='pixel_spectra', data=str(tmp_path / 'cube.fits'))
    with pytest.raises(ValueError, match="VELREF missing"):
        dataset_parser.load(info)
    dataset = dataset_parser.load(
        info | dict(spectral=dict(convention='radio')))
    assert dataset.grid().coords.spectral.convention == 'radio'


def test_a_convention_other_than_that_of_the_data_warns(tmp_path, caplog):
    # VRAD states radio velocities: optical ones given relabel them (for
    # a header that is wrong), and a warning says so (a convention
    # copied by mistake would put the lines 3.4% off at 5000 km/s)
    header = fits.Header(dict(
        CTYPE1='RA---SIN', CDELT1=-1 / 3600, CTYPE2='DEC--SIN',
        CDELT2=1 / 3600, CRVAL1=150.0, CRPIX1=4.0, CRVAL2=2.0, CRPIX2=3.0,
        CTYPE3='VRAD', CRVAL3=5e6, CDELT3=1e4,
        CRPIX3=1, CUNIT3='m/s'))
    fits.writeto(
        tmp_path / 'cube.fits', np.ones((5, 6, 7), np.float32), header)
    info = dict(type='pixel_spectra', data=str(tmp_path / 'cube.fits'))
    with caplog.at_level(logging.WARNING):
        dataset = dataset_parser.load(
            info | dict(spectral=dict(convention='optical')))
    assert dataset.grid().coords.spectral.convention == 'optical'
    assert "states velocities of the convention 'radio'" in caplog.text


@pytest.mark.parametrize('rest, convention, relabelled', [
    # The same line: its wavelength in vacuum, c / f0, and its
    # frequency
    (dict(RESTFRQ=1.420405752e9), 'optical', (0.21106114 * u.m, 'vacuum')),
    (dict(RESTWAV=0.21106114), 'radio', (1.420405752e9 * u.Hz, None)),
    # Velocities of a wavelength in air: that in vacuum gives the
    # frequency
    (dict(RESTWAV=6564.614e-10, AIRORVAC='air'), 'radio',
     (4.566795e14 * u.Hz, None)),
    # Relativistic velocities keep the rest as it is
    (dict(RESTFRQ=1.420405752e9), 'relativistic',
     (1.420405752e9 * u.Hz, None))])
def test_relabelled_velocities_keep_the_line_of_their_rest(
        tmp_path, rest, convention, relabelled):
    # A convention given for files of another relabels their velocities,
    # with the rest of the same line for it
    stated = 'radio' if 'RESTFRQ' in rest else 'optical'
    header = fits.Header(dict(
        CTYPE1='RA---SIN', CDELT1=-1 / 3600, CTYPE2='DEC--SIN',
        CDELT2=1 / 3600, CRVAL1=150.0, CRPIX1=4.0, CRVAL2=2.0, CRPIX2=3.0,
        CTYPE3=dict(radio='VRAD', optical='VOPT')[stated],
        CRVAL3=5e6, CDELT3=1e4, CRPIX3=1, CUNIT3='m/s') | rest)
    fits.writeto(
        tmp_path / 'cube.fits', np.ones((5, 6, 7), np.float32), header)
    coords = dataset_parser.load(dict(
        type='pixel_spectra', data=str(tmp_path / 'cube.fits'),
        spectral=dict(convention=convention))).grid().coords
    assert coords.spectral.convention == convention
    np.testing.assert_allclose(coords.rval[2], 5000)
    expected, medium = relabelled
    assert coords.spectral.medium == medium
    if expected is None:
        assert coords.spectral.rest is None
    else:
        assert coords.spectral.rest.unit == expected.unit
        assert coords.spectral.rest.value == pytest.approx(expected.value, rel=1e-5)


def test_observation_grid_comes_from_the_data(tmp_path):
    # The grid comes from the data paired with it, and a dump of the
    # observation does not repeat it (nor the data); the observation can
    # give it too, for the observation without data: with data, it is
    # that of the data
    from gbkfit.observation import observation_parser
    fits.writeto(tmp_path / 'image.fits', np.ones((8, 20)))
    info = dict(type='pixel_brightness')
    data = dataset_parser.load(dict(
        type='pixel_brightness', data=str(tmp_path / 'image.fits')))
    observation = observation_parser.load(info, dataset=data)
    assert observation.size() == (20, 8)
    dumped = observation_parser.dump(
        observation, prefix=str(tmp_path / 'dump_'))
    assert not {'size', 'step', 'rpix', 'rval', 'rota', 'dataset'} \
        & set(dumped)
    assert dumped['median_size'] is None
    given = observation_parser.load(
        info | dict(size=[20, 8], step=1, median_size=3), dataset=data)
    assert given.grid() == observation.grid()
    assert given.dump()['median_size'] == 3
    for other in (dict(size=[28, 28], step=0.5), dict(step=1)):
        assert observation_parser.load(
            info | other, dataset=data).grid() == observation.grid()


def test_other_data_of_an_observation_give_it_their_grid():
    # A copy with other data, e.g. mock data, is the same observation;
    # the data win: data of another grid give it theirs
    from gbkfit.observation import ObservationPixelBrightness
    data = DatasetPixelBrightness(Data(np.ones((8, 20))), rota=30)
    moments = DatasetPixelMoments({0: Data(np.ones((8, 20)))})
    observation = ObservationPixelBrightness(size=(10, 10), median_size=3)
    copy = observation.for_data(data)
    assert copy.data_properties() is not None
    assert observation.data_properties() is None
    assert copy.grid() == data.grid()
    assert copy.dump()['median_size'] == 3
    with pytest.raises(ValueError, match="data of pixel moments"):
        observation.for_data(moments)
    with pytest.raises(ValueError, match="data of pixel moments"):
        ObservationPixelBrightness.from_data(moments, size=(20, 8))


def test_pixel_spectra_rest_comes_from_the_data(tmp_path):
    # The rest of the spectral axis of the data is that of the
    # observation (one it gives serves only without data)
    from gbkfit.observation import observation_parser
    dataset = DatasetPixelSpectra(
        Data(np.ones((6, 8, 20))), step=(1, 1),
        spectral=SpectralAxis(step=10, rest='6562.8 Angstrom'))
    data_info = dataset.dump(prefix=str(tmp_path / ''))
    data_info.pop('type')
    loaded = dataset_parser.load(dict(type='pixel_spectra') | dict(data_info))
    rest = dataset.grid().coords.spectral.rest
    assert loaded.grid().coords.spectral.rest == rest
    observation = observation_parser.load(
        dict(type='pixel_spectra'), dataset=loaded)
    assert observation.spectral().rest() == rest
    assert observation_parser.load(
        dict(type='pixel_spectra', spectral=dict(rest='5006.8 Angstrom')),
        dataset=loaded).spectral().rest() == rest


def test_pixel_brightness_has_no_rest(tmp_path):
    # An image has no spectral axis: rest is an unknown option
    fits.writeto(tmp_path / 'image.fits', np.ones((8, 20)))
    with pytest.raises(ConfigError, match="unknown options: 'rest'"):
        dataset_parser.load(dict(
            type='pixel_brightness', data=str(tmp_path / 'image.fits'),
            rest='6562.8 Angstrom'))


def test_data_error_is_a_number_or_a_file():
    # A bool is an int in Python, but not an error
    fits.writeto('data.fits', np.ones((4, 4), np.float32))
    assert Data.from_files('data.fits', error=2)[0].error()[0, 0] == 2
    with pytest.raises(Exception, match="a number or a file"):
        Data.from_files('data.fits', error=True)
    for error in (0, -1, float('nan')):
        with pytest.raises(Exception, match="must be positive"):
            Data.from_files('data.fits', error=error)


def test_data_items_are_mappings_or_null():
    # A null item is absent; an item that is not a mapping (e.g. a file
    # name) is an error that names the type of an item
    fits.writeto('m1.fits', np.ones((4, 4), np.float32))
    dataset = DatasetPixelMoments.load(dict(moment1=dict(data='m1.fits'), moment2=None))
    assert set(dataset.keys()) == {'moment1'}
    with pytest.raises(Exception, match="must be of type DataFiles"):
        DatasetPixelMoments.load(dict(moment1='m1.fits'))


def test_data_mask_values_that_are_not_finite():
    # Their residual would be NaN, or infinite
    data = Data(np.array([[np.nan, 1.0], [np.inf, 2.0]]))
    np.testing.assert_array_equal(data.mask(), [[0, 1], [0, 1]])


def test_datasets_from_files_in_python(tmp_path):
    # Reading the files from Python gives what the configuration gives
    from gbkfit.io import write_data
    grid = make_grid(
        (6, 5, 4), (0.5, 0.5, 10), rval=(150, 2, 1000), spectral_axis=2,
        rest='6562.8 Angstrom')
    write_data(
        str(tmp_path / 'cube.fits'), np.ones((4, 5, 6)), grid.coords, 2)
    spectra = DatasetPixelSpectra.from_files(
        str(tmp_path / 'cube.fits'), error=0.5)
    loaded = dataset_parser.load(dict(
        type='pixel_spectra', data=str(tmp_path / 'cube.fits'), error=0.5))
    assert spectra.grid() == loaded.grid()
    np.testing.assert_allclose(spectra.grid().coords.step, grid.coords.step)
    np.testing.assert_array_equal(
        spectra['spectra'].error(), loaded['spectra'].error())
    for order in (0, 1):
        fits.writeto(tmp_path / f'm{order}.fits', np.ones((5, 6)))
    moments = DatasetPixelMoments.from_files(
        moment0=DataFiles(str(tmp_path / 'm0.fits')),
        moment1=DataFiles(str(tmp_path / 'm1.fits'), error=0.5), step=2)
    assert list(moments) == ['moment0', 'moment1']
    assert moments['moment1'].error()[0, 0] == 0.5
    assert moments.grid().coords.step == (2, 2)


@pytest.mark.parametrize('call, message', [
    (lambda: DatasetPixelMoments({8: Data(np.ones((2, 2)))}),
     "orders of the moments are 0 to 7"),
    (lambda: DatasetPixelMoments.from_files(), "no moments")])
def test_moments_of_datasets_are_checked(call, message):
    with pytest.raises((ValueError, ConfigError), match=message):
        call()


def test_data_have_the_unit_and_beam_of_their_header(tmp_path):
    # The BUNIT and the beam (in degrees) of the header; the options of
    # the configuration replace them, a BUNIT that is not a unit is an
    # error unless a unit is given, and a dump keeps them
    import astropy.units as u
    header = fits.Header(dict(
        BUNIT='Jy/beam.km/s', BMAJ=66 / 3600, BMIN=53.7 / 3600, BPA=-66.5))
    fits.writeto(tmp_path / 'm0.fits', np.ones((8, 20)), header)
    data, _ = Data.from_files(str(tmp_path / 'm0.fits'))
    assert data.unit() == u.Jy * u.km / u.s / u.beam
    assert data.beam().bmaj == pytest.approx(66)
    assert data.beam().area() == pytest.approx(1.1331 * 66 * 53.7, rel=1e-4)
    given, _ = Data.from_files(
        str(tmp_path / 'm0.fits'), unit='K km/s', beam=dict(bmaj=10, bmin=8))
    assert given.unit() == u.K * u.km / u.s and given.beam().bmin == 8
    fits.writeto(tmp_path / 'odd.fits', np.ones((8, 20)),
                 fits.Header(dict(BUNIT='counts per banana')))
    with pytest.raises(ValueError, match="'counts per banana' invalid"):
        Data.from_files(str(tmp_path / 'odd.fits'))
    assert Data.from_files(
        str(tmp_path / 'odd.fits'), unit='ct')[0].unit() == u.ct
    dataset = DatasetPixelMoments({0: data})
    info = dataset.dump(str(tmp_path / 'dump_'))
    assert info['moment0']['unit'] == 'Jy km beam-1 s-1'
    loaded = dataset_parser.load(info)
    assert loaded['moment0'].unit() == data.unit()
    assert loaded['moment0'].beam().bpa == pytest.approx(-66.5)


def test_data_of_a_bunit_that_is_not_a_unit_need_a_unit(tmp_path):
    # Any data, not only velocities, which would be taken to be in
    # km/s; a unit given replaces it
    header = fits.Header(dict(BUNIT='counts per banana'))
    for name in ('moment0', 'moment1'):
        fits.writeto(tmp_path / f'{name}.fits', np.ones((8, 20)), header)
        with pytest.raises(ValueError, match="'counts per banana' invalid"):
            dataset_parser.load(dict(
                type='pixel_moments',
                **{name: dict(data=str(tmp_path / f'{name}.fits'))}))
    dataset = dataset_parser.load(dict(
        type='pixel_moments',
        moment0=dict(data=str(tmp_path / 'moment0.fits'), unit='ct'),
        moment1=dict(data=str(tmp_path / 'moment1.fits'), unit='m/s')))
    assert dataset['moment0'].unit() == u.ct
    np.testing.assert_allclose(dataset['moment1'].data(), 1e-3)


def test_moments_of_velocity_are_in_km_s():
    # E.g. maps of BUNIT m/s: the velocity and the dispersion in km/s,
    # the central moment of order 3 in (km/s)^3, or h3 of a
    # Gauss-Hermite series dimensionless; a unit of another kind is an
    # error
    import astropy.units as u
    from gbkfit.dataset import DatasetPixelMoments
    velocity = Data(
        np.full((4, 4), 1500.0), error=np.full((4, 4), 20.0), unit='m/s')
    dispersion = Data(np.full((4, 4), 3e4), unit='m/s')
    skew = Data(np.full((4, 4), 2e9), unit='m3/s3')
    dataset = DatasetPixelMoments({1: velocity, 2: dispersion, 3: skew})
    np.testing.assert_allclose(dataset['moment1'].data(), 1.5)
    np.testing.assert_allclose(dataset['moment1'].error(), 0.02)
    assert dataset['moment1'].unit() == u.km / u.s
    np.testing.assert_allclose(dataset['moment2'].data(), 30)
    np.testing.assert_allclose(dataset['moment3'].data(), 2)
    hermite = DatasetPixelMoments(
        {}, {3: Data(np.full((4, 4), 5.0), unit='%')})
    np.testing.assert_allclose(hermite['h3'].data(), 0.05)
    assert hermite['h3'].unit() == u.dimensionless_unscaled
    with pytest.raises(ValueError, match="is in a unit of velocity"):
        DatasetPixelMoments({1: Data(np.ones((4, 4)), unit='Jy')})
    # h3 has no unit, and the central moment of order 3 one of
    # velocity
    with pytest.raises(ValueError, match="is the item h3"):
        DatasetPixelMoments({3: Data(np.ones((4, 4)), unit='%')})
    with pytest.raises(ValueError, match="h3 is dimensionless"):
        DatasetPixelMoments({}, {3: Data(np.ones((4, 4)), unit='Jy')})


def test_noise_correlation_is_the_shape_on_the_pixel_separations(tmp_path):
    # A round beam of FWHM 4 pixels is half its peak 2 pixels away; the
    # correlation reaches the largest separations of the data (8 x 20)
    for name in ('moment0', 'moment1'):
        fits.writeto(tmp_path / f'{name}.fits', np.ones((8, 20)))
    info = dict(
        type='pixel_moments',
        moment0=dict(data=str(tmp_path / 'moment0.fits')),
        moment1=dict(
            data=str(tmp_path / 'moment1.fits'),
            spatial_correlation=dict(type='gauss', bmaj=4, bmin=4)))
    dataset = dataset_parser.load(info)
    assert dataset.noise_correlation('moment0') is None
    correlation = dataset.noise_correlation('moment1')
    assert correlation.spectral is None
    spatial = correlation.spatial
    assert spatial.shape == (15, 39)
    assert spatial[7, 19] == 1
    np.testing.assert_allclose(spatial[7, 21], 0.5)
    np.testing.assert_allclose(spatial, spatial[::-1, ::-1])
    # It is dumped with its item
    loaded = dataset_parser.load(dataset.dump(prefix=str(tmp_path / 'd_')))
    np.testing.assert_array_equal(
        loaded.noise_correlation('moment1').spatial, spatial)


def test_noise_correlation_along_the_channels():
    from gbkfit.instrument import LSFGauss
    # A Gaussian of sigma 10 km/s on channels of 10 km/s
    data = Data(
        np.ones((5, 4, 3)), spectral_correlation=LSFGauss(10 * u.km / u.s))
    dataset = DatasetPixelSpectra(
        data, step=(1, 1), spectral=SpectralAxis(step=10))
    correlation = dataset.noise_correlation('spectra')
    assert correlation.spatial is None
    np.testing.assert_allclose(
        correlation.spectral, np.exp(-0.5 * np.arange(-4, 5) ** 2))


def test_noise_correlations_only_where_the_data_have_them(tmp_path):
    import astropy.units as u
    from gbkfit.instrument import LSFGauss, PSFGauss, SpectralTable
    fits.writeto(tmp_path / 'data.fits', np.ones((8, 20)))
    # An image has no spectral axis: the option is not one of its own
    with pytest.raises(
            ConfigError, match="unknown options: 'spectral_correlation'"):
        dataset_parser.load(dict(
            type='pixel_brightness', data=str(tmp_path / 'data.fits'),
            spectral_correlation=dict(
                type='gauss', sigma='10 km/s')))
    # Nor can its data have one: refused with them
    with pytest.raises(ValueError, match="no spectral axis"):
        DatasetPixelBrightness(
            Data(np.ones((8, 20)),
                 spectral_correlation=LSFGauss(10 * u.km / u.s)))
    # Spectra along a slit are not on a grid of the sky: their noise is
    # correlated along their channels alone
    with pytest.raises(ValueError, match="no pixels of the sky"):
        DatasetSlitSpectra(
            Data(np.ones((8, 20)), spatial_correlation=PSFGauss(1)))
    # A correlation does not vary along the spectral axis
    sigma = SpectralTable([5000, 7000] * u.AA, [1, 2])
    with pytest.raises(ValueError, match="must not vary"):
        Data(np.ones((8, 20)), spatial_correlation=PSFGauss.varying(
            sigma=sigma))


def test_the_mask_of_signal_keeps_a_line_and_leaves_the_noise():
    from gbkfit import prep
    rng = np.random.default_rng(1)
    cube = rng.normal(0, 1, (20, 30, 30))
    cube[8:12, 10:20, 10:20] += 10
    mask = prep.signal_mask(cube, 5, 2.5, 0.1)
    assert mask[8:12, 10:20, 10:20].all()
    assert mask.sum() < 1.1 * 400
    # Cut to its positive values, its noise cannot be measured: given
    positive = np.where(cube > 0, cube, np.nan)
    assert not prep.signal_mask(positive, 5, 2.5, 0.1).any()
    np.testing.assert_array_equal(prep.signal_mask(
        positive, 5, 2.5, 0.1, np.ones_like(cube)), prep.signal_mask(
            cube, 5, 2.5, 0.1, np.ones_like(cube)))


def test_datasets_dumped_together_need_a_prefix_each(tmp_path):
    # By keyword or position; one dataset needs none
    images = [
        DatasetPixelBrightness(Data(np.full((3, 4), value)))
        for value in (1.0, 2.0)]
    with pytest.raises(ValueError, match="a different prefix each"):
        dataset_parser.dump(images, prefix=['a_', 'a_'])
    with pytest.raises(ValueError, match="a different prefix each"):
        dataset_parser.dump(images)
    prefixes = [str(tmp_path / 'a_'), str(tmp_path / 'b_')]
    infos = dataset_parser.dump(images, prefixes)
    assert [dataset_parser.load(info)['brightness'].data()[0, 0]
            for info in infos] == [1, 2]
    one = dataset_parser.dump(images[:1])
    assert one[0]['data'] == 'brightness_d.fits'


def test_the_spectra_of_a_slit_are_masked_whole_as_they_are_read(
        tmp_path, caplog):
    # As those of pixels and regions: when their values are first used,
    # with the values lost in the log
    data = np.ones((6, 4))
    data[2, 1] = np.nan
    fits.writeto(tmp_path / 'slit.fits', data)
    with caplog.at_level(logging.INFO):
        dataset = dataset_parser.load(dict(
            type='slit_spectra', data=str(tmp_path / 'slit.fits'),
            mask_whole_spectra=True))
        assert not dataset['spectra'].is_read()
        masked = dataset['spectra'].mask()
    assert masked[:, 1].sum() == 0 and masked.sum() == 18
    assert "values masked with whole spectra of spectra: 5" in caplog.text


def test_the_maps_of_moments_are_checked_for_their_axes_first(tmp_path):
    # A cube for the first map is its own error, not one of the second
    fits.writeto(tmp_path / 'm0.fits', np.ones((3, 4, 5)))
    fits.writeto(tmp_path / 'm1.fits', np.ones((4, 5)))
    with pytest.raises(ValueError, match="data of 3 axes") as error:
        dataset_parser.load(dict(
            type='pixel_moments', moment0=dict(data=str(tmp_path / 'm0.fits')),
            moment1=dict(data=str(tmp_path / 'm1.fits'))))
    assert error.value.config_path == ['moment0', 'data']


def test_region_data_are_of_the_channels_of_their_valid_pixels():
    bins = RegionsBins(np.array([[0, 1]]), valid=np.ones((4, 1, 2)))
    with pytest.raises(ValueError, match="valid pixels of 4 channels") as e:
        DatasetRegionSpectra(Data(np.ones((6, 2))), bins)
    assert e.value.config_path == ['regions', 'valid']
    DatasetRegionSpectra(Data(np.ones((4, 2))), bins)
    with pytest.raises(ValueError, match="moments are of whole spectra"):
        DatasetRegionMoments({0: Data(np.ones(2))}, bins)


def test_a_footprint_is_outside_where_it_is_not_finite():
    # As that of a file
    footprint = np.array([[1.0, np.nan, np.inf], [0, 2, 1]])
    dataset = DatasetPixelBrightness(
        Data(np.ones((2, 3))), footprint=footprint)
    np.testing.assert_array_equal(
        dataset.footprint(), [[1, 0, 0], [0, 1, 1]])


FOOTPRINT = np.array([[1, 0, 3], [0, 1, 1]])
INSIDE = [[True, False, True], [False, True, True]]


@pytest.mark.parametrize(
    'dtype', [bool, np.uint8, np.int32, np.float32, np.float64])
def test_a_footprint_is_of_any_type(dtype):
    dataset = DatasetPixelBrightness(
        Data(np.ones((2, 3))), footprint=FOOTPRINT.astype(dtype))
    np.testing.assert_array_equal(dataset.footprint(), INSIDE)
    np.testing.assert_array_equal(dataset['brightness'].mask(), INSIDE)


@pytest.mark.parametrize(
    'dtype', [np.uint8, np.int16, np.int32, np.float32, np.float64])
def test_a_footprint_file_is_of_any_type(tmp_path, dtype):
    # Read without the data, and dumped and read back
    fits.writeto(tmp_path / 'data.fits', np.ones((2, 3), np.float32))
    fits.writeto(tmp_path / 'fp.fits', FOOTPRINT.astype(dtype))
    dataset = dataset_parser.load(dict(
        type='pixel_brightness', data=str(tmp_path / 'data.fits'),
        footprint=str(tmp_path / 'fp.fits')))
    np.testing.assert_array_equal(dataset.footprint(), INSIDE)
    assert not dataset['brightness'].is_read()
    loaded = dataset_parser.load(dataset.dump(prefix=str(tmp_path / 'd_')))
    np.testing.assert_array_equal(loaded.footprint(), INSIDE)
    np.testing.assert_array_equal(loaded['brightness'].mask(), INSIDE)


def test_data_without_a_unit_cannot_be_converted():
    with pytest.raises(ValueError, match="the data have no unit to give"):
        Data(np.ones(3)).to_unit(u.km / u.s)


@pytest.mark.parametrize('moment1, options, path', [
    (dict(error=2.0, error_kind='variance'), {}, ['moment1', 'error_kind']),
    (dict(unit='Jy'), {}, ['moment1', 'unit']),
    ({}, dict(outliers=dict(size=[3, 3], nsigma=-1)), ['outliers', 'nsigma'])])
def test_the_errors_of_options_are_at_them(tmp_path, moment1, options, path):
    fits.writeto(tmp_path / 'm1.fits', np.ones((4, 5)))
    config = dict(
        type='pixel_moments',
        moment1=dict(data=str(tmp_path / 'm1.fits')) | moment1) | options
    with pytest.raises((ValueError, ConfigError)) as error:
        dataset_parser.load(config)
    assert error.value.config_path == path


def test_region_spectra_have_the_axes_of_their_type(tmp_path):
    fits.writeto(tmp_path / 'cube.fits', np.ones((3, 4, 5)))
    regions = dict(
        type='apertures', apertures=[dict(type='circle', x=0, y=0, radius=1)])
    with pytest.raises(ValueError, match="data of 3 axes") as error:
        dataset_parser.load(dict(
            type='region_spectra', data=str(tmp_path / 'cube.fits'),
            regions=regions, spectral=dict(convention='radio')))
    assert error.value.config_path == ['data']
