"""Voxels without data give no value in a view, and never 0."""

import numpy as np

from builders import write_cube


AXIS = dict(
    CTYPE3='VRAD', CRVAL3=0.0, CRPIX3=1.0, CDELT3=10.0, CUNIT3='km/s',
    RESTFRQ=1420405751.768)


def write_ones(root, name, *missing):
    """
    Write a cube of ones with 3 x 5 pixels and 7 channels, in which some
    voxels have no value.
    """
    values = np.ones((7, 5, 3))
    for where in missing:
        values[where] = np.nan
    return write_cube(root, name, values, **AXIS)


PIXEL = np.s_[:, 4, 2]
CHANNEL = np.s_[3]


def test_a_pixel_without_values_is_blank_and_not_summed(pictures, root):
    cube = write_ones(root, 'pixel.fits', PIXEL)
    blank = np.zeros((5, 3), bool)
    blank[4, 2] = True
    np.testing.assert_array_equal(
        np.isnan(pictures.plane(cube, 0)), blank)
    assert np.isnan(pictures.spectrum(cube, pixel=(2, 4)).values).all()
    np.testing.assert_array_equal(pictures.spectrum(cube).values, 14)
    dataset = dict(type='pixel_spectra', data=cube)
    for maps in (pictures.moments(cube), pictures.dataset_moments(dataset)):
        for values in maps.values():
            np.testing.assert_array_equal(np.isnan(values), blank)
        np.testing.assert_allclose(maps['moment0'][~blank], 70)


def test_a_channel_without_values_has_no_sum(pictures, root):
    cube = write_ones(root, 'channel.fits', CHANNEL)
    np.testing.assert_array_equal(
        pictures.spectrum(cube).values, [15, 15, 15, np.nan, 15, 15, 15])


def test_a_channel_without_values_adds_nothing_to_the_moments(
        pictures, root):
    # The middle channel has no values, so the mean velocity does not
    # change
    cube = write_ones(root, 'channel.fits', CHANNEL)
    dataset = dict(type='pixel_spectra', data=cube)
    for maps in (pictures.moments(cube), pictures.dataset_moments(dataset)):
        np.testing.assert_allclose(maps['moment0'], 60)
        np.testing.assert_allclose(maps['moment1'], 30, rtol=1e-6)


def test_a_channel_without_values_has_no_profile(pictures, root):
    sums, errors = pictures.profiles(dict(
        type='pixel_spectra', error=0.1,
        data=write_ones(root, 'channel.fits', CHANNEL)))
    np.testing.assert_array_equal(
        sums, [15, 15, 15, np.nan, 15, 15, 15])
    np.testing.assert_array_equal(np.isnan(errors), np.isnan(sums))


def test_data_without_signal_have_no_profile(pictures, root):
    # The data are 1 with errors of 1, so no pixel has signal. The sum
    # is then unknown, not 0.
    for sums in pictures.profiles(dict(
            type='pixel_spectra', error=1.0,
            data=write_ones(root, 'faint.fits'))):
        assert np.isnan(sums).all()


def test_a_masked_pixel_of_a_dataset_is_blank(pictures, root):
    # The mask is a file of its own, and the data have a value in every
    # pixel
    data = write_cube(root, 'image.fits', np.ones((1, 5, 3)))
    mask = np.ones((1, 5, 3))
    mask[0, 4, 2] = 0
    dataset = dict(
        type='pixel_brightness', data=data,
        mask=write_cube(root, 'mask.fits', mask))
    seen = pictures.dataset_map(dataset, 'brightness')
    assert np.isnan(seen[4, 2])
    assert np.count_nonzero(np.isnan(seen)) == 1
