"""
The axes of the views of a cube. The cube has 3 pixels along x, 5 along
y and 7 channels, so that no two axes can be confused. The value of a
voxel gives its place: 100 times the channel, plus 10 times y, plus x.
"""

import numpy as np
import pytest

from builders import write_cube


@pytest.fixture
def cube(root):
    """
    The path of the cube. Its channels are 10 km/s wide and start at 0.
    """
    channel, y, x = np.mgrid[:7, :5, :3]
    return write_cube(
        root, 'cube.fits', 100 * channel + 10 * y + x, CTYPE3='VRAD',
        CRVAL3=0.0, CRPIX3=1.0, CDELT3=10.0, CUNIT3='km/s',
        RESTFRQ=1420405751.768)


def test_the_axes_of_a_file_have_their_sizes(pictures, cube):
    assert pictures.axes(cube) == {
        'RA---TAN': 3, 'DEC--TAN': 5, 'VRAD': 7}


def test_a_channel_has_rows_along_x(pictures, cube):
    y, x = np.mgrid[:5, :3]
    np.testing.assert_array_equal(
        pictures.plane(cube, 6), 600 + 10 * y + x)


def test_a_spectrum_is_of_its_pixel(pictures, cube):
    spectrum = pictures.spectrum(cube, pixel=(2, 4))
    np.testing.assert_array_equal(
        spectrum.values, 100 * np.arange(7) + 42)
    np.testing.assert_allclose(spectrum.spectral, 10 * np.arange(7))


def test_a_sum_is_of_the_pixels_of_its_box(pictures, cube):
    # The box has x = 1 and 2 and y = 3 and 4. In the first channel its
    # values are 31, 32, 41 and 42.
    np.testing.assert_array_equal(
        pictures.spectrum(cube, box=(1, 2, 3, 4)).values,
        400 * np.arange(7) + 146)


def test_the_moments_are_maps_of_the_sky(pictures, cube):
    # The moment is 10 km/s times the sum of the 7 channels
    y, x = np.mgrid[:5, :3]
    np.testing.assert_allclose(
        pictures.moments(cube)['moment0'],
        10 * (2100 + 70 * y + 7 * x), rtol=1e-6)


def test_a_cut_goes_from_the_west_to_the_east(pictures, cube):
    # The cut goes along the middle row (y = 2). x decreases to the
    # east.
    positions, values = pictures.pv(cube, position_angle=90)
    np.testing.assert_allclose(positions, [-1, 0, 1])
    np.testing.assert_allclose(
        values, 100 * np.arange(7)[:, None] + [22, 21, 20], atol=1e-9)


def test_a_cut_goes_from_the_south_to_the_north(pictures, cube):
    # The cut goes along the middle column (x = 1)
    positions, values = pictures.pv(cube, position_angle=0)
    np.testing.assert_allclose(positions, [-2, -1, 0, 1, 2])
    np.testing.assert_allclose(
        values, 100 * np.arange(7)[:, None] + [1, 11, 21, 31, 41],
        atol=1e-9)


def test_a_dataset_is_seen_as_its_file(pictures, cube):
    dataset = dict(type='pixel_spectra', data=cube)
    maps = pictures.dataset_moments(dataset)
    for name, of_file in pictures.moments(cube).items():
        np.testing.assert_allclose(maps[name], of_file, rtol=1e-5)
