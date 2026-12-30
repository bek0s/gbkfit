"""
A line with a known flux, velocity and dispersion, in cubes whose
spectral axes are written in different ways.
"""

import astropy.units as u
import numpy as np
import pytest

from builders import write_cube


LIGHT = 299792.458
HI = 1420405751.768
H_ALPHA = 6564.61e-10

# The velocities of the channels (km/s). The line is not in the middle,
# because a line in the middle would hide a reversed axis.
VELOCITIES = np.arange(-40.0, 71.0)

# Different ways to write the same channels, from the first to the last
AXES = dict(
    radio=dict(
        CTYPE3='VRAD', CRVAL3=-40e3, CDELT3=1e3, CUNIT3='m/s', RESTFRQ=HI),
    optical=dict(
        CTYPE3='VOPT', CRVAL3=-40.0, CDELT3=1.0, CUNIT3='km/s',
        RESTWAV=H_ALPHA),
    frequency=dict(
        CTYPE3='FREQ', CRVAL3=HI * (1 + 40 / LIGHT), CDELT3=-HI / LIGHT,
        CUNIT3='Hz', RESTFRQ=HI),
    wavelength=dict(
        CTYPE3='WAVE', CRVAL3=H_ALPHA * (1 - 40 / LIGHT),
        CDELT3=H_ALPHA / LIGHT, CUNIT3='m', RESTWAV=H_ALPHA))


def line_at(velocity):
    """
    Return the spectrum of the line at a velocity (km/s): a Gaussian
    with a flux of 1 and a dispersion of 8 km/s.
    """
    distance = (VELOCITIES - velocity) / 8
    return np.exp(-0.5 * distance ** 2) / (8 * np.sqrt(2 * np.pi))


@pytest.fixture(params=AXES)
def axis(request):
    """
    The cards of the spectral axis, with the reference in the first
    pixel.
    """
    return dict(CRPIX3=1.0) | AXES[request.param]


@pytest.fixture(params=['forwards', 'backwards'])
def line_cube(request, root, axis):
    """
    A cube of the line with 5 x 3 pixels. The flux is 1 + x and the
    velocity is 20 + y km/s, so that no two axes can be confused.
    """
    values = np.stack([
        np.outer(line_at(20 + y), 1 + np.arange(5)) for y in range(3)],
        axis=1)
    if request.param == 'backwards':
        axis |= dict(
            CRVAL3=axis['CRVAL3'] + 110 * axis['CDELT3'],
            CDELT3=-axis['CDELT3'])
        values = values[::-1]
    return write_cube(root, 'line.fits', values, **axis)


def test_the_moments_of_a_line_are_its_own(pictures, line_cube):
    y, x = np.mgrid[:3, :5]
    maps = pictures.moments(line_cube)
    np.testing.assert_allclose(maps['moment0'], 1 + x, rtol=1e-5)
    np.testing.assert_allclose(maps['moment1'], 20 + y, rtol=1e-5)
    np.testing.assert_allclose(maps['moment2'], 8, rtol=1e-5)


def test_a_line_is_seen_at_its_velocity(pictures, line_cube):
    spectrum = pictures.spectrum(line_cube, pixel=(0, 0))
    assert u.Unit(spectrum.unit) == u.km / u.s
    order = np.argsort(spectrum.spectral)
    np.testing.assert_allclose(
        spectrum.spectral[order], VELOCITIES, atol=1e-6)
    np.testing.assert_allclose(
        spectrum.values[order], line_at(20), rtol=1e-6)
