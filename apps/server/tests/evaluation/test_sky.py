"""
Where the light of models is on the sky, of galaxies whose places are
known: x grows to the west, y to the north, and angles go from the north
through the east.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.wcs import WCS

from builders import write_cube


HOST = dict(type='host')

# The first of 101 channels of 1 km/s is at -30 km/s
CHANNELS = dict(
    size=101, step=1, rpix=0, rval=-30, rest='1420.405751768 MHz',
    convention='radio')


@pytest.mark.parametrize('sigma', [1, 3])
def test_a_point_to_the_west(pictures, sigma):
    # A point of 1 Jy, 3 arcsec to the west and 2 to the south, through
    # a beam of any size
    setup = dict(
        driver=HOST,
        galaxies=[dict(redshift=0, components=[
            dict(type='continuum_point', unit='Jy/arcsec2')])],
        observations=[dict(
            type='pixel_brightness', size=[41, 33], rval=[10, -30],
            unit='Jy/beam', instrument=dict(
                psf=dict(type='gauss', sigma=sigma)))],
        params=dict(properties=dict(xpos=3, ypos=-2, flux=1)))
    seen = pictures.evaluated(**setup)
    assert seen.placement.centre == (3, -2)
    # Its peak is there, of 1 Jy/beam: pixels of 1 arcsec, about the
    # middle one
    (image,) = seen.arrays['model', 'brightness']
    y, x = np.unravel_index(np.argmax(image), image.shape)
    assert (x - 20, y - 16) == (3, -2)
    assert image[y, x] == pytest.approx(1, rel=1e-6)
    assert u.Unit(seen.units['model', 'brightness']) == u.Jy / u.beam
    # To the west, the right ascension is smaller
    position = WCS(pictures.header(seen.paths['model', 'brightness'])) \
        .pixel_to_world(x, y)
    assert (position.ra.deg - 10) * np.cos(np.radians(30)) * 3600 \
        == pytest.approx(-3, abs=1e-3)
    assert (position.dec.deg + 30) * 3600 == pytest.approx(-2, abs=1e-3)
    # The sum over the pixels of a beam, and the flux the server gives
    assert image.sum() / (2 * np.pi * sigma ** 2) \
        == pytest.approx(1, rel=1e-3)
    flux, unit = pictures.flux(**setup)
    assert (flux * u.Unit(unit)).to_value(u.Jy) == pytest.approx(1, rel=1e-3)


def test_a_disk_recedes_towards_its_position_angle(pictures):
    # At the position angle 90, its east recedes; to the north and the
    # south of its centre, it does neither
    seen = pictures.evaluated(
        driver=HOST,
        galaxies=[dict(components=[dict(
            type='line_thin_disk', loose=False, tilted=False,
            rnodes=list(range(9)), rptraits=dict(type='exponential'),
            vptraits=dict(type='arctan', direction='tan'),
            dptraits=dict(type='uniform'))])],
        observations=[dict(
            type='pixel_spectra', size=[25, 15], instrument=None,
            spectral=dict(size=41, step=10, convention='relativistic'))],
        params=dict(properties=dict(
            xpos=0, ypos=0, vsys=0, posa=90, incl=60, rpt_a=1, rpt_s=4,
            vpt_rt=0.5, vpt_vt=100, dpt_a=8)))
    cube = seen.paths['model', 'spectra']
    channels = 10 * np.arange(-20, 21)

    def velocity(position_angle, position):
        """The mean velocity of the light at a position of a cut."""
        positions, values = pictures.pv(cube, position_angle)
        light = values[:, list(positions).index(position)]
        return np.sum(channels * light) / np.sum(light)
    # 100 km/s of the arctangent at 3 arcsec, on the line of sight
    receding = 100 * 2 / np.pi * np.arctan(3 / 0.5) * np.sin(np.radians(60))
    assert velocity(90, 3) == pytest.approx(receding, rel=0.01)
    assert velocity(90, -3) == pytest.approx(-receding, rel=0.01)
    assert velocity(270, 3) == pytest.approx(-receding, rel=0.01)
    assert velocity(0, 3) == pytest.approx(0, abs=0.1)
    # The east of the image is where x is lower
    y, x = 7, 12
    east = seen.arrays['model', 'spectra'][:, y, x - 3]
    assert np.sum(channels * east) > 0
    positions, velocities = seen.rotation
    assert np.interp(3, positions, velocities) == pytest.approx(
        receding, rel=0.01)
    assert np.interp(-3, positions, velocities) == pytest.approx(
        -receding, rel=0.01)


def test_the_moments_of_a_model_are_those_of_its_line(pictures):
    # A line of flux 1 at 20 km/s, of the dispersion 8, in one pixel
    seen = pictures.evaluated(
        driver=HOST,
        galaxies=[dict(redshift=0, components=[dict(
            type='line_point', kinematics=dict(type='gauss'),
            unit='Jy/arcsec2 km/s')])],
        observations=[dict(
            type='pixel_moments', size=[5, 3], orders=[0, 1, 2],
            unit='Jy/arcsec2 km/s', instrument=None, spectral=CHANNELS)],
        params=dict(properties=dict(
            xpos=1, ypos=-1, flux=1, vsys=20, disp=8)))
    for item, value, unit in (
            ('moment0', 1, u.Jy / u.arcsec ** 2 * u.km / u.s),
            ('moment1', 20, u.km / u.s), ('moment2', 8, u.km / u.s)):
        (values,) = seen.arrays['model', item]
        assert values.shape == (3, 5)
        assert values[0, 3] == pytest.approx(value, rel=1e-3)
        assert u.Unit(seen.units['model', item]) == unit


def test_a_model_is_in_the_pixels_and_the_frame_of_its_data(pictures, root):
    # Data of 3 x 5 pixels and 7 channels of 10 km/s, about the pixel
    # (1, 2), one pixel masked: the model is brightest where it is put
    values = np.ones((7, 5, 3))
    values[:, 0, 0] = np.nan
    data = write_cube(
        root, 'cube.fits', values, CTYPE3='VRAD', CRVAL3=0.0, CRPIX3=1.0,
        CDELT3=10.0, CUNIT3='km/s', RESTFRQ=1420405751.768,
        SPECSYS='LSRK')
    seen = pictures.evaluated(
        driver=HOST,
        galaxies=[dict(components=[dict(
            type='line_point', kinematics=dict(type='gauss'))])],
        observations=[dict(type='pixel_spectra', instrument=None)],
        datasets=[dict(type='pixel_spectra', data=data, error=1.0)],
        params=dict(properties=dict(
            xpos=1, ypos=-1, flux=1, vsys=50, disp=8)))
    assert {kind: array.shape for (kind, _), array in seen.arrays.items()} \
        == dict.fromkeys(
            ('data', 'error', 'model', 'residual', 'wresidual'), (7, 5, 3))
    model = seen.arrays['model', 'spectra']
    assert np.unravel_index(np.argmax(model), model.shape) == (5, 1, 2)
    np.testing.assert_array_equal(seen.arrays['data', 'spectra'], values)
    np.testing.assert_allclose(
        seen.arrays['residual', 'spectra'], values - model, atol=1e-6)
    header = pictures.header(seen.paths['model', 'spectra'])
    assert (header['CTYPE3'], header['SPECSYS'], header['RESTFRQ']) == (
        'VRAD', 'LSRK', 1420405751.768)
