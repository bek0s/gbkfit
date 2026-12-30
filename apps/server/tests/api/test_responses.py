"""
The routes that describe and draw PSFs and LSFs, and those that check
noises and fitters.
"""

import os

import numpy as np
import pytest
from astropy.io import fits

from answers import described, read_arrays, rendered


def drawn_psf(client, options, **more):
    """Return the header and the values of a drawn PSF."""
    header, arrays = read_arrays(rendered(client, 'psf', options, **more))
    return header, arrays['values']


def drawn_lsf(client, options, **more):
    """Return a drawn LSF."""
    response = rendered(client, 'lsf', options, **more)
    assert response.status_code == 200, response.text
    return response.json()


def test_a_psf_is_drawn_with_its_widths(client, root):
    header, values = drawn_psf(client, dict(type='gauss', sigma=1.0))
    assert values.shape[0] == values.shape[1] and values.shape[0] > 100
    assert values.sum() == pytest.approx(1, abs=1e-4)
    fwhm = 2 * np.sqrt(2 * np.log(2))
    assert header['fwhm'] == pytest.approx(fwhm)
    assert header['width'] == dict(
        fwhm_major=pytest.approx(fwhm), fwhm_minor=pytest.approx(fwhm),
        position_angle=None)
    # The PSF is drawn on the pixels of data
    header, values = drawn_psf(
        client, dict(type='gauss', sigma=1.0), pixel_scale=[0.5, 0.5])
    assert header['pixel_scale'] == [0.5, 0.5] and len(values) < 100
    # The path of the image is relative to the project
    os.makedirs(os.path.join(root, 'study/data'), exist_ok=True)
    y, x = np.mgrid[-10:11, -10:11]
    fits.writeto(os.path.join(root, 'study/data/psf.fits'),
                 np.exp(-(x * x + y * y) / 8.0))
    _, values = drawn_psf(client, dict(
        type='image', file='data/psf.fits', step=[0.2, 0.2]))
    assert values.sum() == pytest.approx(1, abs=1e-4)


@pytest.mark.parametrize('options, message', [
    (dict(type='gauss'), 'sigma'),
    (dict(type='gauss', sigma=-1), 'sigma'),
    (dict(type='image', file='../../x.fits'), 'No such file'),
    (dict(type='gauss', sigma=dict(
        points=dict(value=[1, 2], unit='GHz'), values=[2, 1])),
     'varies along the spectral axis: such a one cannot be drawn')])
def test_what_is_no_psf_is_not_drawn(client, options, message):
    response = rendered(client, 'psf', options)
    assert response.status_code == 422
    assert message in response.json()['detail']


def test_an_lsf_is_drawn_with_its_width(client):
    kms = '10 km/s'
    lsf = drawn_lsf(client, dict(type='gauss', sigma=kms))
    assert lsf['unit'] == 'km s-1'
    assert lsf['fwhm'] == pytest.approx(
        10 * 2 * np.sqrt(2 * np.log(2)), rel=1e-3)
    # The width of a Hanning smoothing depends on the channels of the
    # data
    lsf = drawn_lsf(client, dict(type='convolution', lsfs=[
        dict(type='gauss', sigma=kms), dict(type='hanning')]),
        channel_width=10)
    assert lsf['channel_width'] == 10
    # The rest wavelength converts a width in Angstrom to km/s
    angstrom = dict(type='gauss', fwhm='2.5 Angstrom')
    lsf = drawn_lsf(client, angstrom, rest='6562.8 Angstrom')
    assert lsf['fwhm'] == pytest.approx(299792.458 * 2.5 / 6562.8, rel=1e-3)
    # Channels in the unit of the width need no rest wavelength
    lsf = drawn_lsf(client, angstrom, unit='Angstrom')
    assert lsf['unit'] == 'Angstrom'
    assert lsf['fwhm'] == pytest.approx(2.5, rel=1e-3)
    pixels = dict(type='gauss', fwhm='2 pix')
    assert drawn_lsf(client, pixels, unit='pix')['fwhm'] \
        == pytest.approx(2, rel=1e-3)
    # A width in pixels refers to the channels of the data. The LSF is
    # drawn on finer channels.
    lsf = drawn_lsf(client, pixels, data_channel_width=20)
    assert lsf['channel_width'] < 20
    assert lsf['fwhm'] == pytest.approx(40, rel=1e-3)
    lsf = drawn_lsf(client, dict(type='hanning'), data_channel_width=20)
    assert np.sum(lsf['values']) == pytest.approx(1, abs=1e-4)
    assert lsf['fwhm'] is None


@pytest.mark.parametrize('channels, message', [
    (dict(), "its rest"),
    (dict(rest='6562.8'), "the rest of a spectral axis"),
    (dict(unit='pix', data_channel_width=2), "of width 1"),
    (dict(unit='Angstrom', rest='6562.8 Angstrom'), "axis of velocities"),
    (dict(unit='Hz'), "spans no length"),
    (dict(rest='6562.8 Angstrom', channel_width=0.001),
     "channels of 0.001 km/s")])
def test_an_lsf_is_not_drawn_on_channels_that_do_not_go_with_it(
        client, channels, message):
    response = rendered(
        client, 'lsf', dict(type='gauss', fwhm='2.5 Angstrom'), **channels)
    assert response.status_code == 422
    assert message in response.json()['detail']


@pytest.mark.parametrize('options, major, minor, angle, precision', [
    # The options give the widths
    (dict(type='gauss', bmaj=85.8, bmin=60.83, bpa=5.74),
     85.8, 60.83, 5.74, 1e-9),
    (dict(type='moffat', fwhm=3, beta=2.5, ratio=0.6, posa=200),
     3, 1.8, 20, 1e-9),
    # The widths are measured, because the options do not give them. The
    # variances of two convolved Gaussians add up.
    (dict(type='convolution', psfs=[
        dict(type='gauss', bmaj=4, bmin=3, bpa=20), dict(type='gauss', fwhm=3)
     ]), 5, 18 ** 0.5, 20, 0.05)])
def test_the_widths_of_a_psf_are_those_along_its_axes(
        client, options, major, minor, angle, precision):
    assert described(client, 'psf', options)['width'] == dict(
        fwhm_major=pytest.approx(major, rel=precision),
        fwhm_minor=pytest.approx(minor, rel=precision),
        position_angle=pytest.approx(angle, rel=precision))


def test_a_psf_is_described(client):
    info = described(client, 'psf', dict(type='gauss', sigma=1.5))
    assert info['problems'] == [] and info['width_problem'] is None
    assert info['width']['fwhm_major'] == pytest.approx(3.5322, abs=1e-4)
    # A PSF with an error has no width
    info = described(client, 'psf', dict(type='gauss', sigma=-2))
    [problem] = info['problems']
    assert (problem['severity'], problem['path']) == ('error', ['sigma'])
    assert problem['message'].startswith('must be greater than 0')
    assert info['width'] is None and info['width_problem'] is None


def test_an_lsf_is_described(client):
    # `units` tells what an LSF needs to be drawn: a rest wavelength for
    # a width in Angstrom, the width of the channels for a Hanning
    # smoothing. The width is given for velocities. If it cannot be
    # known, the reason is given. An LSF with an error has neither.
    info = described(client, 'lsf', dict(type='gauss', fwhm='15 km/s'))
    assert info['units'] == [dict(unit='km s-1', kind='velocity')]
    assert info['fwhm'] == dict(
        value=pytest.approx(15, rel=1e-3), unit='km s-1')
    info = described(client, 'lsf', dict(type='convolution', lsfs=[
        dict(type='gauss', fwhm='2 Angstrom'), dict(type='hanning')]))
    assert info['units'] == [
        dict(unit='Angstrom', kind='wavelength'),
        dict(unit='pix', kind='pixels')]
    assert info['fwhm'] is None and "its rest" in info['fwhm_problem']
    info = described(client, 'lsf', dict(type='gauss', sigma='2 arcsec'))
    assert info['units'] is info['fwhm_problem'] is None
    assert info['problems'][0]['severity'] == 'error'


def test_a_noise_and_a_fitter_are_checked(client):
    noise = dict(type='gauss', rms=0.01)
    assert described(client, 'noise', noise) == dict(problems=[])
    [problem] = described(client, 'noise', noise | dict(rms=-1))['problems']
    assert problem['path'] == ['rms']
    fitter = dict(type='scipy.least_squares')
    assert described(client, 'fitter', fitter) == dict(problems=[])
    [problem] = described(
        client, 'fitter', fitter | dict(nonsense=1))['problems']
    assert 'nonsense' in problem['message']
