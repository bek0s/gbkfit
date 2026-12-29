"""
The routes of the views of cubes: their channels, spectra, moment maps
and profiles.
"""

import pathlib

import numpy as np
import pytest
from astropy.io import fits

from gbkfit_server.processes import frames

from builders import write_data


def test_cubes_are_viewed_by_channel_spectrum_and_moments(client, root):
    # A line of flux 1 at 20 km/s in the spectra of a cube of 5 channels
    # of 10 km/s (from 0), with an axis of Stokes
    values = np.zeros((1, 5, 3, 4), np.float32)
    values[0, 2] = 1
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CRVAL1=10, CDELT1=-1 / 3600, CUNIT1='deg',
        CTYPE2='DEC--TAN', CRVAL2=-30, CDELT2=1 / 3600, CUNIT2='deg',
        CTYPE3='VRAD', CRVAL3=0, CDELT3=10000, CRPIX3=1, CUNIT3='m/s',
        CTYPE4='STOKES', CRVAL4=1, CDELT4=1, CRPIX4=1))
    fits.writeto(pathlib.Path(root, 'study/data/cube.fits'), values, header)
    path, query = 'study/data/cube.fits', dict(hdu=0)
    header, data = frames.decode(client.get(
        f'/api/v1/views/channel/{path}', params=query | dict(channel=2)
    ).content)
    (channel,) = frames.arrays(header, data)
    assert channel.shape == (3, 4) and np.all(channel == 1)
    assert (header['nchannels'], header['spectral'], header['unit']) == (
        5, 20, 'km/s')
    assert header['extent'] == [0, 1]
    spectrum = client.get(
        f'/api/v1/views/spectrum/{path}', params=query | dict(x=1, y=2)
    ).json()
    assert spectrum['values'] == [0, 0, 1, 0, 0]
    assert spectrum['spectral'] == pytest.approx([0, 10, 20, 30, 40])
    assert spectrum['unit'] == 'km/s'
    # The total spectrum: of the 12 pixels, or of a region of 2 x 2
    assert client.get(
        f'/api/v1/views/spectrum/{path}', params=query
    ).json()['values'] == [0, 0, 12, 0, 0]
    assert client.get(
        f'/api/v1/views/spectrum/{path}',
        params=query | dict(x0=1, x1=2, y0=0, y1=1)
    ).json()['values'] == [0, 0, 4, 0, 0]
    assert client.get(
        f'/api/v1/views/spectrum/{path}',
        params=query | dict(x0=1, x1=9, y0=0, y1=1)
    ).status_code == 400
    # Of errors, the error of the sum: of 12 of 1, 3.5, not 12
    for kind, error in dict(
            sigma=12 ** 0.5, variance=12, inverse_variance=1 / 12).items():
        assert client.get(
            f'/api/v1/views/spectrum/{path}', params=query | dict(errors=kind)
        ).json()['values'] == [None, None, pytest.approx(error), None, None]
    header, data = frames.decode(client.get(
        f'/api/v1/views/moments/{path}', params=query | dict(snr=0)).content)
    assert [a['name'] for a in header['arrays']] == [
        'flux', 'velocity', 'dispersion', 'skewness', 'kurtosis']
    flux, velocity, dispersion, *_ = frames.arrays(header, data)
    np.testing.assert_allclose(flux, 10)
    np.testing.assert_allclose(velocity, 20)
    np.testing.assert_allclose(dispersion, 0, atol=1e-6)
    # Of a Gauss-Hermite series, h3 and h4 alone
    header, data = frames.decode(client.get(
        f'/api/v1/views/moments/{path}',
        params=query | dict(snr=0, method='gauss_hermite')).content)
    assert [a['name'] for a in header['arrays']] == ['h3', 'h4']
    assert all(a.shape == flux.shape for a in frames.arrays(header, data))
    assert client.get(
        f'/api/v1/views/channel/{path}', params=query | dict(channel=5)
    ).status_code == 400


def test_every_view_of_a_cube_reads_its_spectral_axis_as_given(
        client, root):
    # A line in the second channel of a cube of frequencies that rise
    # along the file: seen in GHz as they are; of a rest, in velocities,
    # its channels reversed to increase (as a dataset of it has them),
    # in every view alike
    rest = 1420.405752e6
    values = np.zeros((5, 3, 4), np.float32)
    values[1] = 1
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600, CTYPE3='FREQ', CRVAL3=rest, CRPIX3=3, CDELT3=1e5,
        CUNIT3='Hz'))
    fits.writeto(pathlib.Path(root, 'study/data/hi.fits'), values, header)
    views = '/api/v1/views/{}/study/data/hi.fits'
    spectrum = client.get(
        views.format('spectrum'), params=dict(hdu=0)).json()
    assert spectrum['unit'] == 'GHz'
    assert spectrum['values'] == [0, 12, 0, 0, 0]
    reading = dict(hdu=0, spectral_rest='1420.405752 MHz')
    spectrum = client.get(views.format('spectrum'), params=reading).json()
    width = 299792.458 * 1e5 / rest
    assert spectrum['unit'] == 'km/s'
    assert spectrum['values'] == [0, 0, 0, 12, 0]
    assert spectrum['spectral'] == pytest.approx(width * np.arange(-2, 3))
    header, data = frames.decode(client.get(
        views.format('channel'), params=reading | dict(channel=3)).content)
    (channel,) = frames.arrays(header, data)
    assert np.all(channel == 1)
    assert header['spectral'] == pytest.approx(width)
    header, data = frames.decode(client.get(
        views.format('moments'), params=reading | dict(snr=0)).content)
    np.testing.assert_allclose(frames.arrays(header, data)[1], width)
    # Logarithmic wavelengths: with a rest, log velocities
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600, CTYPE3='WAVE-LOG', CRVAL3=6564.61e-10, CRPIX3=3,
        CDELT3=1.5e-10, CUNIT3='m'))
    fits.writeto(pathlib.Path(root, 'study/data/log.fits'), values, header)
    views = '/api/v1/views/{}/study/data/log.fits'
    spectrum = client.get(
        views.format('spectrum'), params=dict(hdu=0)).json()
    assert spectrum['unit'] == 'micron'
    spectrum = client.get(views.format('spectrum'), params=dict(
        hdu=0, spectral_rest='6564.61 Angstrom')).json()
    assert spectrum['unit'] == 'km/s'
    assert spectrum['spectral'] == pytest.approx(
        299792.458 * 1.5 / 6564.61 * np.arange(-2, 3))
    # Velocities in km/s in a header without a unit: in m/s (SI) as FITS
    # reads them, or in the unit given
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600, CTYPE3='VRAD', CRVAL3=0, CRPIX3=1, CDELT3=10))
    fits.writeto(pathlib.Path(root, 'study/data/kms.fits'), values, header)
    path = '/api/v1/views/spectrum/study/data/kms.fits'
    assert client.get(path, params=dict(hdu=0)).json()['spectral'] == \
        pytest.approx([0, 0.01, 0.02, 0.03, 0.04])
    assert client.get(
        path, params=dict(hdu=0, spectral_unit='km/s')
    ).json()['spectral'] == pytest.approx([0, 10, 20, 30, 40])
    response = client.get(path, params=dict(hdu=0, spectral_unit='Jy'))
    assert response.status_code == 400 and 'Jy' in response.text
    response = client.get(
        path, params=dict(hdu=0, spectral_unit='Angstrom'))
    assert response.status_code == 400
    assert response.json()['detail'] == "CUNIT3 'Angstrom' not of VRAD"
    # A cube without CTYPE3: described as one whose type must be given;
    # seen in channels alone until it is, then as of the type and unit
    # given
    del header['CTYPE3']
    fits.writeto(pathlib.Path(root, 'study/data/untyped.fits'), values, header)
    (array,) = client.get(
        '/api/v1/describe/study/data/untyped.fits').json()
    assert array['problems'][0] == dict(
        severity='error', path=['spectral', 'kind'], message='CTYPE3 missing')
    path = '/api/v1/views/spectrum/study/data/untyped.fits'
    assert client.get(path, params=dict(hdu=0)).json()['spectral'] is None
    assert client.get(path, params=dict(
        hdu=0, spectral_kind='radio_velocity', spectral_unit='km/s'
    )).json()['spectral'] == pytest.approx([0, 10, 20, 30, 40])


def test_a_map_is_viewed_as_a_cube_of_one_channel(client, root):
    # A moment map, with an axis of length 1, as other codes write
    # them
    values = np.arange(12, dtype=np.float32).reshape(1, 3, 4)
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600, CTYPE3='VRAD', CDELT3=1000, CUNIT3='m/s'))
    fits.writeto(pathlib.Path(root, 'study/data/mom1.fits'), values, header)
    header, data = frames.decode(client.get(
        '/api/v1/views/channel/study/data/mom1.fits',
        params=dict(hdu=0, channel=0)).content)
    (plane,) = frames.arrays(header, data)
    np.testing.assert_array_equal(plane, values[0])
    assert (header['nchannels'], header['spectral']) == (1, None)
    assert header['extent'] == [0, 11]


def test_the_moments_of_a_cube_are_of_the_mask_of_its_signal(client, root):
    # Noise of 1, and a line of 20 at 50 km/s in the spectra of a block
    # of 4 x 4 pixels, in 11 channels of 10 km/s (from 0)
    values = np.random.default_rng(1).normal(0, 1, (11, 12, 12))
    values[4:7, 4:8, 4:8] += 20
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600, CTYPE3='VRAD', CRVAL3=0, CDELT3=10000, CRPIX3=1,
        CUNIT3='m/s'))
    fits.writeto(
        pathlib.Path(root, 'study/data/line.fits'),
        values.astype(np.float32), header)
    header, data = frames.decode(client.get(
        '/api/v1/views/moments/study/data/line.fits',
        params=dict(hdu=0, snr=5)).content)
    flux, velocity, *_ = frames.arrays(header, data)
    # The moments of the block, of its line alone; none elsewhere
    block = np.zeros((12, 12), bool)
    block[4:8, 4:8] = True
    assert np.isfinite(flux[block]).all() and np.isnan(flux[~block]).all()
    np.testing.assert_allclose(flux[block], 600, rtol=0.05)
    np.testing.assert_allclose(velocity[block], 50, atol=1)


def test_a_model_is_measured_alike_and_profiled_with_its_data(client, root):
    # Data: noise of 1, and a line of 20 at 50 km/s in the spectra of a
    # block of 4 x 4 pixels, in 11 channels of 10 km/s (from 0); a
    # model: the line alone, and light off the block where the data have
    # none; errors of 1
    values = np.random.default_rng(3).normal(0, 1, (11, 12, 12))
    values[4:7, 4:8, 4:8] += 20
    model = np.zeros((11, 12, 12))
    model[4:7, 4:8, 4:8] = 20
    model[5, 0, 0] = 7
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600, CTYPE3='VRAD', CRVAL3=0, CDELT3=10000, CRPIX3=1,
        CUNIT3='m/s'))
    for name, cube in dict(
            line=values, model=model, error=np.ones_like(model)).items():
        fits.writeto(
            pathlib.Path(root, f'study/data/{name}.fits'),
            cube.astype(np.float32), header)
    data, model_path, error = (
        f'study/data/{name}.fits' for name in ('line', 'model', 'error'))
    # The moments of the model in the pixels of the signal of the data:
    # none off the block, its light there left out
    header, arrays = frames.decode(client.get(
        f'/api/v1/views/moments/{model_path}',
        params=dict(hdu=0, snr=5, data=data)).content)
    flux, *_ = frames.arrays(header, arrays)
    assert np.isnan(flux[0, 0]) and np.isfinite(flux[4:8, 4:8]).all()
    # The noise of errors 10 times larger: no signal
    fits.writeto(
        pathlib.Path(root, 'study/data/large.fits'),
        np.full((11, 12, 12), 10, np.float32), fits.getheader(
            pathlib.Path(root, 'study/data/error.fits')))
    head, arrays = frames.decode(client.get(
        f'/api/v1/views/moments/{data}',
        params=dict(hdu=0, snr=5, error='study/data/large.fits')).content)
    assert np.isnan(frames.arrays(head, arrays)[0]).all()
    # The profiles over the 16 pixels of the block, the error of 16
    # values of 1 in each channel
    profiles = client.get('/api/v1/views/profiles', params=dict(
        data=data, model=model_path, error=error, snr=5)).json()
    assert profiles['npixels'] == 16
    assert profiles['model'] == pytest.approx(
        [0, 0, 0, 0, 320, 320, 320, 0, 0, 0, 0])
    assert profiles['error'] == pytest.approx([4] * 11)
    assert profiles['spectral'] == pytest.approx(list(range(0, 110, 10)))
    # Of cubes of other shapes, none
    write_data(root)
    assert client.get('/api/v1/views/profiles', params=dict(
        data=data, model='study/data/map.fits')).status_code == 400


@pytest.mark.parametrize('ctype, cdelt, rest', [
    ('AWAV', 1.0, '6562.8 Angstrom'), ('AWAV', -1.0, '6562.8 Angstrom'),
    ('FREQ', 1e5, '1420.405752 MHz'), ('FREQ', -1e5, '1420.405752 MHz')])
def test_the_moments_of_a_cube_of_wavelengths_are_of_a_rest(
        client, root, ctype, cdelt, rest):
    # A line in one channel of a cube of wavelengths or frequencies
    # about its rest, increasing or decreasing: its velocity, of the
    # rest (as a dataset of it reads it), wherever its channels go
    unit = 'Angstrom' if ctype == 'AWAV' else 'Hz'
    centre = 6562.8 if ctype == 'AWAV' else 1420.405752e6
    values = np.zeros((9, 3, 3), np.float32)
    values[6] = 1
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600, CTYPE3=ctype, CRVAL3=centre, CDELT3=cdelt,
        CRPIX3=5, CUNIT3=unit))
    fits.writeto(pathlib.Path(root, 'study/data/waves.fits'), values, header)
    path = '/api/v1/views/moments/study/data/waves.fits'
    response = client.get(path, params=dict(hdu=0, snr=0))
    assert response.status_code == 400
    assert "rest of a line" in response.json()['detail']
    header, data = frames.decode(client.get(
        path, params=dict(hdu=0, snr=0, spectral_rest=rest)).content)
    velocity = frames.arrays(header, data)[1]
    # Channel 6 is 2 channels from the rest: of a wavelength 2 Angstrom
    # above, of a frequency 2e5 Hz above, as the step goes
    light = 299792.458
    expected = light * 2 * cdelt / centre if ctype == 'AWAV' \
        else -light * 2 * cdelt / centre
    np.testing.assert_allclose(velocity, expected, rtol=1e-3)
