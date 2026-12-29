"""The routes that draw PSFs and LSFs."""

import os

import numpy as np
from astropy.io import fits


def test_psfs_and_lsfs_are_drawn_with_their_widths(client, root):
    psf = client.post('/api/v1/views/psf', json=dict(
        project='study', options=dict(type='gauss', sigma=1.0))).json()
    values = np.array(psf['values'])
    assert values.shape[0] == values.shape[1] and values.shape[0] > 100
    assert np.isclose(values.sum(), 1, atol=1e-4)
    assert np.isclose(psf['fwhm'], 2 * np.sqrt(2 * np.log(2)), rtol=1e-6)
    assert psf['axes'][2] is None
    assert np.allclose(psf['axes'][:2], psf['fwhm'], rtol=0.01)
    # Of an elliptical one, its widths along its axes, and its angle
    beam = client.post('/api/v1/views/psf', json=dict(
        project='study', options=dict(
            type='gauss', bmaj=6, bmin=3, bpa=30))).json()
    assert np.allclose(beam['axes'], [6, 3, 30], rtol=0.01)
    # On the pixels of data
    psf = client.post('/api/v1/views/psf', json=dict(
        project='study', options=dict(type='gauss', sigma=1.0),
        step=[0.5, 0.5])).json()
    assert psf['step'] == [0.5, 0.5] and len(psf['values']) < 100
    kms = '10 km/s'
    lsf = client.post('/api/v1/views/lsf', json=dict(
        project='study', options=dict(type='gauss', sigma=kms))).json()
    assert np.isclose(lsf['fwhm'], 10 * 2 * np.sqrt(2 * np.log(2)), rtol=1e-3)
    # A Hanning smoothing, of the channels it is drawn on: of the data
    lsf = client.post('/api/v1/views/lsf', json=dict(
        project='study', options=dict(type='convolution', lsfs=[
            dict(type='gauss', sigma=kms), dict(type='hanning')]),
        step=10)).json()
    assert lsf['step'] == 10
    # A width in Angstrom spans km/s by the rest of a line, given
    angstrom = dict(type='gauss', fwhm='2.5 Angstrom')
    response = client.post('/api/v1/views/lsf', json=dict(
        project='study', options=angstrom))
    assert response.status_code == 422
    assert "its rest" in response.json()['detail']
    lsf = client.post('/api/v1/views/lsf', json=dict(
        project='study', options=angstrom, rest='6562.8 Angstrom')).json()
    assert np.isclose(lsf['fwhm'], 299792.458 * 2.5 / 6562.8, rtol=1e-3)
    response = client.post('/api/v1/views/lsf', json=dict(
        project='study', options=angstrom, rest='6562.8'))
    assert response.status_code == 422
    assert "the rest of a spectral axis" in response.json()['detail']
    assert lsf['unit'] == 'km/s'
    # Or on channels of its own unit, of no rest
    lsf = client.post('/api/v1/views/lsf', json=dict(
        project='study', options=angstrom, unit='Angstrom')).json()
    assert lsf['unit'] == 'Angstrom'
    assert np.isclose(lsf['fwhm'], 2.5, rtol=1e-3)
    lsf = client.post('/api/v1/views/lsf', json=dict(
        project='study', options=dict(type='gauss', fwhm='2 pix'),
        unit='pix')).json()
    assert np.isclose(lsf['fwhm'], 2, rtol=1e-3)
    # In pixels, of the channels of the data, drawn on finer ones
    lsf = client.post('/api/v1/views/lsf', json=dict(
        project='study', options=dict(type='gauss', fwhm='2 pix'),
        channel=20)).json()
    assert lsf['step'] < 20 and np.isclose(lsf['fwhm'], 40, rtol=1e-3)
    hanning = client.post('/api/v1/views/lsf', json=dict(
        project='study', options=dict(type='hanning'), channel=20)).json()
    assert np.isclose(np.sum(hanning['values']), 1, atol=1e-4)
    assert hanning['fwhm'] is None
    for request, message in [
            (dict(unit='pix', channel=2), "of width 1"),
            (dict(unit='Angstrom', rest='6562.8 Angstrom'), "axis of velocities"),
            (dict(unit='Hz'), "spans no length")]:
        response = client.post('/api/v1/views/lsf', json=dict(
            project='study', options=angstrom) | request)
        assert response.status_code == 422
        assert message in response.json()['detail'], response.json()
    # Of an image of the project, relative to it
    os.makedirs(os.path.join(root, 'study/data'), exist_ok=True)
    y, x = np.mgrid[-10:11, -10:11]
    fits.writeto(os.path.join(root, 'study/data/psf.fits'),
                 np.exp(-(x * x + y * y) / 8.0))
    image = client.post('/api/v1/views/psf', json=dict(
        project='study', options=dict(
            type='image', file='data/psf.fits', step=[0.2, 0.2]))).json()
    assert np.isclose(np.array(image['values']).sum(), 1, atol=1e-4)
    for options, message in [
            (dict(type='gauss'), 'sigma'),
            (dict(type='gauss', sigma=-1), 'sigma'),
            (dict(type='image', file='../../x.fits'), 'out of the workspace')]:
        response = client.post('/api/v1/views/psf', json=dict(
            project='study', options=options))
        assert response.status_code == 422
        assert message in response.json()['detail'], response.json()
    response = client.post('/api/v1/views/lsf', json=dict(
        project='study', options=dict(
            type='gauss', sigma='10 km/s'),
        step=0.001))
    assert response.status_code == 422
    assert "channels of 0.001 km/s" in response.json()['detail']
