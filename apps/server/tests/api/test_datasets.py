"""The routes of the datasets of projects: checked and drawn."""

import pathlib
import time

import numpy as np
import pytest
from astropy.io import fits

from gbkfit_server.processes import frames

from builders import SKY_REFERENCES, write_data


def test_a_dataset_is_drawn_small(client, root):
    # An image of 6 x 5 pixels of ones: drawn whole within 8 pixels,
    # and in 3 x 3 within 4, each pixel the mean of those it covers
    write_data(root)
    picture = client.post('/api/v1/datasets/picture', json=dict(
        project='study', dataset='map', size=8)).json()
    assert (picture['width'], picture['height']) == (6, 5)
    assert picture['kind'] == 'light' and set(picture['values']) == {1}
    small = client.post('/api/v1/datasets/picture', json=dict(
        project='study', dataset='map', size=4)).json()
    assert (small['width'], small['height']) == (3, 3)
    assert small['pixel_ratio'] == pytest.approx(1)
    # Of pixels of 2 x 1 arcsec, which it says to keep their shape
    wide = client.post('/api/v1/datasets/picture', json=dict(
        project='study', dataset=dict(
            type='pixel_brightness', data='data/map.fits', step=[2, 1])
    )).json()
    assert wide['pixel_ratio'] == pytest.approx(0.5)
    assert client.post('/api/v1/datasets/picture', json=dict(
        project='study', dataset='nothing')).status_code == 422


def test_the_files_of_a_dataset_are_checked_together(client, root):
    # From their headers: errors of another shape than their data, at
    # the option of their file; files relative to the project
    for name, shape in dict(data=(4, 5), error=(5, 6)).items():
        fits.writeto(
            pathlib.Path(root, f'study/data/{name}.fits'),
            np.ones(shape, np.float32))
    dataset = dict(
        type='pixel_brightness', data='data/data.fits',
        error='data/error.fits', error_kind='sigma')
    response = client.post(
        '/api/v1/datasets/check', json=dict(project='study', dataset=dataset))
    assert [p for p in response.json() if p['severity'] == 'error'] == [dict(
        severity='error', path=['error'],
        message='errors 6×5 · must match the data, 5×4')]
    # None out of the workspace
    dataset['error'] = '../../outside.fits'
    response = client.post(
        '/api/v1/datasets/check', json=dict(project='study', dataset=dataset))
    assert response.status_code == 422


def test_the_values_of_a_dataset_are_checked(client, root):
    # A continuum, the same in every channel, on a part of the field
    cube = np.random.default_rng(1).normal(0, 0.1, (40, 20, 20))
    cube[:, 5:15, 5:15] += 1
    fits.writeto(
        pathlib.Path(root, 'study/data/cube.fits'), cube.astype(np.float32))
    dataset = dict(type='pixel_spectra', data='data/cube.fits')
    response = client.post(
        '/api/v1/datasets/check-values',
        json=dict(project='study', dataset=dataset))
    assert response.json() == [dict(
        severity='warning', path=['data'],
        message='light at both ends of the spectra · subtract their '
        'continuum')]


def moments_of_dataset(client, dataset, **options):
    """Return the quick moment maps of a dataset, and their header."""
    response = client.post('/api/v1/datasets/moments', json=dict(
        project='study', dataset=dataset) | options)
    assert response.status_code == 200, response.text
    header, data = frames.decode(response.content)
    names = [array['name'] for array in header['arrays']]
    return dict(zip(
        names, frames.arrays(header, data), strict=True)), header


def test_the_moments_of_a_dataset_are_of_its_mask_errors_and_channels(
        client, root):
    # Noise of 1; an artefact of 30 at 10 km/s in a block of pixels; and
    # a galaxy of 2, too faint for seeds of 5, in another, that turns
    # about 50 km/s: from 30 to 70 km/s
    values = np.random.default_rng(1).normal(0, 1, (11, 12, 12))
    artefact, galaxy = np.zeros((2, 12, 12), bool)
    artefact[1:4, 1:4] = galaxy[6:11, 6:11] = True
    values[0:3, artefact] += 30
    mask = np.zeros(values.shape)
    for x in range(6, 11):
        mask[x - 4:x - 1, 6:11, x] = 1
    values += 2 * mask
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600, CTYPE3='VRAD', CRVAL3=0, CDELT3=10000, CRPIX3=1,
        CUNIT3='m/s') | SKY_REFERENCES)
    cut = np.where(values > 10, values, np.nan)
    for name, cube in dict(cube=values, mask=mask, cut=cut).items():
        fits.writeto(
            pathlib.Path(root, f'study/data/{name}.fits'),
            cube.astype(np.float32), header)
    cube = dict(type='pixel_spectra', data='data/cube.fits', error=1)
    # The signal is the artefact; that of the mask of the light, the
    # galaxy, whatever its signal-to-noise ratio
    maps, header = moments_of_dataset(client, cube)
    assert not header['is_signal_alone']
    np.testing.assert_array_equal(np.isfinite(maps['flux']), artefact)
    maps, header = moments_of_dataset(
        client, cube | dict(mask='data/mask.fits'))
    assert header['is_signal_alone']
    np.testing.assert_array_equal(np.isfinite(maps['flux']), galaxy)
    assert np.nanmedian(maps['velocity']) == pytest.approx(50, abs=3)
    # The noise is that of its errors: of 10, nothing is above 5
    maps, _ = moments_of_dataset(client, cube | dict(error=10))
    assert np.isnan(maps['flux']).all()
    # Of values cut to the brightest, none is negative to measure the
    # noise from: those kept are the signal
    maps, header = moments_of_dataset(
        client, dict(type='pixel_spectra', data='data/cut.fits'))
    assert header['is_signal_alone']
    np.testing.assert_array_equal(np.isfinite(maps['flux']), artefact)
    # Of the channels chosen, without those of the artefact
    maps, _ = moments_of_dataset(client, cube, snr=0, channels=[4, 6])
    assert np.nanmedian(maps['velocity'][galaxy]) == pytest.approx(50, abs=3)
    assert client.post('/api/v1/datasets/moments', json=dict(
        project='study', dataset=cube, channels=[4, 11])).status_code == 422


def test_a_map_of_a_dataset_is_without_the_values_a_fit_leaves_out(
        client, root):
    # Masked, or of an error of 0
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600) | SKY_REFERENCES)
    mask, error = np.ones((2, 3, 4))
    mask[0, 1] = error[2, 3] = 0
    for name, values in dict(
            v=np.zeros((3, 4)), vmask=mask, verror=error).items():
        fits.writeto(
            pathlib.Path(root, f'study/data/{name}.fits'),
            values.astype(np.float32), header)
    request = dict(project='study', dataset=dict(
        type='pixel_moments', moment1=dict(
            data='data/v.fits', mask='data/vmask.fits',
            error='data/verror.fits', unit='m/s')))
    header, data = frames.decode(client.post(
        '/api/v1/datasets/map', json=request | dict(item='moment1')).content)
    [velocity] = frames.arrays(header, data)
    left_out = np.zeros((3, 4), bool)
    left_out[0, 1] = left_out[2, 3] = True
    np.testing.assert_array_equal(np.isnan(velocity), left_out)
    # In the unit the fit has them in, not in that of their file
    assert header['unit'] == 'km s-1'
    assert client.post(
        '/api/v1/datasets/map',
        json=request | dict(item='moment0')).status_code == 422


def test_the_files_of_moment_maps_are_lists(client):
    job = client.post('/api/v1/jobs', json=dict(
        task='prep_pixel_moments', options=dict(
            file_d='study/data/mom0.fits', output_dir='study/data'))).json()
    for _ in range(100):
        job = client.get(f"/api/v1/jobs/{job['id']}").json()
        if job['state'] not in ('queued', 'running'):
            break
        time.sleep(0.1)
    assert job['state'] == 'failed'
    assert job['output'].startswith('file_d: must be of type Sequence')


def test_a_project_gives_the_datasets_of_its_observations(client, root):
    write_data(root)
    setup = pathlib.Path(root, 'study/setups/pair.yaml')
    setup.write_text(
        'galaxies: disk\n'
        'observations: [image, {name: b, use: image}, image]\n'
        'datasets: [null, map, {type: pixel_brightness}]\n',
        encoding='utf-8')
    assert client.get('/api/v1/projects/study').json()['pairs'] == [
        dict(setup='pair', observation='image', dataset='map')]


def test_a_dataset_gives_an_observation_its_sampling_and_beam(client, root):
    write_data(root)
    given = client.post('/api/v1/observations/of-dataset', json=dict(
        project='study', type='pixel_brightness', dataset='map')).json()
    assert given['sampling']['size'] == [6, 5]
    assert given['sampling']['step'] == pytest.approx([1, 1])
    assert given['psf'] is None and 'no beam' in given['psf_note']
    # The kind of observations of such data, by default
    assert given == client.post('/api/v1/observations/of-dataset', json=dict(
        project='study', dataset='map')).json()
    assert given['type'] == 'pixel_brightness'
    # A beam in the header: the Gaussian of it
    with fits.open(pathlib.Path(root, 'study/data/map.fits'), 'update') \
            as hdus:
        hdus[0].header.update(BMAJ=3 / 3600, BMIN=2 / 3600, BPA=20)
    given = client.post('/api/v1/observations/of-dataset', json=dict(
        project='study', type='pixel_brightness', dataset='map')).json()
    assert given['psf'] == dict(
        type='gauss', bmaj=pytest.approx(3), bmin=pytest.approx(2),
        bpa=pytest.approx(20))
    # Data of another kind, or none, are refused
    for type_, dataset in (('pixel_spectra', 'map'), (
            'pixel_brightness', 'nosuch')):
        response = client.post('/api/v1/observations/of-dataset', json=dict(
            project='study', type=type_, dataset=dataset))
        assert response.status_code in (404, 422)
