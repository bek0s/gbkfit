"""The routes of the datasets of projects: checked and drawn."""

import pathlib

import numpy as np
import pytest
from astropy.io import fits

from builders import write_data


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
