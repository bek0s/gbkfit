"""
The routes that evaluate a setup: as its observations see it, and the
parts of its model.
"""

import io
import pathlib
import time

import numpy as np
import pytest
from astropy.io import fits

from gbkfit.config import FORMAT_VERSION

from builders import write_data, write_pair


def test_a_setup_is_observed_with_the_notes_of_its_evaluation(
        client, root, setup):
    # The warnings of the setup itself (of data without errors) are its
    # problems, not notes; that the galaxy is out of the field is one
    write_data(root)
    content = client.get(f'/api/v1/pieces/{setup}').json()
    content['datasets'] = [dict(
        type='pixel_brightness', data='data/map.fits', unit='Jy/beam')]

    def notes():
        return client.post('/api/v1/views/setup-observed', json=dict(
            path=setup, setup=content, observation=0)).json()['notes']
    assert notes() == []
    content['params'] = ['disk', dict(properties=dict(xpos=500))]
    [note] = notes()
    assert note.startswith('no light of the model falls on')


def test_a_setup_is_observed_at_its_starts(client, setup):
    content = client.get(f'/api/v1/pieces/{setup}').json()
    observed = client.post('/api/v1/views/setup-observed', json=dict(
        path=setup, setup=content, observation=0)).json()
    assert observed['type'] == 'pixel_brightness'
    [model] = observed['arrays']
    assert model['kind'] == 'model' and model['shape'] == [16, 12, 1]
    assert client.post('/api/v1/views/setup-observed', json=dict(
        path=setup, setup=content, observation=1)).status_code == 422


def test_a_setup_is_observed_whatever_its_fitter_needs(client, setup):
    options = client.get(f'/api/v1/pieces/{setup}').json()
    # A fitter that needs both limits, of which a parameter has one
    options['fitter'] = dict(type='cmaes')
    options['params'] += [dict(properties=dict(rpt_s=dict(value=2, min=1)))]
    info = client.post('/api/v1/setups/describe', json=dict(
        path=setup, setup=options)).json()
    assert 'error' in {p['severity'] for p in info['problems']}
    response = client.post('/api/v1/views/setup-observed', json=dict(
        path=setup, setup=options, observation=0))
    assert response.status_code == 200
    assert 'model' in {a['kind'] for a in response.json()['arrays']}


def test_a_setup_is_observed_with_the_data_it_pairs(client, root, setup):
    # The data win: their grid replaces that of the observation, and
    # they come with the model
    write_data(root)
    content = client.get(f'/api/v1/pieces/{setup}').json()
    content['datasets'] = ['map']
    observed = client.post('/api/v1/views/setup-observed', json=dict(
        path=setup, setup=content, observation=0)).json()
    kinds = {array['kind']: array['shape'] for array in observed['arrays']}
    assert kinds['model'] == kinds['data'] == [6, 5, 1]
    # A dataset of another kind is a problem of the setup at its place
    content['datasets'] = [dict(
        type='pixel_moments', moment0=dict(data='data/map.fits'))]
    problems = client.post('/api/v1/setups/describe', json=dict(
        path=setup, setup=content)).json()['problems']
    assert [p['path'] for p in problems if p['severity'] == 'error'] \
        == [['datasets', 0]]


def test_a_setup_with_data_is_observed_as_a_fit_evaluates_it(
        client, root, setup):
    # Its residuals over the noise come with the data, its merits of
    # all its observations with data and of each, and where its galaxy
    # is, with its position angle
    write_data(root)
    content = client.get(f'/api/v1/pieces/{setup}').json()
    content['datasets'] = ['map']
    observed = client.post('/api/v1/views/setup-observed', json=dict(
        path=setup, setup=content, observation=0)).json()
    kinds = {array['kind'] for array in observed['arrays']}
    assert {'model', 'data', 'error', 'residual', 'wresidual'} <= kinds
    merits = observed['merits']
    assert merits['reduced_chi2'] > 0
    [first] = merits['observations']
    assert first['label'] == 'observation0' and first['reduced_chi2'] > 0
    assert observed['placement']['posa'] == 30
    # Without data: no merits
    del content['datasets']
    assert client.post('/api/v1/views/setup-observed', json=dict(
        path=setup, setup=content, observation=0)).json()['merits'] is None


def test_a_setup_of_a_cube_gives_its_rotation_and_its_model_as_fits(
        client, root, setup):
    # A disk of lines rotating at 100 km/s, seen at 30 degrees through
    # a cube: its rotation along its major axis, positive towards its
    # position angle, lands on the channels at 0 +/- about 50 km/s far
    # out; its model is written as the observation records it, a cube
    # with its world coordinates
    content = dict(
        driver=dict(type='host'),
        galaxies=[dict(components=[dict(
            type='line_thin_disk', loose=False, tilted=False,
            rnodes=list(range(8)), rptraits=dict(type='exponential'),
            vptraits=dict(type='arctan', direction='tan'),
            dptraits=dict(type='uniform'))])],
        observations=[dict(
            type='pixel_spectra', size=[16, 12],
            spectral=dict(size=24, step=10, rval=-115, convention='radio'))],
        params=dict(properties=dict(
            xpos=0, ypos=0, posa=30, incl=30, rpt_a=1, rpt_s=3, vsys=0,
            vpt_rt=0.1, vpt_vt=100, dpt_a=10)))
    observed = client.post('/api/v1/views/setup-observed', json=dict(
        path=setup, setup=content, observation=0)).json()
    rotation = observed['rotation']
    assert rotation['positions'][0] == -rotation['positions'][-1] == -7
    assert np.all(np.diff(rotation['velocities']) > 0)
    assert rotation['velocities'][-1] == pytest.approx(
        100 * 2 / np.pi * np.arctan(70) / 2, abs=0.1)
    [model] = [a for a in observed['arrays'] if a['kind'] == 'model']
    response = client.get(f"/api/v1/views/fits/{model['path']}")
    assert response.headers['content-type'] == 'application/fits'
    with fits.open(io.BytesIO(response.content)) as hdus:
        assert hdus[0].data.shape == (24, 12, 16)
        assert hdus[0].header['CTYPE3'].startswith('V')
        assert hdus[0].header['GBKFKIND'] == 'model'
    # A cube of a file has no world coordinates of an observation
    write_data(root)
    assert client.get('/api/v1/views/fits/study/data/map.fits') \
        .status_code == 422


def test_a_lensed_galaxy_has_no_rotation_along_a_line(client, setup):
    # Its major axis is no line on the sky behind a lens; in front of
    # it, it is
    def rotation(redshift):
        content = dict(
            driver=dict(type='host'),
            galaxies=[dict(redshift=redshift, components=[dict(
                type='line_thin_disk', loose=False, tilted=False,
                rnodes=list(range(8)), rptraits=dict(type='exponential'),
                vptraits=dict(type='arctan', direction='tan'),
                dptraits=dict(type='uniform'))])],
            lenses=[dict(
                name='lens', redshift=0.5, source_redshift=1.5,
                pieces=[dict(type='sie')])],
            observations=[dict(
                type='pixel_spectra', size=[16, 12],
                spectral=dict(
                    size=24, step=10, rval=-115, convention='radio'))],
            params=dict(properties=dict(
                xpos=0, ypos=0, posa=30, incl=30, rpt_a=1, rpt_s=3, vsys=0,
                vpt_rt=0.1, vpt_vt=100, dpt_a=10,
                lens_sie_theta_e=2, lens_sie_q=0.8, lens_sie_posa=0,
                lens_sie_xpos=0, lens_sie_ypos=0)))
        response = client.post('/api/v1/views/setup-observed', json=dict(
            path=setup, setup=content, observation=0))
        assert response.status_code == 200, response.text
        return response.json()['rotation']

    assert rotation(1.5) is None
    assert rotation(0.2) is not None


def test_a_part_of_a_model_is_seen_alone(client, root):
    path = f'{write_pair(root)}/fit/restart.yaml'

    def observed(**options):
        return client.post('/api/v1/views/setup-observed', json=dict(
            path=path, **options))
    whole = observed().json()
    assert whole['parts'] == ['east', 'west']
    assert whole['placement']['centre'] == [-6, 0]
    west = observed(part='west').json()
    assert west['placement']['centre'] == [6, 0]
    assert [array['kind'] for array in west['arrays']] == ['model']
    refused = observed(part='north')
    assert refused.status_code == 422 and 'north' in refused.text
    fluxes = client.post(
        '/api/v1/views/setup-fluxes', json=dict(path=path)).json()
    assert [part['galaxy'] for part in fluxes['parts']] == ['east', 'west']
    east, west = (part['flux'] for part in fluxes['parts'])
    assert west == pytest.approx(3 * east, rel=1e-3)
    assert fluxes['total'] == pytest.approx(east + west)


def test_a_setup_is_observed_as_its_file_has_it(client, setup):
    # E.g. the best fit of a run: its options are those of its file
    observed = client.post('/api/v1/views/setup-observed', json=dict(
        path=setup, observation=0)).json()
    assert [a['kind'] for a in observed['arrays']] == ['model']


def test_an_older_file_is_observed_in_the_current_format(client, root, setup):
    # E.g. the best fit of an older run, of a version before the
    # project: a whole configuration, migrated as it is read
    job = client.post('/api/v1/jobs', json=dict(task='eval', options=dict(
        mode='model', config=setup, profile_iters=0))).json()
    for _ in range(600):
        job = client.get(f"/api/v1/jobs/{job['id']}").json()
        if job['state'] not in ('queued', 'running'):
            break
        time.sleep(0.1)
    assert job['state'] == 'complete', job['output']
    config = pathlib.Path(root, job['run'], 'config.yaml')
    older = config.read_text(encoding='utf-8').replace(
        f'version: {FORMAT_VERSION}', f'version: {FORMAT_VERSION - 1}', 1)
    config.write_text(older, encoding='utf-8')
    observed = client.post('/api/v1/views/setup-observed', json=dict(
        path=f"{job['run']}/config.yaml", observation=0))
    assert observed.status_code == 200, observed.text
    assert [a['kind'] for a in observed.json()['arrays']] == ['model']
