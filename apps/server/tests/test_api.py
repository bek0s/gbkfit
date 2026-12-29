"""
Tests for the API of the server: its token, and the round trips of a
project, a job and its run, and a live session.
"""

import asyncio
import copy
import io
import json
import math
import os
import pathlib
import time

import numpy as np
import pytest
import ruamel.yaml
from astropy.io import fits
from fastapi.testclient import TestClient

import gbkfit.model
import gbkfit.outputs
from gbkfit import prep
from gbkfit.config import FORMAT_VERSION, config_text
from gbkfit.cosmology import DEFAULT
from gbkfit.model.distance import KPC_PER_ARCSEC_MPC
from gbkfit_server.api import create_app, openapi
from gbkfit_server.services import frames
from gbkfit_server.services.errors import Invalid
from gbkfit_server.services.renders import ObservedArray, _middle_channel
from gbkfit_server.services.views import model_moments_of
from gbkfit_server.services.workspace import Workspace


yaml = ruamel.yaml.YAML(typ='safe')

CONTRACT = pathlib.Path(__file__).parents[1] / 'openapi.json'

# The references of the axes on the sky (CRPIXn and CRVALn) of headers,
# which GBKFIT never takes from FITS defaults
SKY_REFERENCES = dict(CRVAL1=10.0, CRPIX1=1.0, CRVAL2=-30.0, CRPIX2=1.0)


def write_data(root):
    """
    Write an image of 6 x 5 pixels of 1 arcsec (data/map.fits) and its
    dataset of the project (datasets/map.yaml, with errors of 0.1).
    """
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CUNIT1='deg',
        CTYPE2='DEC--TAN', CDELT2=1 / 3600, CUNIT2='deg') | SKY_REFERENCES)
    pathlib.Path(root, 'study/data').mkdir(exist_ok=True)
    fits.writeto(
        pathlib.Path(root, 'study/data/map.fits'),
        np.ones((5, 6), np.float32), header, overwrite=True)
    pathlib.Path(root, 'study/datasets').mkdir(exist_ok=True)
    pathlib.Path(root, 'study/datasets/map.yaml').write_text(
        'type: pixel_brightness\ndata: data/map.fits\nerror: 0.1\n',
        encoding='utf-8')


def test_the_api_needs_the_token(client, token):
    assert client.get('/api/v1/projects').json() == ['study']
    assert client.get(
        '/api/v1/projects', headers=dict(authorization='Bearer wrong')
    ).status_code == 401
    assert client.get(
        '/api/v1/projects', headers=dict(authorization=''),
        params=dict(token=token)).status_code == 200
    # The information of the server does not
    assert client.get('/api', headers=dict(authorization='')).json()['api'] \
        == '/api/v1'


def test_the_server_says_which_folder_it_serves(client, root):
    assert client.get('/api/v1/workspace').json() == dict(
        folder=root, name=pathlib.Path(root).name, is_project=False)


def test_a_job_writes_a_run_whose_arrays_are_read(client, setup):
    response = client.post('/api/v1/jobs', json=dict(task='eval', options=dict(
        mode='model', config=setup, profile_iters=0)))
    assert response.status_code == 201
    job = response.json()
    for _ in range(600):
        job = client.get(f"/api/v1/jobs/{job['id']}").json()
        if job['state'] not in ('queued', 'running'):
            break
        time.sleep(0.1)
    assert job['state'] == 'complete', job['output']
    run = client.get(f"/api/v1/runs/{job['run']}").json()
    (model,) = [p for p in run['products'] if p['kind'] == 'model']
    frame = client.get(f"/api/v1/arrays/{job['run']}/{model['path']}").content
    (image,) = frames.arrays(*frames.decode(frame))
    assert image.shape == (12, 16)
    assert client.get('/api/v1/runs/study/nothing').status_code == 404
    # Any file of it as it is, e.g. its configuration
    raw = client.get(f"/api/v1/raw/{job['run']}/config.yaml")
    assert raw.status_code == 200 and b'galaxies' in raw.content
    assert client.get('/api/v1/raw/study/nothing.png').status_code == 404


def test_a_session_evaluates_values_sent_over_a_websocket(
        client, token, setup):
    session = client.post('/api/v1/sessions', json=dict(config=setup)).json()
    assert session['free']['incl']['value'] == 45
    url = f"/api/v1/sessions/{session['id']}/evaluate?token={token}"
    with client.websocket_connect(url) as websocket:
        # The frame of the data comes first: here, none
        assert frames.decode(websocket.receive_bytes())[0]['type'] == 'ready'
        websocket.send_json(dict(values=dict(incl=80)))
        header, data = frames.decode(websocket.receive_bytes())
    assert header['type'] == 'result' and header['chi2'] is None
    assert frames.arrays(header, data)[0].shape == (12, 16)
    assert client.delete(
        f"/api/v1/sessions/{session['id']}").status_code == 204


def test_the_contract_is_that_of_the_api():
    # Python -m gbkfit_server.api > openapi.json writes it
    assert json.loads(CONTRACT.read_text()) == openapi()


def requests_of_projects():
    """
    Yield the path and a request of each route whose request names the
    project it works in: one that does not exist.
    """
    given = dict(project='gone', family='psf', path='study/params/disk.yaml')
    contract = openapi()
    for path, route in contract['paths'].items():
        content = route.get('post', {}).get('requestBody', {}).get(
            'content', {}).get('application/json')
        if content is None:
            continue
        schema = contract['components']['schemas'][
            content['schema']['$ref'].rsplit('/', 1)[-1]]
        needed = schema.get('required', ())
        if 'project' in needed:
            yield path, {
                name: given.get(name, {} if schema['properties'][name].get(
                    'type') == 'object' else 'nothing')
                for name in needed}


@pytest.mark.parametrize('path, request_', [
    pytest.param(*request, id=request[0].removeprefix('/api/v1/'))
    for request in requests_of_projects()])
def test_a_project_that_is_gone_is_not_found(client, path, request_):
    response = client.post(path, json=request_)
    assert response.status_code == 404
    assert 'gone is not a project' in response.json()['detail']


def test_what_a_project_that_is_gone_had_is_not_found(client):
    for path in ('projects/gone', 'fitted/gone'):
        response = client.get(f'/api/v1/{path}')
        assert response.status_code == 404
        assert 'gone is not a project' in response.json()['detail']
    response = client.post('/api/v1/views/run-curves', json=dict(
        run='gone/runs/disk/1'))
    assert response.status_code == 404
    assert 'is not a run' in response.json()['detail']


def test_a_mistake_of_the_code_is_answered_and_raised(client, monkeypatch):
    # It is not a mistake of the request; once it is answered, it is
    # raised for the web server, which logs it with its traceback
    def fail(*args):
        raise TypeError("a mistake of the code")

    monkeypatch.setattr(
        'gbkfit_server.services.galaxies.param_values', fail)
    request = '/api/v1/galaxies/check-values'
    values = dict(project='study', galaxy=RENDERED)
    with pytest.raises(TypeError, match="a mistake of the code"):
        client.post(request, json=values)
    quiet = TestClient(
        client.app, headers=client.headers, raise_server_exceptions=False)
    response = quiet.post(request, json=values)
    assert response.status_code == 500
    assert "a mistake of the code" in response.json()['detail']


def test_the_renders_are_told_and_cancelled_in_the_loop(
        server, client, monkeypatch):
    # That of the server, in which they render: what they keep is not
    # for other threads
    loops = []
    monkeypatch.setattr(server.renders, 'running', lambda: loops.append(
        asyncio.get_running_loop()) or [])
    monkeypatch.setattr(server.renders, 'cancel', lambda id_: loops.append(
        asyncio.get_running_loop()))
    assert client.get('/api/v1/renders').json() == []
    assert client.post('/api/v1/renders/one/cancel').status_code == 204
    assert len(loops) == 2


def test_the_pages_are_served_and_the_link_leads_to_the_first(
        server, token, tmp_path):
    page = tmp_path / 'page'
    page.mkdir()
    (page / 'index.html').write_text('<title>Studio</title>')
    app = create_app(server, token, dict(studio=page))
    with TestClient(app) as client:
        response = client.get(f'/?token={token}', follow_redirects=False)
        assert response.headers['location'] == f'/studio/?token={token}'
        assert '<title>Studio</title>' in client.get('/studio/').text
        assert client.get('/api').json()['pages'] == ['studio']


def test_a_text_is_checked_in_place(client, root, setup):
    # A setup with an unknown section (an error), and a piece with a
    # misspelt type (in the setup that names it)
    text = (pathlib.Path(root) / setup).read_text() + 'bogus: 1\n'
    (diagnostic,) = client.post('/api/v1/check', json=dict(
        path=setup, text=text)).json()['diagnostics']
    assert diagnostic['severity'] == 'error'
    assert "'bogus'" in diagnostic['message']
    piece = 'study/galaxies/disk.yaml'
    text = (pathlib.Path(root) / piece).read_text().replace(
        'exponential', 'exponentail')
    (diagnostic,) = client.post('/api/v1/check', json=dict(
        path=piece, text=text)).json()['diagnostics']
    assert diagnostic['severity'] == 'error'
    assert "did you mean 'exponential'" in diagnostic['message']
    assert diagnostic['message'].endswith('(in setups/disk.yaml)')
    lines = text.splitlines()
    assert 'ptraits' in lines[diagnostic['line'] - 1]


def test_a_dataset_is_checked_in_the_setups_that_pair_it(
        client, root, setup):
    # At the place of its observation in their section datasets
    write_data(root)
    content = client.get(f'/api/v1/pieces/{setup}').json()
    client.put(f'/api/v1/pieces/{setup}', json=content | dict(
        datasets=['map']))
    piece = 'study/datasets/map.yaml'
    text = (pathlib.Path(root) / piece).read_text() + 'bogus: 1\n'
    (diagnostic,) = client.post('/api/v1/check', json=dict(
        path=piece, text=text)).json()['diagnostics']
    assert diagnostic['severity'] == 'error'
    assert "'bogus'" in diagnostic['message']
    assert diagnostic['message'].endswith('(in setups/disk.yaml)')


def test_a_lens_is_checked_in_the_setups_that_name_it(client, root, setup):
    client.post('/api/v1/pieces', json=dict(
        project='study', folder='lenses', name='cluster'))
    content = client.get(f'/api/v1/pieces/{setup}').json()
    client.put(f'/api/v1/pieces/{setup}', json=content | dict(
        lenses=['cluster']))
    piece = 'study/lenses/cluster.yaml'
    text = (pathlib.Path(root) / piece).read_text() + 'bogus: 1\n'
    (diagnostic,) = client.post('/api/v1/check', json=dict(
        path=piece, text=text)).json()['diagnostics']
    assert "'bogus'" in diagnostic['message']
    assert diagnostic['message'].endswith('(in setups/disk.yaml)')


def test_a_psf_is_checked_in_the_setups_that_use_it(client, root, setup):
    # Through the observation that names it
    client.post('/api/v1/pieces', json=dict(
        project='study', folder='psfs', name='beam'))
    observation = 'study/observations/image.yaml'
    content = client.get(f'/api/v1/pieces/{observation}').json()
    client.put(f'/api/v1/pieces/{observation}', json=content | dict(
        instrument=dict(psf='beam')))
    piece = 'study/psfs/beam.yaml'
    text = (pathlib.Path(root) / piece).read_text() + 'bogus: 1\n'
    (diagnostic,) = client.post('/api/v1/check', json=dict(
        path=piece, text=text)).json()['diagnostics']
    assert "'bogus'" in diagnostic['message']
    assert diagnostic['message'].endswith('(in setups/disk.yaml)')


def test_a_piece_used_under_a_name_of_a_setup_is_checked_in_it(
        client, root, setup):
    content = client.get(f'/api/v1/pieces/{setup}').json()
    client.put(f'/api/v1/pieces/{setup}', json=content | dict(
        observations=[dict(name='sky', use='image')]))
    piece = 'study/observations/image.yaml'
    text = (pathlib.Path(root) / piece).read_text() + 'bogus: 1\n'
    (diagnostic,) = client.post('/api/v1/check', json=dict(
        path=piece, text=text)).json()['diagnostics']
    assert "'bogus'" in diagnostic['message']
    assert diagnostic['message'].endswith('(in setups/disk.yaml)')


def test_projects_and_pieces_are_created_from_templates(client):
    response = client.post('/api/v1/projects', json=dict(path='new'))
    assert response.status_code == 201
    assert response.json()['pieces']['setups'] == []
    assert client.post('/api/v1/projects', json=dict(
        path='new/inner')).status_code == 400
    path = client.post('/api/v1/pieces', json=dict(
        project='new', folder='galaxies', name='disk')).json()
    assert path == 'new/galaxies/disk.yaml'
    assert 'type: line_thin_disk' in client.get(f'/api/v1/files/{path}').text
    assert client.post('/api/v1/pieces', json=dict(
        project='new', folder='galaxies', name='disk')).status_code == 400
    assert sorted(client.get('/api/v1/projects').json()) == ['new', 'study']


def test_pieces_are_created_with_their_content_and_read(client):
    content = dict(type='pixel_spectra', data=['data/cube.fits', 'SCI'])
    path = client.post('/api/v1/pieces', json=dict(
        project='study', folder='datasets', name='kmos', content=content)
    ).json()
    assert path == 'study/datasets/kmos.yaml'
    assert client.get(f'/api/v1/pieces/{path}').json() == content
    assert client.get('/api/v1/pieces/study/datasets/no.yaml').status_code \
        == 404


def test_json_pieces_are_pieces_too(client, root):
    psf = dict(type='gauss', sigma=1.5)
    (pathlib.Path(root) / 'study/psfs').mkdir(exist_ok=True)
    (pathlib.Path(root) / 'study/psfs/wide.json').write_text(json.dumps(psf))
    info = client.get('/api/v1/projects/study').json()
    assert 'wide' in info['pieces']['psfs']
    assert info['types']['psfs']['wide'] == 'gauss'
    assert info['files']['psfs']['wide'] == 'study/psfs/wide.json'
    path = 'study/psfs/wide.json'
    assert client.get(f'/api/v1/pieces/{path}').json() == psf
    assert client.put(
        f'/api/v1/pieces/{path}', json=dict(psf, sigma=2.0)).status_code \
        == 204
    assert json.loads((pathlib.Path(root) / path).read_text()) == dict(psf, sigma=2.0)
    assert client.patch(f'/api/v1/pieces/{path}', json=dict(name='beam')) \
        .json() == 'study/psfs/beam.json'
    # Not a piece by another extension
    assert client.get('/api/v1/references/study/psfs/beam.yaml') \
        .status_code == 404


def test_pieces_are_renamed_with_their_names_and_deleted(client):
    assert client.get('/api/v1/references/study/observations/image.yaml') \
        .json() == [dict(folder='setups', name='disk')]
    response = client.patch(
        '/api/v1/pieces/study/observations/image.yaml',
        json=dict(name='sky/image'))
    assert response.json() == 'study/observations/sky/image.yaml'
    assert client.get('/api/v1/pieces/study/setups/disk.yaml').json()[
        'observations'] == 'sky/image'
    assert client.patch(
        '/api/v1/pieces/study/galaxies/disk.yaml', json=dict(name='../x')
    ).status_code == 400
    assert client.patch(
        '/api/v1/pieces/study/data/disk.yaml', json=dict(name='x')
    ).status_code == 404
    assert client.delete(
        '/api/v1/pieces/study/observations/sky/image.yaml').status_code == 204
    assert client.get('/api/v1/projects/study').json()['pieces'][
        'observations'] == []
    assert client.delete(
        '/api/v1/pieces/study/observations/sky/image.yaml').status_code == 404


def test_a_galaxy_is_renamed_with_its_values(client):
    # The piece of params of its name follows it, and the setups that
    # name either; a piece of params of the new name stops the rename
    response = client.patch(
        '/api/v1/pieces/study/galaxies/disk.yaml', json=dict(name='thin'))
    assert response.json() == 'study/galaxies/thin.yaml'
    pieces = client.get('/api/v1/projects/study').json()['pieces']
    assert pieces['galaxies'] == ['thin'] and pieces['params'] == ['thin']
    setup = client.get('/api/v1/pieces/study/setups/disk.yaml').json()
    assert (setup['galaxies'], setup['params']) == (['thin'], ['thin'])
    client.post('/api/v1/pieces', json=dict(
        project='study', folder='params', name='thick', content={}))
    assert client.patch(
        '/api/v1/pieces/study/galaxies/thin.yaml', json=dict(name='thick')
    ).status_code == 400
    assert client.get('/api/v1/projects/study').json()['pieces'][
        'galaxies'] == ['thin']


def test_a_galaxy_is_deleted_with_its_values(client):
    # The piece of params of its name goes too: a new galaxy of the
    # name does not take the values of the one deleted
    assert client.delete(
        '/api/v1/pieces/study/galaxies/disk.yaml').status_code == 204
    pieces = client.get('/api/v1/projects/study').json()['pieces']
    assert pieces['galaxies'] == [] and pieces['params'] == []


def copied(client, path):
    """Copy a piece of the project, and return the name of its copy."""
    response = client.post('/api/v1/copies', json=dict(path=f'study/{path}'))
    assert response.status_code == 201, response.json()
    folder = path.partition('/')[0]
    assert response.json()['folder'] == folder
    return response.json()['name']


def test_a_galaxy_is_copied_with_its_values(client, root):
    study = pathlib.Path(root, 'study')
    galaxy = study / 'galaxies/disk.yaml'
    galaxy.write_text('# Of the lecture\n' + galaxy.read_text())
    assert copied(client, 'galaxies/disk.yaml') == 'disk_copy'
    for folder in ('galaxies', 'params'):
        assert (study / folder / 'disk_copy.yaml').read_text() \
            == (study / folder / 'disk.yaml').read_text()
    # A copy of a copy is another of the first; a name whose values are
    # there (of no galaxy) is not free
    (study / 'params/disk_copy_2.yaml').write_text('properties: {}')
    assert copied(client, 'galaxies/disk_copy.yaml') == 'disk_copy_3'
    # In its folder, and in its format
    (study / 'galaxies/thin').mkdir()
    (study / 'galaxies/thin/old.json').write_text('{}')
    assert copied(client, 'galaxies/thin/old.json') == 'thin/old_copy'
    assert (study / 'galaxies/thin/old_copy.json').exists()
    assert not (study / 'params/thin').exists()
    assert client.post('/api/v1/copies', json=dict(
        path='study/galaxies/none.yaml')).status_code == 404


def test_a_setup_is_copied_without_runs(client, root):
    write_run(root, 'disk/1')
    # (the runs kept of a setup deleted before)
    write_run(root, 'disk_copy/1')
    assert copied(client, 'setups/disk.yaml') == 'disk_copy_2'
    runs = client.get('/api/v1/projects/study').json()['runs']
    assert [run['setup'] for run in runs] == ['disk', 'disk_copy']


def test_a_dataset_and_its_copy_do_not_lose_the_files_of_the_other(
        client, root):
    write_data(root)
    assert copied(client, 'datasets/map.yaml') == 'map_copy'
    client.delete('/api/v1/pieces/study/datasets/map.yaml')
    data = '/api/v1/data/study/data/map.fits'
    response = client.delete(data)
    assert response.status_code == 400
    assert 'datasets/map_copy.yaml names it' in response.json()['detail']
    client.delete('/api/v1/pieces/study/datasets/map_copy.yaml')
    assert client.delete(data).status_code == 204


def test_a_project_gives_the_links_of_its_pieces(client):
    # Each piece or setup that names a piece, and whether that is
    # missing: the setup names its galaxy, observation and params; once
    # a piece is deleted, its name stays, missing
    def link(folder, name, missing=False):
        return dict(
            source=dict(folder='setups', name='disk'),
            target=dict(folder=folder, name=name), missing=missing)
    assert client.get('/api/v1/projects/study').json()['links'] == [
        link('galaxies', 'disk'), link('observations', 'image'),
        link('params', 'disk')]
    client.delete('/api/v1/pieces/study/observations/image.yaml')
    assert link('observations', 'image', True) in client.get(
        '/api/v1/projects/study').json()['links']


def test_a_dataset_paired_in_a_setup_is_linked_and_follows_its_name(
        client, root, setup):
    # A setup pairs its observations with datasets of the project by
    # position, in its section datasets: the setup names them, and
    # follows them as they are renamed
    write_data(root)
    content = client.get(f'/api/v1/pieces/{setup}').json()
    client.put(f'/api/v1/pieces/{setup}', json=content | dict(
        datasets=['map']))
    assert dict(
        source=dict(folder='setups', name='disk'),
        target=dict(folder='datasets', name='map'), missing=False) \
        in client.get('/api/v1/projects/study').json()['links']
    assert client.get('/api/v1/references/study/datasets/map.yaml') \
        .json() == [dict(folder='setups', name='disk')]
    client.patch('/api/v1/pieces/study/datasets/map.yaml',
                 json=dict(name='hi'))
    assert client.get(f'/api/v1/pieces/{setup}').json()['datasets'] == \
        ['hi']


def test_comparisons_are_pieces_of_the_studio(client, root):
    # The library does not know them: the workspace writes them. One
    # names the runs it compares, which link it with the datasets of the
    # project that they fitted
    write_data(root)
    write_run(root, 'disk/1', ['datasets/map.yaml', 'datasets/gone.yaml'])
    content = dict(runs=['runs/disk/1', 'runs/disk/9'])
    path = client.post('/api/v1/pieces', json=dict(
        project='study', folder='comparisons', name='all/first',
        content=content)).json()
    assert path == 'study/comparisons/all/first.yaml'
    assert client.get(f'/api/v1/pieces/{path}').json() == content
    assert client.get('/api/v1/projects/study').json()['pieces'][
        'comparisons'] == ['all/first']
    links = client.get('/api/v1/projects/study').json()['links']
    assert [link for link in links
            if link['source']['folder'] == 'comparisons'] == [dict(
                source=dict(folder='comparisons', name='all/first'),
                target=dict(folder='datasets', name='map'), missing=False)]
    assert dict(folder='comparisons', name='all/first') in client.get(
        '/api/v1/references/study/datasets/map.yaml').json()
    client.put(f'/api/v1/pieces/{path}', json=dict(runs=[]))
    assert client.get(f'/api/v1/pieces/{path}').json()['runs'] == []
    path = client.patch(f'/api/v1/pieces/{path}', json=dict(name='second')) \
        .json()
    assert path == 'study/comparisons/second.yaml'
    assert not pathlib.Path(root, 'study/comparisons/all').exists()
    assert client.post('/api/v1/pieces', json=dict(
        project='study', folder='comparisons', name='../x')).status_code \
        == 400
    assert client.delete(f'/api/v1/pieces/{path}').status_code == 204
    assert client.get('/api/v1/projects/study').json()['pieces'][
        'comparisons'] == []


def test_a_setup_gives_each_parameter_the_file_of_its_layer(client, setup):
    # As edited: a layer in place after the params piece of the galaxy
    # replaces its inclination; a parameter no layer gives has none
    content = client.get(f'/api/v1/pieces/{setup}').json()
    content['params'] = ['disk', dict(properties=dict(incl=60))]
    info = client.post('/api/v1/setups/describe', json=dict(
        path=setup, setup=content)).json()
    assert info['problems'] == []
    by_name = {p['name']: p for p in info['parameters']}
    assert by_name['posa']['source'] == 'params/disk.yaml'
    assert by_name['posa']['properties'] == dict(posa=30)
    assert by_name['incl']['source'] == 'setups/disk.yaml'
    assert by_name['incl']['properties'] == dict(incl=60)
    assert by_name['incl']['item'] == '' and by_name['incl']['unit'] == 'deg'
    assert by_name['rpt_s']['source'] == 'params/disk.yaml'
    # Each with its valid range and period, and the option of the setup
    # that makes it: the component of its galaxy
    assert by_name['incl']['range'] == dict(
        min=None, max=None, min_exclusive=False, max_exclusive=False)
    assert by_name['posa']['period'] == 360
    assert by_name['incl']['owner'] == ['galaxies', 0, 'components', 0]
    content['params'].append(dict(properties=dict(nothing=1)))
    problems = client.post('/api/v1/setups/describe', json=dict(
        path=setup, setup=content)).json()['problems']
    assert any('nothing' in p['message'] for p in problems)


def test_a_setup_warns_of_a_galaxy_that_starts_off_its_data(client):
    # A cube from 155 to 445 km/s, 40 by 20 arcsec about the origin
    galaxy = copy.deepcopy(RENDERED)
    del galaxy['components'][1]
    cube = dict(
        type='pixel_spectra', name='hi', size=[20, 10], step=2,
        spectral=dict(size=30, step=10, rval=300, convention='radio'))

    def warnings(**values):
        described = client.post('/api/v1/setups/describe', json=dict(
            path='study/setups/off.yaml', setup=dict(
                galaxies=[galaxy], observations=[cube],
                params=dict(properties=values)))).json()
        return {
            p['path'][-1]: p['message'] for p in described['problems']
            if p['severity'] == 'warning'}
    pdescs = gbkfit.model.galaxy_parser.load(copy.deepcopy(galaxy)).pdescs()
    values = {name: desc.default() for name, desc in pdescs.items()} \
        | dict(gas_vpt_vt=100, gas_vsys=300)
    assert warnings(**values) == {}
    assert warnings(**values | dict(gas_vsys=500, gas_xpos=30)) == dict(
        gas_xpos="the centre of the galaxy is outside the field of 'hi'",
        gas_vsys="the galaxy is at 499.58 km/s, outside the channels of "
                 "'hi' (155 to 445 km/s)")


def test_a_setup_says_how_its_flux_scales_are_taken_from_the_data(
        client, root, setup):
    # Of an observation with a flux scale, with or without data (not of
    # one without data where another has some); the setup is then
    # fitted with that solve, which the library reads
    write_data(root)
    content = client.get(f'/api/v1/pieces/{setup}').json()
    observation = client.get(
        '/api/v1/pieces/study/observations/image.yaml').json()

    def described(properties, *datasets):
        content['observations'] = [
            observation | dict(name=name, flux_scale='one')
            for name in ('a', 'b')[:len(datasets)]]
        content['datasets'] = list(datasets)
        content['fitter'] = dict(type='scipy.least_squares')
        content['params'] = ['disk', dict(properties=properties)]
        info = client.post('/api/v1/setups/describe', json=dict(
            path=setup, setup=content)).json()
        return info, {p['name']: p['solve'] for p in info['parameters']}

    solve = dict(type='gauss', mean=1, std=0.5, min=0)
    info, solves = described({}, 'map')
    assert any('no value' in p['message'] for p in info['problems'])
    assert solves['a_flux_scale'] == solve
    assert solves['incl'] is None
    assert described({}, None)[1]['a_flux_scale'] == solve
    info, _ = described(dict(a_flux_scale=dict(solve=solve)), 'map')
    assert info['problems'] == [] and info['fit_refusal'] is None
    _, solves = described({}, 'map', None)
    assert solves['a_flux_scale'] == solve
    assert solves['b_flux_scale'] is None


def test_a_setup_says_what_the_step_of_a_free_value_is_a_fraction_of(
        client, setup):
    # The value, or 1% of its range where that is larger
    content = client.get(f'/api/v1/pieces/{setup}').json()
    content['params'].append(dict(properties=dict(
        incl=dict(value=50, min=20, max=80),
        posa=dict(value=0, min=-90, max=90), xpos=1)))
    info = client.post('/api/v1/setups/describe', json=dict(
        path=setup, setup=content)).json()
    scales = {p['name']: p['step_scale'] for p in info['parameters']}
    assert scales['incl'] == 50
    assert scales['posa'] == pytest.approx(1.8)
    assert scales['xpos'] is None


def test_a_setup_says_why_it_cannot_be_fitted(client, root, setup):
    # A fit without data was a warning alone, and Run started a job
    # that failed: no fitter, then no data, then it can be fitted
    def refusal(content):
        return client.post('/api/v1/setups/describe', json=dict(
            path=setup, setup=content)).json()['fit_refusal']

    write_data(root)
    content = client.get(f'/api/v1/pieces/{setup}').json()
    assert 'needs a fitter' in refusal(content)
    content['fitter'] = dict(type='scipy.least_squares')
    assert 'needs data' in refusal(content)
    content['datasets'] = ['map']
    assert refusal(content) is None


def test_a_recipe_says_what_changed_since_a_run_that_waits(client, setup):
    # By the id of its job, as it has no folder yet: one runs before it
    options = dict(mode='model', config=setup, profile_iters=0)
    _, waiting = [
        client.post('/api/v1/jobs', json=dict(
            task='eval', options=options)).json() for _ in range(2)]
    assert (waiting['state'], waiting['run']) == ('queued', None)

    def changes():
        return client.post('/api/v1/setups/changes', json=dict(
            path=setup, since=waiting['id'])).json()
    assert changes() == []
    url = '/api/v1/pieces/study/params/disk.yaml'
    params = client.get(url).json()
    params['properties']['posa'] = 31
    client.put(url, json=params)
    [change] = changes()
    assert (change['before'], change['after']) == (30, 31)


def test_a_recipe_says_what_changed_since_a_run(client, setup):
    # Nothing as it ran; then a value of a piece that it names; the same
    # of a later run; a run that is not one cannot say
    def ran():
        job = client.post('/api/v1/jobs', json=dict(
            task='eval', options=dict(
                mode='model', config=setup, profile_iters=0))).json()
        for _ in range(600):
            job = client.get(f"/api/v1/jobs/{job['id']}").json()
            if job['state'] not in ('queued', 'running'):
                break
            time.sleep(0.1)
        assert job['state'] == 'complete', job['output']
        return job['run']

    def changes(path, since):
        return client.post('/api/v1/setups/changes', json=dict(
            path=path, since=since)).json()

    first = ran()
    assert changes(setup, first) == []
    url = '/api/v1/pieces/study/params/disk.yaml'
    params = client.get(url).json()
    params['properties']['posa'] = 31
    client.put(url, json=params)
    posa = dict(
        path=['params', 'properties', 'posa'], owners=[None] * 3, before=30,
        after=31)
    assert changes(setup, first) == [posa]
    assert changes(ran(), first) == [posa]
    assert changes('study/nothing', first) is None
    assert changes(setup, 'study/nothing') is None


def test_a_setup_gives_the_grid_of_each_observation_as_a_fit_makes_it(
        client, root, setup):
    # The data win: the grid of the data of 6 x 5 pixels of 1 arcsec;
    # an image, without channels
    write_data(root)
    content = client.get(f'/api/v1/pieces/{setup}').json()
    content['datasets'] = ['map']
    [observation] = client.post('/api/v1/setups/describe', json=dict(
        path=setup, setup=content)).json()['observations']
    assert observation['field']['pixels'] == [6, 5]
    assert observation['field']['step'] == pytest.approx([1, 1])
    assert observation['channels'] is None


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


def test_a_setup_gives_the_errors_of_the_data_of_each_observation(
        client, root, setup):
    # As its fits count them: the errors of the dataset; without errors,
    # each value counts with an error of 1 in its unit, which the
    # library warns of
    write_data(root)
    content = client.get(f'/api/v1/pieces/{setup}').json()

    def described(dataset):
        content['datasets'] = [dataset]
        return client.post('/api/v1/setups/describe', json=dict(
            path=setup, setup=content)).json()
    [[errors]] = described('map')['errors']
    assert errors == dict(
        item='brightness', unit=None, given=True, unit_noise=False)
    info = described(dict(
        type='pixel_brightness', data='data/map.fits', unit='Jy/beam'))
    assert info['errors'] == [[dict(
        item='brightness', unit='Jy / beam', given=False,
        unit_noise=True)]]
    [warning] = info['problems']
    assert warning['path'] == ['datasets', 0]
    assert "each value counts with an error of 1" in warning['message']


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
        project='study', dataset='nothing')).status_code == 400


def test_the_runs_of_fits_say_the_datasets_they_fitted(client, root):
    # As their sources say: a run of a fit of each of two setups, one of
    # them joint, of an observation without data, a dataset of the
    # project and one in place; an eval run is not a fit
    def run(path, task, datasets):
        with gbkfit.outputs.create(str(root / path), task) as writer:
            writer.write('setup.json', 'setup', dict(
                project='../../..', file='setups/disk.yaml',
                datasets=datasets))

    root = pathlib.Path(root, 'study')
    run('runs/disk/1', 'fit', ['datasets/map.yaml'])
    run('runs/discs/joint/2', 'fit', [
        None, 'datasets/map.yaml', 'setups/disk.yaml'])
    run('runs/disk/2', 'eval', ['datasets/map.yaml'])
    fitted = client.get('/api/v1/fitted/study').json()
    found = {(r['setup'], r['number']): [
        (d['observation'], d['name']) for d in r['datasets']] for r in fitted}
    assert found == {
        ('disk', 1): [(0, 'map')],
        ('discs/joint', 2): [(1, 'map'), (2, None)]}
    assert all(r['run'].startswith('study/runs/') for r in fitted)
    # A run says the datasets it fitted, by name
    joint = client.get('/api/v1/runs/study/runs/discs/joint/2').json()
    assert joint['datasets'] == [None, 'map', None]
    # The project lists its runs by setup and number
    runs = client.get('/api/v1/projects/study').json()['runs']
    assert [(r['setup'], r['number']) for r in runs] == [
        ('discs/joint', 2), ('disk', 1), ('disk', 2)]
    assert runs[0]['path'] == 'study/runs/discs/joint/2'


def write_run(root, name, datasets=()):
    """
    Write a run of a fit of the project by its folder in runs/ (e.g.
    'disk/1'), of datasets (their files in the project), whose files say
    which folder it ran in, and return it.
    """
    path = pathlib.Path(root, 'study/runs', name)
    up = os.path.relpath(pathlib.Path(root, 'study'), path)
    with gbkfit.outputs.create(str(path), 'fit') as writer:
        writer.write('config.yaml', 'config', dict(root=up, galaxies=[]))
        writer.write('fit/best.yaml', 'best_config', dict(root=f'../{up}'))
        writer.write('setup.json', 'setup', dict(
            project=up, file='setups/disk.yaml', datasets=list(datasets)))
    return path


def compared_runs(client):
    """Return the runs that the comparison 'both' names."""
    return client.get('/api/v1/pieces/study/comparisons/both.yaml') \
        .json()['runs']


def test_a_run_is_deleted_and_leaves_its_comparisons(client, root):
    first, second = write_run(root, 'disk/1'), write_run(root, 'disk/2')
    client.post('/api/v1/pieces', json=dict(
        project='study', folder='comparisons', name='both', content=dict(
            runs=['runs/disk/1', 'runs/disk/2'])))
    assert client.delete('/api/v1/runs/study/runs/disk/2').status_code == 204
    assert first.exists() and not second.exists()
    assert compared_runs(client) == ['runs/disk/1']
    # The last one goes with the folder of the runs of its setup
    assert client.delete('/api/v1/runs/study/runs/disk/1').status_code == 204
    assert not first.parent.exists() and compared_runs(client) == []


def test_only_a_run_that_has_ended_is_deleted(client, root):
    def delete(path):
        return client.delete(f'/api/v1/runs/{path}')

    run = write_run(root, 'disk/1')
    study = pathlib.Path(root, 'study')
    # A numbered folder of files of the user, one elsewhere, and what is
    # above or in a run
    notes = study / 'runs/disk/2/notes.txt'
    elsewhere = study / 'data/3/notes.txt'
    for path in (notes, elsewhere):
        path.parent.mkdir(parents=True)
        path.write_text('mine')
    assert delete('study/runs/disk/2').status_code == 400
    for path in ('study', 'study/runs', 'study/runs/disk', 'study/data/3',
                 'study/runs/disk/1/fit', 'study/runs/disk/9', '../out'):
        assert delete(path).status_code in (400, 404), path
    assert run.exists() and notes.exists() and elsewhere.exists()
    # One that failed before it wrote anything is an empty folder
    (study / 'runs/disk/3').mkdir()
    assert delete('study/runs/disk/3').status_code == 204
    # Not one that runs
    with gbkfit.outputs.create(str(study / 'runs/disk/4'), 'fit'):
        response = delete('study/runs/disk/4')
    assert response.status_code == 400
    assert 'disk #4 is still running' in response.json()['detail']
    assert delete('study/runs/disk/4').status_code == 204


def test_a_setup_is_renamed_with_its_runs(client, root, setup):
    write_run(root, 'disk/1')
    write_run(root, 'disk/3')
    # (of another setup, below it)
    other = write_run(root, 'disk/thick/1')
    client.post('/api/v1/pieces', json=dict(
        project='study', folder='comparisons', name='both', content=dict(
            runs=['runs/disk/3', 'runs/disk/thick/1'])))
    assert client.patch(f'/api/v1/pieces/{setup}', json=dict(
        name='old/thin/disk')).status_code == 200
    runs = client.get('/api/v1/projects/study').json()['runs']
    assert [run['path'] for run in runs] == [
        'study/runs/disk/thick/1', 'study/runs/old/thin/disk/1',
        'study/runs/old/thin/disk/3']
    assert compared_runs(client) == [
        'runs/old/thin/disk/3', 'runs/disk/thick/1']
    assert other.exists()
    # Its files lead to the project from its new folder too
    study = pathlib.Path(root, 'study')
    run = study / 'runs/old/thin/disk/3'
    for path in ('config.yaml', 'fit/best.yaml'):
        file = run / path
        assert (file.parent / yaml.load(file)['root']).resolve() == study
    project = json.loads((run / 'setup.json').read_text())['project']
    assert (run / project).resolve() == study


def test_a_setup_is_not_renamed_while_it_runs_nor_onto_other_runs(
        client, root, setup):
    write_run(root, 'disk/1')
    # (kept from a setup deleted before)
    write_run(root, 'thick/1')
    response = client.patch(f'/api/v1/pieces/{setup}', json=dict(name='thick'))
    assert response.status_code == 400
    assert 'runs/thick' in response.json()['detail']
    path = pathlib.Path(root, 'study/runs/disk/2')
    with gbkfit.outputs.create(str(path), 'fit'):
        response = client.patch(
            f'/api/v1/pieces/{setup}', json=dict(name='thin'))
        assert response.status_code == 400
        assert 'still running' in response.json()['detail']
        assert client.delete(
            f'/api/v1/pieces/{setup}', params=dict(runs=True)
        ).status_code == 400
    # As it was
    info = client.get('/api/v1/projects/study').json()
    assert info['pieces']['setups'] == ['disk'] and len(info['runs']) == 3


def test_the_runs_of_a_setup_deleted_stay_or_go_with_it(client, root, setup):
    write_run(root, 'disk/1')
    content = client.get(f'/api/v1/pieces/{setup}').json()
    assert client.delete(f'/api/v1/pieces/{setup}').status_code == 204
    assert len(client.get('/api/v1/projects/study').json()['runs']) == 1
    # A setup made anew of its name has them again
    client.post('/api/v1/pieces', json=dict(
        project='study', folder='setups', name='disk', content=content))
    assert client.delete(
        f'/api/v1/pieces/{setup}', params=dict(runs=True)).status_code == 204
    info = client.get('/api/v1/projects/study').json()
    assert info['pieces']['setups'] == [] and info['runs'] == []


def test_a_setup_is_observed_at_its_starts(client, setup):
    content = client.get(f'/api/v1/pieces/{setup}').json()
    observed = client.post('/api/v1/views/setup-observed', json=dict(
        path=setup, setup=content, observation=0)).json()
    assert observed['type'] == 'pixel_brightness'
    [model] = observed['arrays']
    assert model['kind'] == 'model' and model['shape'] == [16, 12, 1]
    assert client.post('/api/v1/views/setup-observed', json=dict(
        path=setup, setup=content, observation=1)).status_code == 400


def test_a_setup_says_what_its_layers_have_beside_its_parameters(
        client, setup):
    options = client.get(f'/api/v1/pieces/{setup}').json()
    prior = dict(type='gauss', expr='rpt_s - 2 * rpt_a', mean=0, std=1)
    options['params'] += [dict(
        derived=dict(half='rpt_s / 2', twice=dict(expr='2 * rpt_s')),
        priors=[prior])]
    info = client.post('/api/v1/setups/describe', json=dict(
        path=setup, setup=options)).json()
    assert info['derived'] == dict(half='rpt_s / 2', twice='2 * rpt_s')
    assert info['joint_priors'] == [prior]
    options['params'] = ['disk']
    info = client.post('/api/v1/setups/describe', json=dict(
        path=setup, setup=options)).json()
    assert (info['derived'], info['joint_priors']) == ({}, [])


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


def test_the_devices_are_listed(client):
    first = client.get('/api/v1/devices').json()[0]
    assert first == dict(
        driver=dict(type='host'), name='Processor', memory=None, free=None)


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
        .status_code == 400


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


def write_pair(root):
    """
    Write a run of two galaxies in one image, 'east' and 'west', disks
    of gas that rotate at 100 and 200 km/s, at its best fit; return its
    folder, relative to the workspace.
    """
    import gbkfit.outputs
    values = dict(
        ypos=0, posa=30, incl=60, rpt_s=1, vsys=0, vpt_rt=0.1, dpt_a=10)
    path = 'study/runs/pair/1'
    with gbkfit.outputs.create(str(pathlib.Path(root, path)), 'fit') as writer:
        writer.write('fit/restart.yaml', 'restart_config', dict(
            version=FORMAT_VERSION, driver=dict(type='host'),
            galaxies=[dict(name=name, components=[dict(
                type='line_thin_disk', loose=False, tilted=False,
                rnodes=list(range(5)), rptraits=dict(type='exponential'),
                vptraits=dict(type='arctan', direction='tan'),
                dptraits=dict(type='uniform'))])
                for name in ('east', 'west')],
            observations=[dict(
                type='pixel_brightness', size=[24, 16],
                tracer=dict(type='lines'))],
            params=dict(properties={
                f'{name}_{key}': value
                for name, own in (
                    ('east', dict(xpos=-6, rpt_a=1, vpt_vt=100)),
                    ('west', dict(xpos=6, rpt_a=3, vpt_vt=200)))
                for key, value in (values | own).items()})))
    return path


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
    assert refused.status_code == 400 and 'north' in refused.text
    fluxes = client.post(
        '/api/v1/views/setup-fluxes', json=dict(path=path)).json()
    assert [part['galaxy'] for part in fluxes['parts']] == ['east', 'west']
    east, west = (part['flux'] for part in fluxes['parts'])
    assert west == pytest.approx(3 * east, rel=1e-3)
    assert fluxes['total'] == pytest.approx(east + west)


def test_the_curves_of_each_galaxy_of_a_run_are_given(client, root):
    run = write_pair(root)

    def curves(galaxy):
        return client.post('/api/v1/views/run-curves', json=dict(
            run=run, galaxy=galaxy))
    east, west = (
        curves(galaxy).json()['curves']['rotation'] for galaxy in (0, 1))
    assert west[-1] == pytest.approx(2 * east[-1])
    assert curves(2).status_code == 400


def test_the_curves_of_a_run_have_bands_of_its_samples(client, root):
    # Of a disk rotating at 100 km/s at its best fit, of samples of 90
    # to 110 km/s: its rotation at the best fit far out, within its
    # bands; of a sampler, of a nested one, whose first samples, at 140
    # km/s, have next to no weight, and of least squares; a run without
    # samples has none
    from astropy.table import Table

    import gbkfit.outputs
    config = dict(
        version=FORMAT_VERSION, driver=dict(type='host'),
        galaxies=[dict(components=[dict(
            type='line_thin_disk', loose=False, tilted=False,
            rnodes=list(range(8)), rptraits=dict(type='exponential'),
            vptraits=dict(type='arctan', direction='tan'),
            dptraits=dict(type='uniform'))])],
        observations=[dict(
            type='pixel_spectra', size=[8, 8],
            spectral=dict(size=10, step=20, rval=-90, convention='radio'))],
        params=dict(properties=dict(
            xpos=0, ypos=0, posa=30, incl=60, rpt_a=1, rpt_s=3, vsys=0,
            vpt_rt=0.1, dpt_a=10, vpt_vt=dict(value=100, min=50, max=150))))
    speeds = np.linspace(90, 110, 21)
    samples = (
        ('posterior', dict(vpt_vt=speeds)),
        ('posterior', dict(
            vpt_vt=np.append(np.full(40, 140), speeds),
            weight=np.append(np.full(40, 1e-9), np.full(21, 1 / 21)))),
        ('laplace', dict(vpt_vt=speeds)),
        None)
    for number, sampled in enumerate(samples, 1):
        path = pathlib.Path(root, f'study/runs/disk/{number}')
        with gbkfit.outputs.create(str(path), 'fit') as writer:
            writer.write('fit/restart.yaml', 'restart_config', config)
            if sampled is not None:
                kind, table = sampled
                writer.write(f'fit/{kind}.ecsv', kind, Table(table))
    far = 100 * 2 / np.pi * np.arctan(7 / 0.1)
    for number in (1, 2, 3):
        curves = client.post('/api/v1/views/run-curves', json=dict(
            run=f'study/runs/disk/{number}')).json()
        assert curves['nsamples'] == 21
        assert curves['curves']['radius'][-1] == 7
        assert curves['curves']['rotation'][-1] == pytest.approx(far)
        assert curves['low']['rotation'][-1] == pytest.approx(
            far * 0.9317, rel=3e-3)
        assert curves['high']['rotation'][-1] == pytest.approx(
            far * 1.0683, rel=3e-3)
    alone = client.post('/api/v1/views/run-curves', json=dict(
        run='study/runs/disk/4')).json()
    assert alone['nsamples'] == 0 and alone['low'] == {}


def test_the_curves_of_a_setup_are_at_its_starts(client, root):
    # With the scales of its mass, which have no errors; whatever its
    # fitter; none of a galaxy that it does not have
    galaxy = dict(
        components=[dict(
            type='line_thin_disk', loose=False, tilted=False,
            rnodes=list(range(8)), rptraits=dict(type='exponential'),
            vptraits=dict(type='arctan', direction='tan'),
            dptraits=dict(type='uniform'))],
        distance=dict(type='parameter'),
        mass=[dict(type='halo', name='dark', profile=dict(
            type='nfw', parameterisation='velocity_concentration'))])
    setup = dict(
        galaxies=[galaxy], observations=[dict(
            type='pixel_spectra', size=[8, 8],
            spectral=dict(size=10, step=20, rval=-90, convention='radio'))],
        fitter=dict(type='no such fitter'))

    def curves(speed, galaxy=0):
        properties = dict(
            xpos=0, ypos=0, posa=30, incl=60, rpt_a=1, rpt_s=3, vsys=0,
            vpt_rt=0.1, dpt_a=10, distance=10, mass_dark_c=10,
            mass_dark_v=100, vpt_vt=dict(value=speed, min=50, max=400))
        return client.post('/api/v1/views/setup-curves', json=dict(
            path='study/setups/new.yaml', galaxy=galaxy,
            setup=dict(setup, params=dict(properties=properties))))
    slow, fast = (curves(speed).json() for speed in (100, 200))
    assert fast['curves']['rotation'][-1] == pytest.approx(
        2 * slow['curves']['rotation'][-1])
    assert slow['nsamples'] == 0 and slow['low'] == {}
    assert slow['masses'] and all(
        scale['below'] is None for scale in slow['masses'])
    assert curves(100, galaxy=1).status_code == 400


def test_the_scales_of_the_mass_of_a_run_have_errors(client, root):
    # Of a halo of 150 km/s and a concentration of 10 at the best fit:
    # of a posterior (whose first samples have next to no weight), the
    # median, and its 16th to 84th percentiles; of refits or of Laplace
    # samples, the best fit and half of these; a sample that the halo
    # does not take is left out, and what no free parameter changes has
    # no errors
    from astropy.table import Table

    import gbkfit.outputs
    config = dict(
        version=FORMAT_VERSION, driver=dict(type='host'),
        galaxies=[dict(
            components=[dict(
                type='line_thin_disk', loose=False, tilted=False,
                rnodes=list(range(8)), rptraits=dict(type='exponential'),
                vptraits=dict(type='arctan', direction='tan'),
                dptraits=dict(type='uniform'))],
            distance=dict(type='parameter'),
            mass=[dict(type='halo', name='dark', profile=dict(
                type='nfw', parameterisation='velocity_concentration'))])],
        observations=[dict(
            type='pixel_spectra', size=[8, 8],
            spectral=dict(size=10, step=20, rval=-90, convention='radio'))],
        params=dict(properties=dict(
            xpos=0, ypos=0, posa=30, incl=60, rpt_a=1, rpt_s=3, vsys=0,
            vpt_rt=0.1, dpt_a=10, vpt_vt=100, distance=10,
            mass_dark_c=10, mass_dark_v=dict(value=150, min=50, max=250))))
    speeds = np.linspace(100, 220, 121)
    samples = dict(
        posterior=dict(
            mass_dark_v=np.append(np.full(40, 60), speeds),
            weight=np.append(np.full(40, 1e-9), np.full(121, 1 / 121))),
        bootstrap=dict(mass_dark_v=speeds),
        laplace=dict(mass_dark_v=np.append(speeds, [-20, -10])))
    given = {}
    for number, (kind, columns) in enumerate(samples.items(), 1):
        run = f'study/runs/halo/{number}'
        with gbkfit.outputs.create(str(pathlib.Path(root, run)), 'fit') as writer:
            writer.write('fit/restart.yaml', 'restart_config', config)
            writer.write(f'fit/{kind}.ecsv', kind, Table(columns))
        curves = client.post(
            '/api/v1/views/run-curves', json=dict(run=run)).json()
        masses = curves['masses']
        assert {scale['component'] for scale in masses} == {'dark'}
        given[kind] = {scale['name']: scale for scale in masses}
    speed = {kind: given[kind]['v200c_dark'] for kind in given}
    assert speed['posterior']['unit'] == 'km s-1'
    for kind, value in dict(posterior=160, bootstrap=150, laplace=150).items():
        assert speed[kind]['value'] == pytest.approx(value, abs=0.6)
        assert speed[kind]['below'] == pytest.approx(41, abs=0.6)
        assert speed[kind]['above'] == pytest.approx(41, abs=0.6)
        concentration = given[kind]['c200c_dark']
        assert concentration['value'] == pytest.approx(10)
        assert concentration['below'] is concentration['above'] is None
        assert given[kind]['m200c_dark']['above'] > 0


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


def test_pieces_are_updated_and_their_comments_stay(client):
    path = client.post('/api/v1/pieces', json=dict(
        project='study', folder='psfs', name='beam')).json()
    # The comment of the template, which says what it is whatever its
    # values, stays; so do those of the user
    content = dict(type='moffat', alpha=1.2, beta=3)
    assert client.put(f'/api/v1/pieces/{path}', json=content).status_code \
        == 204
    assert client.get(f'/api/v1/pieces/{path}').json() == content
    assert client.get(f'/api/v1/files/{path}').text.startswith('# A PSF')
    client.put(f'/api/v1/files/{path}', content='# mine\n' + client.get(
        f'/api/v1/files/{path}').text, headers={'content-type': 'text/plain'})
    client.put(f'/api/v1/pieces/{path}', json=dict(content, beta=4))
    assert client.get(f'/api/v1/files/{path}').text.startswith('# mine')
    assert client.put('/api/v1/pieces/study/psfs/no.yaml', json=content) \
        .status_code == 404


def test_files_are_written_and_can_be_emptied(client):
    # E.g. notes cleared: no text writes an empty file
    path = 'study/README.md'
    headers = {'content-type': 'text/plain'}
    assert client.put(
        f'/api/v1/files/{path}', content='# notes\n',
        headers=headers).status_code == 204
    assert client.get(f'/api/v1/files/{path}').text == '# notes\n'
    assert client.put(
        f'/api/v1/files/{path}', content='', headers=headers).status_code \
        == 204
    assert client.get(f'/api/v1/files/{path}').text == ''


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
    assert response.status_code == 400
    assert "its rest" in response.json()['detail']
    lsf = client.post('/api/v1/views/lsf', json=dict(
        project='study', options=angstrom, rest='6562.8 Angstrom')).json()
    assert np.isclose(lsf['fwhm'], 299792.458 * 2.5 / 6562.8, rtol=1e-3)
    response = client.post('/api/v1/views/lsf', json=dict(
        project='study', options=angstrom, rest='6562.8'))
    assert response.status_code == 400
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
        assert response.status_code == 400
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
        assert response.status_code == 400
        assert message in response.json()['detail'], response.json()
    response = client.post('/api/v1/views/lsf', json=dict(
        project='study', options=dict(
            type='gauss', sigma='10 km/s'),
        step=0.001))
    assert response.status_code == 400
    assert "channels of 0.001 km/s" in response.json()['detail']


def test_each_type_of_component_is_given_with_its_parts(client):
    types = client.get('/api/v1/components').json()
    assert list(types)[:3] == [
        'line_thin_disk', 'line_thick_disk', 'line_cone']
    assert len(types) == 18 and 'dust_spheroid' in types
    # Each of a role and a shape, with their titles
    dust = types['dust_cone']
    assert (dust['role'], dust['role_title'], dust['shape'],
            dust['shape_title']) == ('dust', 'Dust', 'cone', 'Cone')
    # In the order people read them, with the heights of its traits,
    # and the options of its role in their places
    parts = [
        (part['option'], part['heights'])
        for part in types['line_thick_disk']['parts']]
    assert parts[:3] == [
        ('rnodes', None), ('rptraits', 'rhtraits'), ('vptraits', 'vhtraits')]
    assert ('lines', None) in parts and ('self_absorption', None) in parts
    assert [part['option'] for part in types['dust_cone']['parts']] == [
        'rnodes', 'rptraits', 'sptraits', 'law']
    # A type without traits takes none (a point: its kinematics and its
    # light)
    assert [part['option'] for part in types['continuum_point']['parts']] \
        == ['kinematics', 'bands']
    assert types['continuum_point']['traits'] == {}
    assert types['continuum_point']['directions'] == []


def test_the_traits_each_type_of_component_takes_are_given(client):
    takes = client.get('/api/v1/components').json()
    # A cone takes only some density traits, and flows out or around
    assert 'spiral' in takes['line_thin_disk']['traits']['rpt']
    assert 'spiral' not in takes['line_cone']['traits']['rpt']
    # A thin disk has no heights but the vertical equilibrium that it
    # does not draw, warps out of its plane, or speeds away from it; a
    # thick one has them; the equilibrium of the dispersion is no trait,
    # but the option equilibrium of a thick disk
    assert takes['line_thin_disk']['traits']['rht'] == ['equilibrium']
    assert 'equilibrium' in takes['line_thick_disk']['traits']['rht']
    assert 'equilibrium' not in takes['line_thick_disk']['traits']['dpt']
    for kind in ('vht', 'dht', 'zpt'):
        assert takes['line_thin_disk']['traits'][kind] == []
        assert takes['line_thick_disk']['traits'][kind]
    assert 'away' not in takes['line_thin_disk']['directions']
    assert 'away' in takes['line_thick_disk']['directions']
    assert set(takes['line_cone']['directions']) == {'tan', 'out'}
    assert takes['line_cone']['dispersion_directions'] == ['iso']
    assert 'mass' not in takes['continuum_spheroid']['traits']['vpt']


def test_the_parameters_of_a_galaxy_are_described(client):
    disk = dict(
        type='line_thin_disk', rnodes=[0, 2, 4],
        rptraits=dict(type='exponential'),
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'))
    info = client.post('/api/v1/parameters', json=dict(
        project='study', galaxy=dict(components=[disk]))).json()
    names = [p['name'] for p in info['parameters']]
    assert {'xpos', 'ypos', 'vsys', 'posa', 'incl', 'vpt_vt'} <= set(names)
    vsys = next(p for p in info['parameters'] if p['name'] == 'vsys')
    assert vsys['unit'] == 'km / s' and vsys['size'] == 1
    # Each with the option that makes it (see Galaxy.param_owners)
    owners = {p['name']: p['owner'] for p in info['parameters']}
    assert owners['vsys'] == ['components', 0]
    assert owners['vpt_vt'] == ['components', 0, 'vptraits', 0]
    assert info['problems'] == []
    # And its valid range, with the ends it leaves out
    rpt_s = next(p for p in info['parameters'] if p['name'] == 'rpt_s')
    assert rpt_s['range'] == dict(
        min=0, max=None, min_exclusive=True, max_exclusive=False)
    # The length of an arcsec at a distance of no parameters: from the
    # redshift, in the default cosmology (of a galaxy drawn alone); a
    # broken galaxy keeps it
    assert info['kpc_per_arcsec'] is None
    cosmological = dict(
        components=[disk], distance=dict(type='cosmological'), redshift=0.01)
    scale = DEFAULT.angular_diameter_distance(0.01) * KPC_PER_ARCSEC_MPC
    for galaxy in (cosmological, dict(cosmological, components=[
            dict(disk, name='gas'),
            dict(disk, name='stars', rnodes=[1, 2, 4])])):
        info = client.post('/api/v1/parameters', json=dict(
            project='study', galaxy=galaxy)).json()
        assert info['kpc_per_arcsec'] == pytest.approx(scale)
    # A galaxy of a band, seen in an image; one with problems
    band = dict(
        disk, type='continuum_thin_disk', vptraits=None, dptraits=None)
    assert client.post('/api/v1/parameters', json=dict(
        project='study', galaxy=dict(components=[band]))).json()['parameters']
    # A thick disk, which needs a line of sight with a depth axis
    thick = dict(
        disk, type='line_thick_disk', rptraits=dict(type='exponential'),
        rhtraits=dict(type='sech2', zmax=6))
    info = client.post('/api/v1/parameters', json=dict(
        project='study', galaxy=dict(components=[thick]))).json()
    assert 'rht_s' in [p['name'] for p in info['parameters']]
    assert info['problems'] == []
    info = client.post('/api/v1/parameters', json=dict(
        project='study',
        galaxy=dict(components=[dict(disk, rnodes=[1, 2, 4])])
    )).json()
    assert info['parameters'] == []
    assert info['problems'][0]['path'] == ['components', 0, 'rnodes']


def test_a_problem_in_a_part_of_a_galaxy_keeps_the_parameters_of_the_others(
        client):
    disk = dict(
        type='line_thin_disk', rnodes=[0, 2, 4],
        rptraits=dict(type='exponential'),
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'))
    galaxy = dict(
        components=[dict(disk, name='gas'), dict(disk, name='stars')],
        distance=dict(type='parameter'),
        mass=[dict(type='halo', name='halo', profile=dict(type='nfw')),
              dict(type='traced_disk', name='gas', component='gas')])
    whole = client.post('/api/v1/parameters', json=dict(
        project='study', galaxy=galaxy)).json()
    assert whole['problems'] == []
    # A part of the mass that follows no component: the galaxy is not
    # made, but its other parts are, each on its own, with the same
    # names and the paths of their options in the whole galaxy
    broken = dict(galaxy, mass=[galaxy['mass'][0], dict(
        galaxy['mass'][1], component='nowhere')])
    info = client.post('/api/v1/parameters', json=dict(
        project='study', galaxy=broken)).json()
    assert [p['path'][:2] for p in info['problems']] == [['mass', 1]]
    assert info['parameters'] == [
        p for p in whole['parameters'] if p['owner'] != ['mass', 1]]
    # A component with a problem: the other one, the distance and the
    # halo
    bad = dict(disk, name='stars', rnodes=[1, 2, 4])
    info = client.post('/api/v1/parameters', json=dict(
        project='study', galaxy=dict(galaxy, components=[
            galaxy['components'][0], bad]))).json()
    owners = {p['name']: p['owner'] for p in info['parameters']}
    assert owners['gas_vpt_vt'] == ['components', 0, 'vptraits', 0]
    assert owners['mass_halo_c'] == ['mass', 0]
    assert 'distance' in owners
    assert not any(name.startswith('stars_') for name in owners)


def test_a_galaxy_with_two_problems_in_its_mass_keeps_its_distance(client):
    # Only the problem of the halo is told; that of the traced disk is
    # found when it is made with its component. The bulge needs the
    # mass, so the distance is made with the mass that works.
    disk = dict(
        type='line_thin_disk', name='gas', rnodes=[0, 2, 4],
        rptraits=dict(type='exponential'),
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'))
    bulge = dict(
        type='continuum_jeans_spheroid', name='bulge', rmax=3,
        profile=dict(type='sersic'), shape=dict(type='flattened'),
        alignment='cylindrical')
    galaxy = dict(
        components=[disk, bulge], distance=dict(type='parameter'),
        mass=[
            dict(type='halo', name='halo', profile=dict(type='nfw'),
                 baryons=['gas']),
            dict(type='traced_disk', name='gas', component='gas',
                 vertical=dict(type='component', component='gas')),
            dict(type='traced_spheroid', name='bulge',
                 component='bulge')])
    info = client.post('/api/v1/parameters', json=dict(
        project='study', galaxy=galaxy)).json()
    assert [p['path'][:2] for p in info['problems']] == [['mass', 0]]
    owners = {p['name']: p['owner'] for p in info['parameters']}
    assert owners['distance'] == ['distance']
    assert owners['gas_vpt_vt'] == ['components', 0, 'vptraits', 0]
    assert any(owner[:2] == ['components', 1] for owner in owners.values())


def test_the_schema_of_the_configurations_is_served(client):
    schema = client.get('/api/v1/schema').json()
    assert {'psf', 'lsf'} <= set(schema['$defs'])


def make_older(root):
    """
    Make the project one of the version 31 of the format, with a galaxy
    as it was then: the clouds of a component without their type.
    """
    study = pathlib.Path(root, 'study')
    marker = study / 'gbkfit-project.yaml'
    yaml.dump(yaml.load(marker) | dict(version=31), marker)
    yaml.dump(dict(components=[dict(
        type='line_thick_disk', rnodes=[0, 1, 2],
        rptraits=dict(type='exponential'),
        rhtraits=dict(type='sech2', zmax=2),
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'), clouds=dict(cflux=0.01))]),
        study / 'galaxies/cloudy.yaml')


def test_a_project_of_an_older_gbkfit_is_updated_beside_a_copy(client, root):
    def files(folder):
        return {
            path.relative_to(folder): path.read_bytes()
            for path in folder.rglob('*') if path.is_file()}

    def problems(project):
        galaxy = client.get(f'/api/v1/pieces/{project}/galaxies/cloudy.yaml') \
            .json()
        return client.post('/api/v1/parameters', json=dict(
            project=project, galaxy=galaxy)).json()['problems']

    def migrated():
        return client.post('/api/v1/migrations', json=dict(path='study'))

    make_older(root)
    study = pathlib.Path(root, 'study')
    write_data(root)
    before = files(study)
    assert client.get('/api/v1/projects/study').json()['older']
    assert problems('study')
    assert migrated().json() == 'study_old'
    assert files(pathlib.Path(root, 'study_old')) == before
    assert not client.get('/api/v1/projects/study').json()['older']
    assert not problems('study')
    # Its copy is a project as it was, and is never written over
    assert client.get('/api/v1/projects').json() == ['study', 'study_old']
    assert client.get('/api/v1/projects/study_old').json()['older']
    assert migrated().status_code == 400
    make_older(root)
    assert migrated().json() == 'study_old_2'
    assert files(pathlib.Path(root, 'study_old')) == before
    # A workspace that is a project has its copy beside it too
    make_older(root)
    assert Workspace(str(study)).migrate_project('.') == '../study_old_3'


def test_nothing_is_written_in_a_project_of_an_older_gbkfit(
        client, root, setup):
    write_data(root)
    write_run(root, 'disk/1')
    make_older(root)
    study = pathlib.Path(root, 'study')
    before = sorted(study.rglob('*'))
    piece = '/api/v1/pieces/study/galaxies/disk.yaml'
    responses = [
        client.post('/api/v1/pieces', json=dict(
            project='study', folder='galaxies', name='new', content={})),
        client.put(piece, json=dict(components=[])),
        client.patch(piece, json=dict(name='new')),
        client.delete(piece),
        client.post('/api/v1/copies', json=dict(
            path='study/galaxies/disk.yaml')),
        client.put('/api/v1/files/study/README.md', content='notes'),
        client.post('/api/v1/uploads', params=dict(
            project='study', name='new.fits'), content=b'data'),
        client.delete('/api/v1/data/study/data/map.fits'),
        client.delete('/api/v1/runs/study/runs/disk/1'),
        client.post('/api/v1/jobs', json=dict(
            task='fit', options=dict(config=setup)))]
    for response in responses:
        assert response.status_code == 400, response.url
        assert 'older GBKFIT: update it first' in response.json()['detail']
    assert sorted(study.rglob('*')) == before


def test_a_project_that_cannot_be_updated_is_left_as_it_was(client, root):
    make_older(root)
    broken = pathlib.Path(root, 'study/setups/broken.yaml')
    broken.write_text('galaxies: [', encoding='utf-8')
    response = client.post('/api/v1/migrations', json=dict(path='study'))
    assert response.status_code == 400
    assert 'broken.yaml' in response.json()['detail']
    assert client.get('/api/v1/projects/study').json()['older']
    # (without a copy of it: it is as it was)
    assert os.listdir(root) == ['study']


def test_projects_are_renamed_and_deleted(client, root):
    response = client.patch('/api/v1/projects/study', json=dict(
        path='studies/ngc1313'))
    assert response.status_code == 200
    assert response.json()['pieces']['galaxies'] == ['disk']
    assert client.get('/api/v1/projects').json() == ['studies/ngc1313']
    client.post('/api/v1/projects', json=dict(path='other'))
    for path in ('other', 'other/inner', '.', '../out'):
        assert client.patch('/api/v1/projects/studies/ngc1313', json=dict(
            path=path)).status_code == 400, path
    assert client.patch('/api/v1/projects/nothing', json=dict(
        path='x')).status_code == 404
    # A workspace that is a project stays
    inner = Workspace(os.path.join(root, 'studies/ngc1313'))
    for change in (inner.delete_project, lambda p: inner.rename_project(p, 'x')):
        with pytest.raises(Invalid):
            change('.')
    assert client.delete('/api/v1/projects/other').status_code == 204
    assert not os.path.exists(os.path.join(root, 'other'))
    assert client.get('/api/v1/projects').json() == ['studies/ngc1313']


def test_folders_are_listed_and_files_of_data_described(client, root):
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CRVAL1=10, CDELT1=-1 / 3600, CUNIT1='deg',
        CTYPE2='DEC--TAN', CRVAL2=-30, CDELT2=1 / 3600, CUNIT2='deg',
        CTYPE3='VRAD', CRVAL3=0, CDELT3=10000, CUNIT3='m/s',
        CRPIX1=1, CRPIX2=1, CRPIX3=1,
        BUNIT='Jy/beam', BMAJ=3 / 3600, BMIN=2 / 3600, BPA=30, RMS=0.002))
    fits.writeto(
        pathlib.Path(root, 'study/data/cube.fits'),
        np.zeros((4, 3, 2), np.float32), header)
    pathlib.Path(root, 'study/data/notes.txt').write_text(
        'a cube', encoding='utf-8')
    folder = client.get('/api/v1/folders/study/data').json()
    assert folder['folders'] == []
    assert [(f['name'], f['data']) for f in folder['files']] == [
        ('cube.fits', True), ('notes.txt', False)]
    assert client.get('/api/v1/folders/study/none').status_code == 404
    (array,) = client.get('/api/v1/describe/study/data/cube.fits').json()
    assert array['shape'] == [2, 3, 4]
    assert array['axes'] == ['RA---TAN', 'DEC--TAN', 'VRAD']
    assert [abs(step) for step in array['step']] == pytest.approx([1, 1, 10])
    assert array['beam'] == pytest.approx(dict(bmaj=3, bmin=2, bpa=30))
    assert array['rms'] == 0.002
    assert array['problems'] == []
    assert client.get(
        '/api/v1/describe/study/setups/disk.yaml').status_code == 400
    # The header as it is in the file, of each HDU
    cards = client.get('/api/v1/header/study/data/cube.fits').json()['cards']
    assert any(card.startswith("BUNIT   = 'Jy/beam") for card in cards)
    assert client.get(
        '/api/v1/header/study/data/cube.fits?hdu=3').status_code == 404
    # Of velocities of no convention, the size of its pixels on the sky
    # alone, until one is given
    header['CTYPE3'] = 'VELO-HEL'
    fits.writeto(
        pathlib.Path(root, 'study/data/velo.fits'),
        np.zeros((4, 3, 2), np.float32), header)
    (array,) = client.get('/api/v1/describe/study/data/velo.fits').json()
    assert array['ambiguous_velocity']
    assert [abs(step) for step in array['step']] == pytest.approx([1, 1])
    (array,) = client.get(
        '/api/v1/describe/study/data/velo.fits',
        params=dict(spectral_convention='radio')).json()
    assert [abs(step) for step in array['step']] == pytest.approx([1, 1, 10])
    # (the library says which conventions it takes, at the option)
    (array,) = client.get(
        '/api/v1/describe/study/data/velo.fits',
        params=dict(spectral_convention='relativistic')).json()
    assert [problem['path'] for problem in array['problems']] == [
        ['spectral', 'convention']]
    # A medium given against the one the header states, at its option
    header['CTYPE3'] = 'VOPT'
    header['AIRORVAC'] = 'vac'
    fits.writeto(
        pathlib.Path(root, 'study/data/vopt.fits'),
        np.zeros((4, 3, 2), np.float32), header)
    (array,) = client.get(
        '/api/v1/describe/study/data/vopt.fits',
        params=dict(spectral_medium='air')).json()
    assert [problem['path'] for problem in array['problems']] == [
        ['spectral', 'medium']]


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
    assert response.status_code == 400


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


def test_a_galaxy_is_checked_at_the_values_of_its_parameters(client):
    # A Gaussian layer of a dispersion of 4 arcsec, cut at 4
    galaxy = dict(components=[dict(
        type='line_thick_disk', rnodes=[0, 5, 10],
        rptraits=[dict(type='exponential')],
        rhtraits=[dict(type='gauss', zmax=4)],
        vptraits=[dict(type='arctan', direction='tan')],
        dptraits=[dict(type='uniform')])])

    def problems(**properties):
        response = client.post('/api/v1/galaxies/check-values', json=dict(
            project='study', galaxy=galaxy, properties=properties))
        return response.json()
    assert problems(rht_s=1) == []
    [problem] = problems(rht_s=4)
    assert problem['severity'] == 'warning'
    assert problem['path'] == ['components', 0, 'rhtraits', 0, 'zmax']
    assert problem['message'] == (
        'the largest height cuts 32% of the density · raise it to 11 arcsec')
    # Values that are not valid are those of others to say
    assert problems(rht_s='wide') == []


def test_a_file_of_tables_alone_is_not_one_of_data(client, root):
    table = fits.BinTableHDU.from_columns([
        fits.Column(name='v', format='E', array=np.ones(3))])
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(
        pathlib.Path(root, 'study/data/table.fits'))
    response = client.get('/api/v1/describe/study/data/table.fits')
    assert response.status_code == 400
    assert response.json()['detail'] == 'no image or cube in it'


def test_an_observation_is_described_alone_without_data(client):
    # With the pieces it names, of the project: its problems at the
    # paths of its own options; it has no dataset, and gives its own
    # sampling
    def problems(observation):
        return client.post('/api/v1/observations/describe', json=dict(
            project='study', observation=observation)).json()['problems']
    assert problems(dict(type='pixel_brightness', size=[4, 5])) == []
    # Each at its option: here that of the channels, of a grid of its
    # own pixels
    [problem] = problems(dict(type='pixel_spectra', size=[4, 5]))
    assert problem['severity'] == 'error' and problem['path'] == ['spectral']
    assert problem['message'].startswith("needed without data")
    [problem] = problems(dict(
        type='pixel_brightness', size=[4, 5], dataset='map'))
    assert problem['severity'] == 'error' and 'dataset' in problem['message']
    assert problems(dict(
        type='pixel_brightness', size=[4, 5],
        instrument=dict(psf='nosuch'))) == [dict(
            severity='error', path=['instrument', 'psf'],
            message="the project has no piece 'nosuch' of psfs "
                    "(psfs/nosuch.yaml or .json)")]


def test_an_observation_without_a_sampling_takes_that_of_the_data(client):
    def described(observation):
        return client.post('/api/v1/observations/describe', json=dict(
            project='study', observation=observation)).json()
    # Neither pixels nor channels, on purpose: no problem
    cube = described(dict(type='pixel_spectra'))
    assert cube['problems'] == []
    assert set(cube['from_data']) == {
        'size', 'step', 'rpix', 'rval', 'rota', 'spectral'}
    # Its own problems stay
    [problem] = described(dict(
        type='pixel_spectra', instrument=dict(psf=dict(
            type='gauss', sigma=-1))))['problems']
    assert problem['path'] == ['instrument', 'psf', 'sigma']
    # One with a sampling of its own takes nothing from the data
    assert described(dict(
        type='pixel_brightness', size=[4, 5]))['from_data'] == []
    # A piece by name
    assert described('image') == dict(
        problems=[], from_data=[], missing_values=False)


def test_an_observation_says_if_its_model_can_have_missing_values(client):
    def missing(**options):
        return client.post('/api/v1/observations/describe', json=dict(
            project='study', observation=options)).json()['missing_values']
    # The velocity of a pixel without light; with or without pixels
    maps = dict(
        type='pixel_moments', orders=[1],
        spectral=dict(step=10, convention='radio'))
    assert missing(**maps) is True
    assert missing(**maps, size=[8, 8]) is True
    assert missing(type='pixel_spectra') is False
    # Unknown, of one that cannot be made
    assert missing(type='pixel_moments', orders=[1]) is None


def test_a_part_of_observations_is_described(client):
    def describe(family, part):
        return client.post('/api/v1/observations/parts/describe', json=dict(
            project='study', family=family, part=part)).json()
    assert describe('psf', dict(type='gauss', sigma=1.5)) == dict(
        problems=[], widths=None)
    assert describe('noise', dict(type='gauss', rms=0.01))['problems'] == []
    [problem] = describe('psf', dict(type='gauss', sigma=-2))['problems']
    assert (problem['severity'], problem['path']) == ('error', ['sigma'])
    assert problem['message'].startswith('must be greater than 0')
    # An LSF with the units of its widths, which tell what it needs to
    # be drawn (a rest, of Angstrom; the width of the channels, of the
    # Hanning smoothing's channels); none of one with an error
    assert describe('lsf', dict(type='gauss', sigma='15 km/s')) == dict(
        problems=[], widths=[dict(unit='km s-1', kind='velocity')])
    lsf = dict(type='convolution', lsfs=[
        dict(type='gauss', fwhm='2 Angstrom'), dict(type='hanning')])
    assert describe('lsf', lsf)['widths'] == [
        dict(unit='Angstrom', kind='wavelength'),
        dict(unit='pix', kind='pixels')]
    assert describe('lsf', dict(type='gauss', sigma='2 arcsec'))[
        'widths'] is None


def test_the_kinds_of_fitters_say_what_they_are_and_give(client):
    kinds = {k['type']: k for k in client.get('/api/v1/fitters').json()}
    emcee = kinds['emcee']
    assert (emcee['family'], emcee['family_title'], emcee['gives']) == (
        'mcmc', 'MCMC', ['posterior'])
    assert emcee['batches'] is True
    assert {'prior', 'width'} <= set(emcee['properties'])
    assert kinds['scipy.least_squares']['needs'] == ['residuals']
    assert kinds['nautilus']['min_free'] == 2
    # Multi-start takes the properties of the optimizer it runs
    assert kinds['multistart']['properties'] is None
    # By family, the quickest first
    families = [k['family'] for k in kinds.values()]
    assert families.index('least_squares') < families.index('nested')


def test_a_fitter_is_described(client):
    def problems(fitter):
        return client.post('/api/v1/fitters/describe', json=dict(
            project='study', fitter=fitter)).json()
    assert problems(dict(type='emcee', nwalkers=32, nsteps=100)) == []
    [problem] = problems(dict(type='emcee', nsteps=0))
    assert (problem['severity'], problem['path']) == ('error', ['nsteps'])
    # A problem of two options, at the one that fixes it
    [problem] = problems(dict(type='emcee', nsteps=100, burnin=200))
    assert problem['path'] == ['burnin']
    assert problem['message'].endswith('must be below nsteps (100); it is 200')


def test_a_cube_of_wavelengths_is_described_in_velocities_of_a_rest(
        client, root):
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-0.2 / 3600, CUNIT1='deg',
        CTYPE2='DEC--TAN', CDELT2=0.2 / 3600, CUNIT2='deg',
        CTYPE3='AWAV', CRVAL3=6600, CDELT3=1.25, CUNIT3='Angstrom',
        CRPIX3=1) | SKY_REFERENCES)
    fits.writeto(
        pathlib.Path(root, 'study/data/ifu.fits'),
        np.zeros((4, 3, 2), np.float32), header)
    # Without a rest, the size of its pixels on the sky alone, and the
    # problem of its axis
    (array,) = client.get('/api/v1/describe/study/data/ifu.fits').json()
    assert array['step'] == pytest.approx([0.2, 0.2])
    assert array['problems'] == [dict(
        severity='error', path=['spectral', 'rest'],
        message='AWAV axis: rest missing')]
    assert array['rest'] is None
    (array,) = client.get(
        '/api/v1/describe/study/data/ifu.fits',
        params=dict(spectral_rest='6562.8 Angstrom')).json()
    assert array['problems'] == [] and array['rest'] == '6562.8 Angstrom'
    assert [abs(step) for step in array['step']] == pytest.approx(
        [0.2, 0.2, 299792.458 * 1.25 / 6562.8], rel=1e-3)
    # An axis of a type FITS does not define, as CALIFA writes: what it
    # is is said, never taken from its name
    header['CTYPE3'] = 'WAVELENGTH'
    fits.writeto(
        pathlib.Path(root, 'study/data/califa.fits'),
        np.zeros((4, 3, 2), np.float32), header)
    rest = dict(spectral_rest='6562.8 Angstrom')
    (array,) = client.get(
        '/api/v1/describe/study/data/califa.fits', params=rest).json()
    assert array['problems'] == [dict(
        severity='error', path=['spectral', 'kind'],
        message="CTYPE3 'WAVELENGTH' not FITS")]
    (array,) = client.get(
        '/api/v1/describe/study/data/califa.fits',
        params=rest | dict(spectral_kind='air_wavelength')).json()
    assert array['problems'] == []
    assert abs(array['step'][2]) == pytest.approx(
        299792.458 * 1.25 / 6562.8, rel=1e-3)
    assert client.get(
        '/api/v1/describe/study/data/califa.fits',
        params=dict(spectral_kind='WAVELENGTH')).status_code == 422
    # The rest of a header, as a radio cube of velocities states it
    radio = fits.Header(dict(
        CTYPE1='RA---SIN', CDELT1=-2 / 3600, CUNIT1='deg',
        CTYPE2='DEC--SIN', CDELT2=2 / 3600, CUNIT2='deg',
        CTYPE3='VRAD', CRVAL3=1000, CDELT3=4000, CUNIT3='m/s', CRPIX3=1,
        RESTFRQ=1.420405752e9, SPECSYS='BARYCENT') | SKY_REFERENCES)
    fits.writeto(
        pathlib.Path(root, 'study/data/radio.fits'),
        np.zeros((4, 3, 2), np.float32), radio)
    (array,) = client.get('/api/v1/describe/study/data/radio.fits').json()
    assert array['rest'] == '1.420406 GHz'


def test_the_header_of_an_hdu_by_its_index_or_name(client, root):
    # By default, the first with data: here the extension after an
    # empty primary HDU
    fits.HDUList([
        fits.PrimaryHDU(), fits.ImageHDU(
            np.zeros((2, 2), np.float32), fits.Header(dict(BUNIT='K')),
            name='SCI')]).writeto(pathlib.Path(root, 'study/data/ext.fits'))

    def cards(**params):
        return client.get(
            '/api/v1/header/study/data/ext.fits', params=params)
    assert "EXTNAME = 'SCI     '" in ' '.join(cards().json()['cards'])
    assert cards(hdu='SCI').json() == cards().json() == cards(hdu=1).json()
    assert cards(hdu=0).json()['cards'][0].startswith('SIMPLE')
    assert cards(hdu='ERR').status_code == 404
    assert client.get('/api/v1/header/../outside.fits').status_code in (
        400, 404)
    assert client.get(
        '/api/v1/header/study/data/%2E%2E/%2E%2E/%2E%2E/x.fits'
    ).status_code == 400


def test_a_stated_unit_replaces_bunit_and_the_grid_its_references(
        client, root):
    # A BUNIT that is not a unit, as LVHIS writes it, and no CRPIXn
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CRVAL1=10, CDELT1=-1 / 3600, CUNIT1='deg',
        CTYPE2='DEC--TAN', CRVAL2=-30, CDELT2=1 / 3600, CUNIT2='deg',
        BUNIT='JY/BEAM', BMAJ=3 / 3600, BMIN=2 / 3600, BPA=30))
    fits.writeto(
        pathlib.Path(root, 'study/data/map.fits'),
        np.zeros((3, 2), np.float32), header)

    def problems(**params):
        (array,) = client.get(
            '/api/v1/describe/study/data/map.fits', params=params).json()
        return [(p['path'], p['message']) for p in array['problems']]
    assert problems() == [
        (['rpix'], 'CRPIX1 missing'), (['rpix'], 'CRPIX2 missing'),
        (['unit'], "BUNIT 'JY/BEAM' invalid")]
    assert problems(unit='Jy/beam', stated=['rpix', 'rval']) == []
    assert problems(unit='Jy/bm', stated=['rpix', 'rval']) == [
        (['unit'], "unit 'Jy/bm' invalid")]


def test_the_text_of_a_piece_is_that_a_project_writes(client):
    content = dict(
        type='pixel_moments',
        moment0=dict(data=dict(file='data/m0.fits', hdu='SCI'), unit='K'),
        rpix=[10.5, 12.0])
    response = client.post('/api/v1/piece-text', json=dict(content=content))
    assert response.status_code == 200
    assert response.text == config_text(content)
    assert response.text.splitlines() == [
        'type: pixel_moments', 'moment0:',
        '  data: {file: data/m0.fits, hdu: SCI}', '  unit: K',
        'rpix: [10.5, 12.0]']


def wait(client, job):
    """Return a job once it ends."""
    for _ in range(600):
        job = client.get(f"/api/v1/jobs/{job['id']}").json()
        if job['state'] not in ('queued', 'running'):
            return job
        time.sleep(0.1)
    raise AssertionError(f"the job {job['id']} does not end")


def test_a_preview_of_prep_is_kept_and_its_preparation_recorded(
        client, root):
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600) | SKY_REFERENCES)
    folder = pathlib.Path(root, 'study/data')
    fits.writeto(
        folder / 'image.fits',
        np.arange(12, dtype=np.float32).reshape(3, 4), header)
    options = dict(
        file_d='study/data/image.fits', file_e=None, file_m=None,
        roi_spat=[1, 3, 0, 3], clip_min=None, clip_max=None,
        ccl_lcount=None, ccl_pcount=None, ccl_lratio=None,
        sclip_sigma=None, sclip_iters=5, minify=False, nanpad=None,
        dtype='float32', output_dir='study/data')
    job = wait(client, client.post('/api/v1/jobs', json=dict(
        task='prep_pixel_brightness', options=options, preview=True)).json())
    assert job['state'] == 'complete' and job['preview']
    # Its files stay apart, out of the listing of the folder
    preview = job['files']['file_d']
    assert preview.startswith('study/data/.prep-')
    assert fits.getdata(pathlib.Path(root, preview)).shape == (3, 2)
    assert [f['name'] for f in client.get(
        '/api/v1/folders/study/data').json()['files']] == ['image.fits']
    kept = client.post(f"/api/v1/jobs/{job['id']}/keep").json()
    assert not kept['preview']
    assert kept['files'] == dict(file_d='study/data/prep_image.fits')
    assert not pathlib.Path(root, preview).exists()
    # Kept once
    assert client.post(
        f"/api/v1/jobs/{job['id']}/keep").status_code == 400
    record = client.get(
        '/api/v1/preparations/study/data/prep_image.fits').json()
    assert record['task'] == 'prep_pixel_brightness'
    assert record['options']['file_d'] == 'study/data/image.fits'
    assert record['options']['roi_spat'] == [1, 3, 0, 3]
    assert 'output_dir' not in record['options']
    assert record['files'] == kept['files']
    assert client.get(
        '/api/v1/preparations/study/data/image.fits').json() is None
    # The record follows the project as it moves
    client.patch('/api/v1/projects/study', json=dict(path='moved'))
    record = client.get(
        '/api/v1/preparations/moved/data/prep_image.fits').json()
    assert record['options']['file_d'] == 'moved/data/image.fits'


def test_previews_not_kept_are_removed_as_newer_ones_end(client, root):
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600) | SKY_REFERENCES)
    fits.writeto(
        pathlib.Path(root, 'study/data/image.fits'),
        np.ones((3, 4), np.float32), header)
    jobs = [wait(client, client.post('/api/v1/jobs', json=dict(
        task='prep_pixel_brightness', preview=True, options=dict(
            file_d='study/data/image.fits', file_e=None, file_m=None,
            roi_spat=None, clip_min=clip, clip_max=None, ccl_lcount=None,
            ccl_pcount=None, ccl_lratio=None, sclip_sigma=None,
            sclip_iters=5, minify=False, nanpad=None, dtype='float32',
            output_dir='study/data'))).json())
        for clip in range(4)]
    first = client.get(f"/api/v1/jobs/{jobs[0]['id']}").json()
    assert first['files'] is None
    assert not pathlib.Path(root, jobs[0]['files']['file_d']).exists()
    assert all(pathlib.Path(root, job['files']['file_d']).exists()
               for job in jobs[1:])
    assert client.post(
        f"/api/v1/jobs/{jobs[0]['id']}/keep").status_code == 400
    assert client.post('/api/v1/jobs', json=dict(
        task='fit', preview=True,
        options=dict(config='study/setups/disk.yaml'))).status_code == 400


def test_files_of_data_are_deleted_unless_the_project_names_them(
        client, root):
    folder = pathlib.Path(root, 'study/data')
    fits.writeto(folder / 'used.fits', np.ones((3, 4), np.float32))
    fits.writeto(folder / 'free.fits', np.ones((3, 4), np.float32))
    client.post('/api/v1/pieces', json=dict(
        project='study', folder='datasets', name='image', content=dict(
            type='pixel_brightness', data='data/used.fits')))
    response = client.delete('/api/v1/data/study/data/used.fits')
    assert response.status_code == 400
    assert 'datasets/image.yaml' in response.json()['detail']
    assert client.delete(
        '/api/v1/data/study/data/free.fits').status_code == 204
    assert not (folder / 'free.fits').exists()
    assert client.delete(
        '/api/v1/data/study/data/free.fits').status_code == 404
    # Only files of data of the folder data of a project
    assert client.delete(
        '/api/v1/data/study/datasets/image.yaml').status_code == 400


def test_files_of_data_are_imported_and_uploaded_into_a_project(client, root):
    survey = pathlib.Path(root, 'survey')
    for name, value in (('cube.fits', 0), ('other/cube.fits', 1)):
        (survey / name).parent.mkdir(parents=True, exist_ok=True)
        fits.writeto(survey / name, np.full((2, 2, 2), value, np.float32))

    def imported(path):
        return client.post('/api/v1/imports', json=dict(
            project='study', path=path)).json()

    assert imported('survey/cube.fits') == 'study/data/cube.fits'
    assert pathlib.Path(root, 'study/data/cube.fits').read_bytes() \
        == (survey / 'cube.fits').read_bytes()
    # The same file again is the copy it has; another of its name gets
    # a number, and a file of the project stays where it is
    assert imported('survey/cube.fits') == 'study/data/cube.fits'
    assert imported('survey/other/cube.fits') == 'study/data/cube-2.fits'
    assert imported('study/data/cube-2.fits') == 'study/data/cube-2.fits'

    def uploaded(name, content):
        return client.post(
            '/api/v1/uploads', params=dict(project='study', name=name),
            content=content)

    assert uploaded('sent.fits', b'SIMPLE').json() == 'study/data/sent.fits'
    assert uploaded('sent.fits', b'SIMPLE').json() == 'study/data/sent.fits'
    assert uploaded('sent.fits', b'OTHER').json() == 'study/data/sent-2.fits'
    assert uploaded('../sent.fits', b'').status_code == 400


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


def test_one_map_of_an_array_of_several_is_described_and_viewed(
        client, root):
    # Maps of three lines in one array, named by the header, as MaNGA
    # writes them
    values = np.arange(36, dtype=np.float32).reshape(3, 3, 4)
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600, C1='OII-3727', C2='Ha-6564', BUNIT='km/s'
    ) | SKY_REFERENCES)
    fits.writeto(pathlib.Path(root, 'study/data/lines.fits'), values, header)
    path = 'study/data/lines.fits'
    [array] = client.get(f'/api/v1/describe/{path}').json()
    assert array['planes'] == ['OII-3727', 'Ha-6564', '']
    assert array['shape'] == [4, 3, 3] and array['problems']
    # One of them: a map
    [array] = client.get(
        f'/api/v1/describe/{path}', params=dict(plane=1)).json()
    assert array['shape'] == [4, 3] and array['problems'] == []
    assert array['planes'] == ['OII-3727', 'Ha-6564', '']
    for plane in (1, 2):
        header, data = frames.decode(client.get(
            f'/api/v1/views/channel/{path}',
            params=dict(hdu=0, channel=0, plane=plane)).content)
        np.testing.assert_array_equal(
            frames.arrays(header, data)[0], values[plane])
    # A dataset of it
    assert client.post('/api/v1/datasets/check', json=dict(
        project='study', dataset=dict(
            type='pixel_moments', moment1=dict(
                data=dict(file='data/lines.fits', plane=1),
                error=1)))).json() == []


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
        project='study', dataset=cube, channels=[4, 11])).status_code == 400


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
        json=request | dict(item='moment0')).status_code == 400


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


@pytest.mark.parametrize('errors', [True, False])
def test_the_maps_of_a_wrong_model_do_not_look_like_the_data(errors):
    # Data of a line of 20 at 20 km/s, with noise of 1, in three pixels.
    # A model with the line there, at 70 km/s, and with next to none: in
    # the mask of the data, all three were at 20 km/s
    velocities = np.arange(0.0, 110, 10)
    values = np.random.default_rng(3).normal(0, 1, (11, 12, 12))
    values[1:4, 0, :3] += 20
    model = np.full((11, 12, 12), 1e-3)
    model[1:4, 0, 0] = model[6:9, 0, 1] = 20
    noise = np.ones_like(values) if errors else prep.noise_errors(values)
    # (of voxels left out of the data, the errors are not known)
    noise[5:, :, :] = np.nan
    signal = np.zeros(values.shape, bool)
    signal[1:4, 0, :3] = True
    maps = model_moments_of(model, velocities, signal, noise)
    np.testing.assert_allclose(
        maps['velocity'][0, :3], [20, 70, np.nan], atol=0.1)
    np.testing.assert_allclose(
        maps['dispersion'][0, :2], [8.2, 8.2], atol=0.1)
    # Its flux says how faint it is; off the pixels of the data, nothing
    assert maps['flux'][0, 2] < 0.1
    assert np.isnan(maps['flux'][1:]).all()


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


def test_a_job_prepares_a_cube_into_the_project(client, root):
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600, CTYPE3='VRAD', CDELT3=10000, CUNIT3='m/s',
        CRVAL3=0, CRPIX3=1) | SKY_REFERENCES)
    values = np.full((5, 3, 4), -1, np.float32)
    values[2] = 1
    fits.HDUList([fits.PrimaryHDU(values, header), fits.ImageHDU(
        np.ones_like(values), name='STAT')]).writeto(
            pathlib.Path(root, 'study/data/cube.fits'))

    def prepare(clip_min):
        job = client.post('/api/v1/jobs', json=dict(
            task='prep_pixel_spectra', options=dict(
                file_d='study/data/cube.fits',
                file_e=dict(file='study/data/cube.fits', hdu='STAT'),
                error_kind='variance', file_m=None, roi_spat=None, roi_spec=None,
                clip_min=clip_min, clip_max=None, ccl_lcount=None,
                ccl_pcount=None, ccl_lratio=None, sclip_sigma=None,
                sclip_iters=None, minify=False, nanpad=None,
                dtype='float32', output_dir='study/data'))).json()
        for _ in range(600):
            job = client.get(f"/api/v1/jobs/{job['id']}").json()
            if job['state'] not in ('queued', 'running'):
                break
            time.sleep(0.1)
        assert job['state'] == 'complete', job['output']
        return job['files']
    assert prepare(0) == dict(
        file_d='study/data/prep_cube.fits',
        file_e='study/data/prep_cube_error.fits')
    prepared = fits.getdata(pathlib.Path(root, 'study/data/prep_cube.fits'))
    assert np.isnan(prepared[0]).all() and (prepared[2] == 1).all()
    # Prepared again, the same files are kept; others are numbered
    assert prepare(0)['file_d'] == 'study/data/prep_cube.fits'
    assert prepare(None)['file_d'] == 'study/data/prep_cube-2.fits'
    assert sorted(os.listdir(pathlib.Path(root, 'study/data'))) == [
        'cube.fits', 'prep_cube-2.fits', 'prep_cube-2.json',
        'prep_cube.fits', 'prep_cube.json', 'prep_cube_error-2.fits',
        'prep_cube_error.fits']
    # How each was prepared is recorded
    record = client.get(
        '/api/v1/preparations/study/data/prep_cube-2.fits').json()
    assert record['options']['clip_min'] is None
    assert record['options']['file_e'] == dict(
        file='study/data/cube.fits', hdu='STAT')
    assert record['files'] == dict(
        file_d='study/data/prep_cube-2.fits',
        file_e='study/data/prep_cube_error-2.fits')
    # Its record goes with it, and names no file in use
    assert client.delete(
        '/api/v1/data/study/data/prep_cube-2.fits').status_code == 204
    assert not pathlib.Path(root, 'study/data/prep_cube-2.json').exists()
    assert client.delete(
        '/api/v1/data/study/data/cube.fits').status_code == 204


def test_a_job_prepares_a_flux_map_into_the_project(client, root):
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600) | SKY_REFERENCES)
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    fits.PrimaryHDU(values, header).writeto(
        pathlib.Path(root, 'study/data/image.fits'))
    job = client.post('/api/v1/jobs', json=dict(
        task='prep_pixel_brightness', options=dict(
            file_d='study/data/image.fits', file_e=None, file_m=None,
            roi_spat=[1, 3, 0, 3], clip_min=2, clip_max=None,
            ccl_lcount=None, ccl_pcount=None, ccl_lratio=None,
            sclip_sigma=None, sclip_iters=5, minify=False, nanpad=None,
            dtype='float32', output_dir='study/data'))).json()
    for _ in range(600):
        job = client.get(f"/api/v1/jobs/{job['id']}").json()
        if job['state'] not in ('queued', 'running'):
            break
        time.sleep(0.1)
    assert job['state'] == 'complete', job['output']
    assert job['files'] == dict(file_d='study/data/prep_image.fits')
    prepared = fits.getdata(pathlib.Path(root, 'study/data/prep_image.fits'))
    assert prepared.shape == (3, 2) and np.isnan(prepared[0, 0])
    assert prepared[2, 1] == 10


def test_a_job_prepares_moment_maps_with_one_mask(client, root):
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600) | SKY_REFERENCES)
    flux = np.ones((4, 5), np.float32)
    velocity = np.full((4, 5), 100, np.float32)
    velocity[0, 0] = np.nan
    velocity[3, 4] = 900
    folder = pathlib.Path(root, 'study/data')
    fits.writeto(folder / 'mom0.fits', flux, header)
    fits.HDUList([fits.PrimaryHDU(velocity, header), fits.ImageHDU(
        np.ones_like(velocity), name='ERR')]).writeto(folder / 'mom1.fits')
    job = client.post('/api/v1/jobs', json=dict(
        task='prep_pixel_moments', options=dict(
            file_d=['study/data/mom0.fits', 'study/data/mom1.fits'],
            file_e=[None, dict(file='study/data/mom1.fits', hdu='ERR')],
            file_m=None, roi_spat=None, clip_min=None,
            clip_max=[None, 500], ccl_lcount=None, ccl_pcount=None,
            ccl_lratio=None, sclip_sigma=[None, None], sclip_iters=5,
            minify=False, nanpad=None, dtype='float32',
            output_dir='study/data'))).json()
    for _ in range(600):
        job = client.get(f"/api/v1/jobs/{job['id']}").json()
        if job['state'] not in ('queued', 'running'):
            break
        time.sleep(0.1)
    assert job['state'] == 'complete', job['output']
    assert job['files'] == dict(
        file_d=['study/data/prep_mom0.fits', 'study/data/prep_mom1.fits'],
        file_e=[None, 'study/data/prep_mom1_error.fits'])
    for name in ['prep_mom0.fits', 'prep_mom1.fits']:
        record = client.get(f'/api/v1/preparations/study/data/{name}').json()
        assert record['files'] == job['files']
    # A pixel left out of one map, as NaN or out of its range, is left
    # out of all
    prepared = fits.getdata(folder / 'prep_mom0.fits')
    assert np.isnan(prepared[0, 0]) and np.isnan(prepared[3, 4])
    assert np.isfinite(prepared).sum() == 18


def test_dust_dims_a_galaxy_in_its_band(client):
    # Of an extinction law, stars of a continuum are dimmed at V, or in
    # the first of their bands: less in the infrared
    shape = dict(
        loose=False, tilted=False, rnodes=[0, 2, 4, 6, 8],
        rptraits=dict(type='exponential'),
        rhtraits=dict(type='gauss', zmax=2))
    stars = shape | dict(type='continuum_thick_disk', name='stars')
    dust = shape | dict(
        type='dust_thick_disk', name='dust', law=dict(type='ccm'))
    properties = {
        f'{name}_{key}': value for name in ('stars', 'dust')
        for key, value in dict(
            xpos=0, ypos=0, posa=0, incl=80, rpt_a=1, rpt_s=2,
            rht_s=0.3).items()}

    def light(**bands):
        _, maps = render(client, dict(
            components=[stars | bands, dust]), properties=properties, size=32)
        return np.nansum(maps['light'])
    red = dict(name='K', wavelength='2.2 um')
    green = dict(name='V', wavelength='0.55 um')
    assert light() == pytest.approx(light(bands=[green, red]))
    assert light(bands=[red, green]) > 1.2 * light()


def test_a_galaxy_gives_the_scales_of_its_halos(client):
    galaxy = dict(distance=dict(type='parameter'), mass=[dict(
        type='halo', name='dark', profile=dict(
            type='nfw', parameterisation='velocity_concentration'))])
    header, _ = render(client, galaxy, properties=dict(
        distance=10, mass_dark_v=150, mass_dark_c=10), size=64)
    scales = {scale['name']: scale for scale in header['masses']}
    assert scales['v200c_dark']['value'] == pytest.approx(150)
    assert scales['v200c_dark']['component'] == 'dark'
    assert scales['v200c_dark']['within'] is None
    assert scales['r200c_dark']['value'] \
        == pytest.approx(10 * scales['rs_dark']['value'])
    assert scales['m200c_dark']['unit'] == 'solMass'


def test_a_galaxy_gives_the_masses_that_follow_its_components(client):
    # Of gas of a density 5 exp(-R / 2) (R in arcsec, to 8) in the units
    # of the data, 1e6 Msun/kpc^2 for each: within its last ring, its
    # largest radius
    galaxy = dict(
        components=[dict(
            type='line_thin_disk', name='gas', loose=False, tilted=False,
            rnodes=dict(max=8, sep=0.05),
            rptraits=dict(type='exponential'),
            vptraits=dict(type='arctan', direction='tan'),
            dptraits=dict(type='uniform'))],
        distance=dict(type='parameter'),
        mass=[dict(
            type='traced_disk', name='hi', component='gas',
            vertical=dict(type='thin'))])
    gas = dict(
        xpos=0, ypos=0, posa=0, incl=40, vsys=0, rpt_a=5, rpt_s=2, vpt_rt=1,
        vpt_vt=100, dpt_a=10)
    header, _ = render(client, galaxy, size=64, properties=dict(
        distance=10, mass_hi_upsilon=1e6,
        **{f'gas_{name}': value for name, value in gas.items()}))
    (scale,) = header['masses']
    assert (scale['component'], scale['name'], scale['within']) == (
        'hi', 'mass_hi', 8)
    kpc = 10e3 * np.radians(1 / 3600)
    assert scale['unit'] == 'solMass'
    assert scale['value'] == pytest.approx(
        5e6 * 2 * np.pi * (2 * kpc) ** 2 * (1 - 5 * np.exp(-4)), rel=1e-3)


def test_a_galaxy_says_which_components_its_mass_moves(client):
    # Not a disk of a rotation of its own, whatever holds its thickness;
    # none is known of a galaxy that is not whole
    def disk(name, **velocity):
        return dict(
            type='line_thin_disk', name=name, loose=False, tilted=False,
            rnodes=[0, 1, 2], rptraits=dict(type='exponential'),
            vptraits=velocity, dptraits=dict(type='uniform'))

    def moved(*components):
        galaxy = dict(
            components=list(components), distance=dict(type='parameter'),
            mass=[dict(type='halo', name='dark', profile=dict(type='nfw'))])
        return client.post('/api/v1/parameters', json=dict(
            project='study', galaxy=galaxy)).json()['moved_by_mass']
    own = disk('gas', type='arctan', direction='tan')
    assert moved(own, disk('stars', type='mass')) == [1]
    assert moved(own) == []
    assert moved(own, disk('stars', type='nothing')) is None


def test_a_galaxy_of_mass_alone_is_described_and_drawn(client):
    # Its rotation curve is fitted; it emits no light
    galaxy = dict(distance=dict(type='parameter'), mass=[dict(
        type='disk', name='disk', surface=dict(type='exponential'),
        vertical=dict(type='thin'))])
    info = client.post('/api/v1/parameters', json=dict(
        project='study', galaxy=galaxy)).json()
    assert {p['name'] for p in info['parameters']} == {
        'distance', 'mass_disk_log_m', 'mass_disk_rd'}
    assert info['problems'] == [] and info['whole']
    # Its curves, those of its mass, to 30 kpc; no maps
    header, maps = render(client, galaxy, properties=dict(
        distance=10, mass_disk_log_m=10, mass_disk_rd=3), size=64)
    assert maps == {}
    curves = header['curves']
    assert {'vcirc', 'vcirc_disk', 'mass'} <= set(curves)
    kpc = 10e3 * np.pi / 648000
    assert np.isclose(curves['radius'][-1] * kpc, 30)
    assert max(curves['vcirc']) > 50
    # Its light, in 3d, is nothing to see
    response = client.post('/api/v1/views/galaxy-volume', json=dict(
        project='study', galaxy=galaxy, size=32))
    assert response.status_code == 400
    assert 'no component that emits light' in response.text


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


def render(client, galaxy, **request):
    """The header and the maps (by name) of a render of a galaxy."""
    response = client.post('/api/v1/views/galaxy', json=dict(
        project='study', galaxy=galaxy) | request)
    assert response.status_code == 200, response.text
    header, data = frames.decode(response.content)
    maps = dict(zip(
        [info['name'] for info in header['arrays']],
        frames.arrays(header, data), strict=True))
    return header, maps


# A rotating gas disk and a stellar disk in a band
RENDERED = dict(components=[
    dict(type='line_thin_disk', name='gas', rnodes=dict(max=10, sep=2),
         rptraits=dict(type='exponential'),
         vptraits=dict(type='arctan', direction='tan'),
         dptraits=dict(type='uniform')),
    dict(type='continuum_thin_disk', name='stars', rnodes=[0, 2, 4, 6, 8],
         rptraits=dict(type='exponential'))])


def test_a_render_takes_keys_that_select_elements(client):
    # A warp whose inner rings are tied to another disk (keys with
    # slices and ties, as in parameter files), the elements of a vector
    # each given once
    warped = copy.deepcopy(RENDERED)
    warped['components'][0]['tilted'] = True
    _, sliced = render(client, warped, properties={
        'gas_vpt_vt': 200, 'stars_posa': 30, 'gas_posa[0:3]': 'stars_posa',
        'gas_posa[3:]': 40}, size=32)
    _, plain = render(client, warped, properties=dict(
        gas_vpt_vt=200, stars_posa=30, gas_posa=[30, 30, 30, 40, 40, 40]),
        size=32)
    for name in plain:
        np.testing.assert_array_equal(sliced[name], plain[name])


def test_a_galaxy_is_rendered_as_it_is_built(client):
    header, maps = render(
        client, RENDERED, properties=dict(gas_vpt_vt=200, gas_posa=0),
        size=64)
    assert {'light', 'velocity', 'dispersion', 'gas/light', 'gas/velocity',
            'stars/light'} <= set(maps)
    assert 'stars/velocity' not in maps
    assert maps['light'].shape == (64, 64)
    # The field holds the largest radius (10 arcsec, with a margin)
    assert header['size'] * header['step'] > 20
    # Its light is that of both disks, and it rotates about its centre
    np.testing.assert_allclose(
        maps['light'], maps['gas/light'] + maps['stars/light'], rtol=1e-5)
    velocity = maps['velocity']
    assert np.nanmax(velocity) > 50
    np.testing.assert_allclose(
        np.nanmax(velocity), -np.nanmin(velocity), rtol=0.05)
    # Its curves: the rotation and the dispersion of the gas disk
    curves = header['curves']
    assert len(curves['rotation_gas']) == len(curves['radius'])
    assert curves['rotation_gas'][-1] > 100
    assert header['problems'] == []


# A rotating spheroid of stars in a band
BULGE = dict(
    type='continuum_spheroid', name='bulge', profile=dict(type='sersic'),
    rmax=6, rnodes=[0, 6], vptraits=dict(type='uniform', direction='tan'),
    dptraits=dict(type='uniform'))


@pytest.mark.parametrize('galaxy, name', [
    (dict(components=RENDERED['components'] + [BULGE]), 'bulge'),
    (dict(components=[{k: v for k, v in BULGE.items() if k != 'name'}]),
     'component0')])
def test_moving_stars_are_rendered_with_their_velocities(
        client, galaxy, name):
    # Of a cube of the velocities of the stars, LOSVD; beside gas and
    # still stars, or alone, without a name
    prefix = '' if name == 'component0' else f'{name}_'
    _, maps = render(
        client, galaxy, properties={
            f'{prefix}vpt_vt': 150, f'{prefix}dpt_a': 40,
            f'{prefix}posa': 0, f'{prefix}incl': 60}, size=48)
    velocity = maps[f'{name}/velocity']
    assert np.nanmax(velocity) > 50
    np.testing.assert_allclose(
        np.nanmax(velocity), -np.nanmin(velocity), rtol=0.05)
    assert np.nanmin(maps[f'{name}/dispersion']) > 0
    if name == 'bulge':
        assert 'stars/velocity' not in maps
        np.testing.assert_allclose(
            maps['light'], maps['gas/light'] + maps['stars/light']
            + maps['bulge/light'], rtol=1e-5)


def test_a_galaxy_of_a_named_line_is_rendered(client):
    # Its cube at the rest of the line, given as text
    gas = dict(RENDERED['components'][0], lines='hi21')
    _, maps = render(
        client, dict(components=[gas]), properties=dict(gas_vpt_vt=200),
        size=32)
    assert np.nanmax(maps['gas/velocity']) > 0


def test_the_curves_of_a_disk_are_along_each_direction(client):
    # Its speeds along each direction it has traits along, and its
    # density
    gas = dict(RENDERED['components'][0], vptraits=[
        dict(type='arctan', direction='tan'),
        dict(type='uniform', direction='rad')])
    header, _ = render(
        client, dict(components=[gas]),
        properties=dict(gas_vpt_vt=200, gas_vpt2_vr=-8), size=32)
    curves = header['curves']
    assert {'speed_gas:tan', 'speed_gas:rad', 'density_gas',
            'rotation_gas'} <= set(curves)
    assert 'speed_gas:ver' not in curves
    assert curves['speed_gas:rad'] \
        == pytest.approx([-8] * len(curves['radius']))
    assert curves['speed_gas:tan'] == pytest.approx(curves['rotation_gas'])
    # And its position angle and inclination
    assert curves['orientation_gas:incl'] == pytest.approx(
        [curves['orientation_gas:incl'][0]] * len(curves['radius']))
    assert 'orientation_gas:posa' in curves


def test_a_galaxy_is_rendered_in_3d(client):
    # Face-on: its light is thickest at its plane, along z
    thick = dict(
        RENDERED['components'][0], type='line_thick_disk',
        rhtraits=dict(type='sech2', zmax=4))
    response = client.post('/api/v1/views/galaxy-volume', json=dict(
        project='study', galaxy=dict(components=[thick]),
        properties=dict(gas_vpt_vt=200), size=24))
    assert response.status_code == 200, response.text
    header, data = frames.decode(response.content)
    light, = frames.arrays(header, data)
    assert light.ndim == 3 and light.shape[1:] == (24, 24)
    profile = light.sum(axis=(1, 2))
    assert abs(int(profile.argmax()) - header['zero']) <= 1
    assert header['depth_step'] > 0 and header['step'] > 0


def test_a_dusty_galaxy_is_rendered_as_its_dust_dims_it(client):
    # Edge-on, the dust hides the light behind it, most in the middle
    disk = dict(rnodes=dict(max=10, sep=2),
                rptraits=dict(type='exponential'),
                rhtraits=dict(type='sech2', zmax=4))
    stars = dict(disk, type='continuum_thick_disk', name='stars')
    dust = dict(disk, type='dust_thick_disk', name='dust')
    values = dict(stars_rpt_s=4, stars_rht_s=1)
    _, bare = render(
        client, dict(components=[stars]), view='edge-on', size=32,
        properties=values)
    _, dusty = render(
        client, dict(components=[stars, dust]), view='edge-on', size=32,
        properties=values | dict(dust_rpt_a=1, dust_rpt_s=4, dust_rht_s=0.5))
    passed = dusty['light'][16] / bare['light'][16]
    assert np.all(passed < 0.95) and passed[16] < 0.7
    assert passed[16] < passed[1]
    np.testing.assert_array_equal(dusty['light'], dusty['stars/light'])


def test_the_extra_outputs_of_a_galaxy_are_listed_and_rendered(client):
    header, _ = render(
        client, RENDERED, properties=dict(gas_vpt_vt=200), size=32)
    velocity = next(
        x for x in header['extras']
        if x['name'] == 'vdata' and x['ids'].get('component') == 'gas')
    assert velocity['title'] and velocity['ndim'] == 2
    response = client.post('/api/v1/views/galaxy-extra', json=dict(
        project='study', galaxy=RENDERED, properties=dict(gas_vpt_vt=200),
        size=32, name='vdata', ids=velocity['ids']))
    assert response.status_code == 200, response.text
    extra_header, data = frames.decode(response.content)
    values, = frames.arrays(extra_header, data)
    assert values.shape == (32, 32)
    assert extra_header['title'] == velocity['title']
    response = client.post('/api/v1/views/galaxy-extra', json=dict(
        project='study', galaxy=RENDERED, size=32, name='none'))
    assert response.status_code == 400


def test_a_galaxy_is_rendered_face_on_and_edge_on(client):
    _, face_on = render(
        client, RENDERED, properties=dict(gas_vpt_vt=200), view='face-on',
        size=64)
    # No motion along the line of sight, and its motion in the plane of
    # the sky (vx, vy)
    assert np.nanmax(np.abs(face_on['velocity'])) < 1e-3
    assert np.nanmax(np.hypot(face_on['vx'], face_on['vy'])) > 100
    _, edge_on = render(client, RENDERED, view='edge-on', size=64)
    # A thin disk edge-on has no light
    assert np.all(edge_on['gas/light'] == 0)


def test_a_warped_disk_keeps_its_warp_face_on_and_edge_on(client):
    # The galaxy turns as a whole, by its inner ring: its outer rings,
    # tilted from it, stay tilted (light edge-on, motion along the line
    # of sight face-on), and its volume is that of the sky turned
    # face-on
    warped = copy.deepcopy(RENDERED)
    warped['components'][0]['tilted'] = True
    properties = dict(
        gas_vpt_vt=200, gas_posa=[30, 30, 30, 40, 50, 60],
        gas_incl=[60, 60, 60, 70, 80, 85])
    _, edge_on = render(
        client, warped, properties=properties, view='edge-on', size=64)
    assert edge_on['gas/light'].max() > 0
    _, face_on = render(
        client, warped, properties=properties, view='face-on', size=64)
    assert np.nanmax(np.abs(face_on['velocity'])) > 10


def test_a_galaxy_is_observed_by_an_observation_of_its_project(client):
    galaxy = client.get('/api/v1/pieces/study/galaxies/disk.yaml').json()
    info = client.post('/api/v1/views/observed', json=dict(
        project='study', galaxy=galaxy, properties=dict(rpt_s=2),
        observation='image')).json()
    assert info['type'] == 'pixel_brightness'
    [array] = info['arrays']
    assert (array['kind'], array['item'], array['shape']) \
        == ('model', 'brightness', [16, 12, 1])
    # Its pixels on the sky: of 1 arcsec, measured from the middle
    assert array['step'] == [1, 1] and array['rpix'] == [7.5, 5.5]
    # Its map, as a channel of a cube, has the light of the disk
    header, data = frames.decode(client.get(
        f"/api/v1/views/channel/{array['path']}",
        params=dict(hdu=0, channel=0)).content)
    assert frames.arrays(header, data)[0].max() > 0
    assert info['notes'] == []
    # Out of its field: noted, by the name of the observation
    info = client.post('/api/v1/views/observed', json=dict(
        project='study', galaxy=galaxy, properties=dict(xpos=500),
        observation='image')).json()
    assert info['notes'] == [
        "no light of the model falls on 'image' · check xpos and ypos"]
    # An observation it cannot be, or one not there, is refused
    assert client.post('/api/v1/views/observed', json=dict(
        project='study', galaxy=galaxy, observation='none')
    ).status_code in (400, 404)


def test_a_galaxy_is_observed_with_the_noise_of_its_observation(client):
    galaxy = client.get('/api/v1/pieces/study/galaxies/disk.yaml').json()
    image = client.get('/api/v1/pieces/study/observations/image.yaml').json()

    def observed(**options):
        info = client.post('/api/v1/views/observed', json=dict(
            project='study', galaxy=galaxy, properties=dict(rpt_s=2),
            observation=image | options, noise=True)).json()
        return {array['kind']: frames.arrays(*frames.decode(client.get(
            f"/api/v1/views/channel/{array['path']}",
            params=dict(hdu=0, channel=0)).content))[0]
            for array in info['arrays']}

    noise = dict(type='gauss', rms=0.01)
    arrays = observed(noise=noise)
    difference = arrays['mock'] - arrays['model']
    assert np.std(difference) == pytest.approx(0.01, rel=0.2)
    # The same draw each time, so that a picture changes with its edits
    np.testing.assert_array_equal(observed(noise=noise)['mock'], arrays['mock'])
    # Without one, there is nothing to draw
    assert set(observed()) == {'model'}


def test_a_galaxy_is_observed_in_regions(client):
    galaxy = copy.deepcopy(RENDERED)
    del galaxy['components'][1]
    circles = [dict(type='circle', x=x, y=0, radius=2) for x in (-3, 0, 3)]
    info = client.post('/api/v1/views/observed', json=dict(
        project='study', galaxy=galaxy, properties=dict(gas_vpt_vt=100),
        observation=dict(
            type='region_moments', size=[16, 12], step=[1, 1], orders=[0],
            regions=dict(type='apertures', apertures=circles),
            spectral=dict(size=41, step=10, convention='optical'),
            noise=dict(type='gauss', rms=1e-6)),
        noise=True)).json()
    # A value of each region, with the noise and without it
    assert [(array['kind'], array['item'], array['shape'])
            for array in info['arrays']] == [
        ('model', 'moment0', [3, 1, 1]), ('mock', 'moment0', [3, 1, 1])]
    west, middle, east = frames.arrays(*frames.decode(client.get(
        f"/api/v1/views/channel/{info['arrays'][0]['path']}",
        params=dict(hdu=0, channel=0)).content))[0].ravel()
    assert middle > west > 0 and middle > east > 0


def test_a_galaxy_is_observed_through_options_and_placed(client):
    # An observation of options, as it is edited, not saved: a cube
    # whose reference pixel is off the image, so that its field is away
    # from the origin of the model
    cube = dict(
        type='pixel_spectra', size=[20, 10], step=2, rpix=[-10, 30],
        spectral=dict(size=30, step=10, rval=300, convention='radio'))
    sampling = client.post('/api/v1/observations/sampling', json=dict(
        project='study', observation=cube)).json()
    # The field: its centre where its middle pixel is, x from the
    # reference pixel: (9.5 + 10) * 2, y: (4.5 - 30) * 2
    assert sampling['field']['centre'] == pytest.approx([39, -51])
    assert sampling['field']['size'] == pytest.approx([40, 20])
    assert sampling['channels'] == dict(
        first=pytest.approx(155), last=pytest.approx(445), step=10, size=30)
    galaxy = copy.deepcopy(RENDERED)
    del galaxy['components'][1]
    placed = dict(gas_xpos=39, gas_ypos=-51, gas_vsys=300, gas_vpt_vt=100)
    info = client.post('/api/v1/views/observed', json=dict(
        project='study', galaxy=galaxy, properties=placed,
        observation=cube)).json()
    assert info['type'] == 'pixel_spectra'
    placement = info['placement']
    assert placement['centre'] == pytest.approx([39, -51])
    assert placement['velocity'] == pytest.approx(300, abs=1)
    assert placement['in_field'] and placement['in_channels']
    # At the origin and at 30 km/s, out of both
    info = client.post('/api/v1/views/observed', json=dict(
        project='study', galaxy=galaxy, properties=dict(gas_vsys=30),
        observation=cube)).json()
    assert info['placement']['in_field'] is False
    assert info['placement']['in_channels'] is False
    # At the origin, shifted into the field, as dragged in a picture
    info = client.post('/api/v1/views/observed', json=dict(
        project='study', galaxy=galaxy, properties=dict(gas_vsys=300),
        observation=cube, shift=[39, -51])).json()
    assert info['placement']['centre'] == pytest.approx([39, -51])
    assert info['placement']['in_field'] is True
    # Its systemic velocity, relativistic, as the radio velocities of
    # the channels measure it: c (1 - 1 / D), D its Doppler factor
    cube['spectral']['rval'] = 4900
    info = client.post('/api/v1/views/observed', json=dict(
        project='study', galaxy=galaxy, properties=dict(gas_vsys=5000),
        observation=cube)).json()
    light, beta = 299792.458, 5000 / 299792.458
    assert info['placement']['velocity'] == pytest.approx(
        light * (1 - ((1 - beta) / (1 + beta)) ** 0.5))
    assert info['placement']['vsys'] == 'gas_vsys'
    assert info['placement']['in_channels'] is True


def test_a_slit_and_regions_are_placed_on_the_sky(client):
    def sampling(**observation):
        return client.post('/api/v1/observations/sampling', json=dict(
            project='study', observation=dict(
                spectral=dict(size=10, step=10, convention='radio'),
                **observation))).json()

    # Its middle, 4 arcsec along it from its reference pixel, to the
    # north west (x to the west, y to the north)
    slit = sampling(
        type='slit_spectra', size=[20], step=[2], rpix=[7.5], slit_pa=-45,
        slit_width=3)
    assert slit['field'] is None and slit['regions'] is None
    assert slit['slit'] == dict(
        centre=pytest.approx([8 ** 0.5, 8 ** 0.5]), length=40, width=3,
        angle=-45)
    # A circle within the whole field, on a map finer than its pixels
    regions = sampling(
        type='region_spectra', size=[5, 3], regions=dict(
            type='apertures', apertures=[
                dict(type='field'),
                dict(type='circle', x=-1, y=0, radius=1.2)]))
    assert regions['slit'] is None and regions['nregions'] == 2
    assert regions['field']['pixels'] == [5, 3]
    assert regions['regions']['pixels'] == [255, 153]
    region = np.reshape(regions['regions']['region'], (153, 255))
    assert set(np.unique(region)) == {0, 1}
    # (a pixel of the observation is 51 pixels of the map)
    assert np.sum(region == 1) / 51 ** 2 == pytest.approx(
        np.pi * 1.2 ** 2, rel=0.01)
    y, x = np.argwhere(region == 1).mean(axis=0)
    assert (x, y) == pytest.approx((1.5 * 51 - 0.5, 1.5 * 51 - 0.5))


def test_the_sampling_of_an_observation_that_cannot_be_made(client):
    # None known: no size, which an image without data needs
    assert client.post('/api/v1/observations/sampling', json=dict(
        project='study', observation=dict(type='pixel_brightness'))
    ).json() == dict(
        field=None, channels=None, slit=None, regions=None, nregions=None)
    # An image has no channels
    sampling = client.post('/api/v1/observations/sampling', json=dict(
        project='study', observation=dict(
            type='pixel_brightness', size=[16, 12]))).json()
    assert sampling['channels'] is None
    assert sampling['field']['centre'] == pytest.approx([0, 0])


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
        assert response.status_code in (400, 404)


def test_a_galaxy_away_from_the_origin_is_rendered_about_it(client):
    # Its maps, its light in 3d, its extra outputs and its cube are
    # those of one at the origin
    thick = dict(
        RENDERED['components'][0], type='line_thick_disk',
        rhtraits=dict(type='sech2', zmax=4))
    seen = {}
    for x, y in ((0, 0), (343, -294)):
        request = dict(
            project='study', galaxy=dict(components=[thick]), size=32,
            properties=dict(gas_vpt_vt=200, gas_xpos=x, gas_ypos=y))
        header, maps = render(client, request['galaxy'], **{
            key: request[key] for key in ('size', 'properties')})
        assert header['centre'] == [x, y]
        views = [maps['light'], maps['velocity']]
        velocity = next(x for x in header['extras'] if x['name'] == 'vdata')
        for view, more in (
                ('volume', {}),
                ('extra', dict(name='vdata', ids=velocity['ids']))):
            response = client.post(
                f'/api/v1/views/galaxy-{view}', json=request | more)
            assert response.status_code == 200, response.text
            header, data = frames.decode(response.content)
            views.extend(frames.arrays(header, data))
        assert header['centre'] == [x, y]
        cube = client.post('/api/v1/views/galaxy-cube', json=request).json()
        assert cube['placement']['centre'] == [x, y]
        views.append(np.array(client.get(
            f"/api/v1/views/spectrum/{cube['path']}", params=dict(hdu=0)
        ).json()['values']))
        seen[x] = views
    for origin, away in zip(seen[0], seen[343], strict=True):
        assert np.nanmax(origin) > 0
        np.testing.assert_allclose(away, origin, rtol=2e-3, atol=2e-2)


def test_an_observation_gives_its_psf_and_its_rotation(client):
    # The full widths at half maximum of its PSF, and the angle of the
    # major one
    stars = dict(components=RENDERED['components'][1:])
    beam = dict(type='gauss', bmaj=6, bmin=3, bpa=30)
    for instrument, axes in (
            (dict(psf=beam), pytest.approx([6, 3, 30], rel=0.01)),
            ({}, None)):
        response = client.post('/api/v1/views/observed', json=dict(
            project='study', galaxy=stars, observation=dict(
                type='pixel_brightness', size=[16, 16], step=2, rota=20,
                instrument=instrument)))
        assert response.status_code == 200, response.text
        assert response.json()['psf'] == axes
        assert response.json()['rota'] == 20


def test_a_render_gives_the_systemic_velocity(client):
    # Of the gas: stars alone, of no velocities, have none
    header, _ = render(client, RENDERED, properties=dict(gas_vsys=30))
    assert header['vsys'] == 30
    header, _ = render(client, dict(components=RENDERED['components'][1:]))
    assert header['vsys'] is None


def test_moment_maps_have_the_units_of_their_items(client, root):
    # That of the intensity map as its data give it: they are integrated
    # over the velocities already
    write_data(root)
    info = client.post('/api/v1/views/observed', json=dict(
        project='study', galaxy=RENDERED,
        observation=dict(type='pixel_moments', spectral=dict(
            size=40, step=20, convention='radio')),
        dataset=dict(
            type='pixel_moments',
            moment0=dict(data='data/map.fits', unit='Jy km / s', error=0.1),
            moment1=dict(data='data/map.fits', unit='km/s', error=1)),
        properties=dict(gas_vpt_vt=200))).json()
    units = {
        x['item']: x['unit'] for x in info['arrays'] if x['kind'] == 'model'}
    assert units == dict(moment0='Jy km / s', moment1='km/s')


def test_an_observation_with_offsets_is_drawn_without_them(client):
    # They place it among the others of a fit: alone, its frame places
    # the galaxy
    cube = dict(
        type='pixel_spectra', size=[20, 10], step=2,
        spectral=dict(size=30, step=20, convention='radio'))
    spectra = []
    for more in ({}, dict(offsets=dict(position=True, velocity=True))):
        response = client.post('/api/v1/views/observed', json=dict(
            project='study', galaxy=RENDERED, observation=cube | more,
            properties=dict(gas_vpt_vt=200)))
        assert response.status_code == 200, response.text
        spectra.append(client.get(
            f"/api/v1/views/spectrum/{response.json()['arrays'][0]['path']}",
            params=dict(hdu=0)).json()['values'])
    assert max(spectra[0]) > 0
    assert spectra[0] == spectra[1]


def test_the_moments_of_a_cube_of_two_lines_are_about_one(client):
    # [NII] 6583 is 942 km/s from Halpha: about either, the velocity in
    # the middle is the systemic one
    galaxy = dict(copy.deepcopy(RENDERED), redshift=0)
    gas = galaxy['components'][0]
    gas['lines'] = ['halpha', 'nii6583']
    cube = dict(
        type='pixel_spectra', size=[9, 9], step=2, spectral=dict(
            size=100, step=20, rval=400, rest='6564.61 Angstrom',
            convention='optical'))
    ids = dict(project='study', galaxy=galaxy, observation=cube)
    response = client.post('/api/v1/views/observed', json=dict(
        ids, properties=dict(gas_vsys=30)))
    assert response.status_code == 200, response.text
    info = response.json()
    assert info['lines'] == ['halpha', 'nii6583']

    def velocity(**about):
        response = client.get(
            f"/api/v1/views/moments/{info['arrays'][0]['path']}",
            params=dict(hdu=0, snr=0, **about))
        assert response.status_code == 200, response.text
        return frames.arrays(*frames.decode(response.content))[1][4, 4]

    for line in info['lines']:
        assert velocity(line=line) == pytest.approx(30, abs=10)
    assert velocity() > 200
    response = client.get(
        f"/api/v1/views/moments/{info['arrays'][0]['path']}",
        params=dict(hdu=0, line='oiii5007'))
    assert response.status_code == 400
    # Two near each other are one
    gas['lines'] = ['halpha', 'oii3726', 'oii3729']
    cube['spectral'] |= dict(rest='3727.09 Angstrom')
    assert client.post('/api/v1/views/observed', json=ids).json()[
        'lines'] == ['oii3726 + oii3729']


def test_the_middle_of_the_light_of_data_is_of_their_line():
    # A line of 20 in channels 6 to 8 of 11, with noise of 1, and
    # without errors, of data cut to their light
    values = np.random.default_rng(3).normal(0, 1, (11, 12, 12))
    values[6:9, 4:8, 4:8] += 20

    def middle(data, **arrays):
        return _middle_channel([
            ObservedArray(kind, 'spectra', array, '', None)
            for kind, array in dict(data=data, **arrays).items()])
    assert middle(values, error=np.ones_like(values)) == 7
    assert middle(np.where(values > 5, values, np.nan)) == 7
    # No light, or no cube
    assert middle(np.zeros((11, 4, 4))) is None
    assert middle(np.ones((4, 4))) is None


@pytest.mark.parametrize('posa, middle, ends', [
    # The first ring of a fit of NGC 3198, of next to no light, is 11
    # deg off the others: the cut along it missed the galaxy
    ([203.9, 214.7, 217.5], 214.7, [203.9, 217.5]),
    ([359, 1, 3], 361, [359, 363]),
    ([40, 40, 40], 40, None)])
def test_a_warp_is_cut_along_the_middle_of_its_rings(
        client, posa, middle, ends):
    disk = dict(
        RENDERED['components'][0], rnodes=[0, 5, 10], loose=True, tilted=True)
    info = client.post('/api/v1/views/galaxy-cube', json=dict(
        project='study', galaxy=dict(components=[disk]), size=32,
        properties=dict(gas_posa=posa, gas_incl=[50] * 3))).json()
    placement = info['placement']
    assert placement['posa'] == pytest.approx(middle)
    assert placement['posa_range'] == (ends and pytest.approx(ends))


def test_a_galaxy_is_rendered_over_a_field_given(client):
    # A field 40 arcsec wide about (100, 0): the disk at the origin is
    # out of it, and one at (100, 0) is in the middle
    header, maps = render(
        client, RENDERED, size=32, field=40, centre=[100, 0])
    assert header['step'] == pytest.approx(40 / 32)
    assert np.nansum(maps['light']) == 0
    _, maps = render(
        client, RENDERED, size=32, field=40, centre=[100, 0],
        properties=dict(gas_xpos=100, stars_xpos=100))
    light = np.nan_to_num(maps['light'])
    assert np.unravel_index(light.argmax(), light.shape) in (
        (15, 15), (15, 16), (16, 15), (16, 16))


def test_a_galaxy_is_observed_paired_with_a_dataset(client, root):
    # A dataset of the project by name, or in place: the data win,
    # their grid replacing that of the observation, and they come with
    # the model
    write_data(root)
    galaxy = client.get('/api/v1/pieces/study/galaxies/disk.yaml').json()
    for dataset in ('map', dict(
            type='pixel_brightness', data='data/map.fits', error=0.1)):
        info = client.post('/api/v1/views/observed', json=dict(
            project='study', galaxy=galaxy, observation='image',
            dataset=dataset)).json()
        kinds = {array['kind']: array['shape'] for array in info['arrays']}
        assert kinds['model'] == kinds['data'] == [6, 5, 1]
    # Data of another kind are refused
    response = client.post('/api/v1/views/observed', json=dict(
        project='study', galaxy=galaxy, observation='image',
        dataset=dict(
            type='pixel_moments', moment0=dict(data='data/map.fits'))))
    assert response.status_code == 400
    assert 'needs pixel brightness' in response.json()['detail']


def test_the_cube_of_a_galaxy_is_rendered_and_viewed(client):
    info = client.post('/api/v1/views/galaxy-cube', json=dict(
        project='study', galaxy=RENDERED,
        properties=dict(gas_vpt_vt=200, gas_posa=0), size=48)).json()
    nx, ny, nchannels = info['shape']
    assert (nx, ny) == (48, 48) and 2 < nchannels <= 128
    assert info['unit'] == 'km/s'
    # Its channels hold the light of the gas: none at their ends, and
    # its total spectrum of two horns about 0
    spectrum = client.get(
        f"/api/v1/views/spectrum/{info['path']}", params=dict(hdu=0)).json()
    values = np.array(spectrum['values'])
    velocities = np.array(spectrum['spectral'])
    assert values[0] < 1e-3 * values.max() and values[-1] < 1e-3 * values.max()
    assert velocities[0] < -200 < 200 < velocities[-1]
    # Each horn the brightest channel on its side of 0
    below, above = velocities < 0, velocities > 0
    np.testing.assert_allclose(
        velocities[below][np.argmax(values[below])],
        -velocities[above][np.argmax(values[above])],
        atol=2 * (velocities[1] - velocities[0]))
    # Its channels and moments, as those of a cube of a file
    response = client.get(
        f"/api/v1/views/channel/{info['path']}",
        params=dict(hdu=0, channel=nchannels // 2))
    assert response.status_code == 200
    response = client.get(
        f"/api/v1/views/moments/{info['path']}", params=dict(hdu=0, snr=0))
    assert response.status_code == 200
    # Its position-velocity diagram along its major axis: the light of
    # the receding side (towards its position angle) at positive
    # velocities, that of the other at negative ones
    response = client.get(
        f"/api/v1/views/pv/{info['path']}", params=dict(hdu=0, pa=0))
    assert response.status_code == 200, response.text
    header, data = frames.decode(response.content)
    pv, = frames.arrays(header, data)
    positions = np.array(header['positions'])
    spectral = np.array(header['spectral'])
    assert pv.shape == (nchannels, len(positions))
    assert header['unit'] == 'km/s' and header['step'] == info['step'] > 0
    far = np.argmin(np.abs(positions - 12)), np.argmin(np.abs(positions + 12))
    assert spectral[np.nanargmax(pv[:, far[0]])] > 50
    assert spectral[np.nanargmax(pv[:, far[1]])] < -50
    # Where the galaxy is for it, and its rotation along that axis,
    # projected: as the light, positive on the receding side
    placement, rotation = info['placement'], info['rotation']
    assert placement['centre'] == [0, 0] and placement['posa'] == 0
    positions, velocities = (
        np.array(rotation[key]) for key in ('positions', 'velocities'))
    np.testing.assert_allclose(positions, -positions[::-1])
    assert velocities[-1] > 50 and velocities[0] < -50
    # At a redshift, its light is in its channels all the same: at the
    # velocities where its lines land (here of a frequency, radio ones)
    for line in (None, 'hi21'):
        gas = dict(RENDERED['components'][0])
        if line:
            gas['lines'] = line
        info = client.post('/api/v1/views/galaxy-cube', json=dict(
            project='study', galaxy=dict(components=[gas], redshift=0.002),
            properties=dict(gas_vpt_vt=200, gas_posa=0), size=32)).json()
        spectrum = client.get(
            f"/api/v1/views/spectrum/{info['path']}", params=dict(hdu=0)
        ).json()
        values, velocities = (
            np.array(spectrum[key]) for key in ('values', 'spectral'))
        assert max(values[0], values[-1]) < 1e-3 * values.max()
        # Its rotation lands where its light is: about the middle of
        # its spectrum, as its systemic velocity does
        middle = np.sum(values * velocities) / np.sum(values)
        width = velocities[1] - velocities[0]
        assert abs(np.mean(info['rotation']['velocities']) - middle) < width
        assert abs(info['placement']['velocity'] - middle) < width
    # A galaxy without lines has no cube
    stars = dict(components=[RENDERED['components'][1]])
    response = client.post('/api/v1/views/galaxy-cube', json=dict(
        project='study', galaxy=stars))
    assert response.status_code == 400 and 'emits lines' in response.text
    # A cube no longer kept is asked for again
    response = client.get(
        '/api/v1/views/spectrum/@render/999', params=dict(hdu=0))
    assert response.status_code == 410 and 'try again' in response.text


@pytest.mark.parametrize('galaxy, request_, message', [
    (dict(components=[]), {}, "at least one component"),
    (RENDERED, dict(properties=dict(nonsense=1)), "unknown parameters"),
    (RENDERED, dict(view='sideways'), None)])
def test_invalid_renders_are_refused(client, galaxy, request_, message):
    response = client.post('/api/v1/views/galaxy', json=dict(
        project='study', galaxy=galaxy) | request_)
    assert response.status_code in (400, 422)
    if message is not None:
        assert message in response.text


def test_the_folders_of_pieces_are_served_with_their_families(client):
    folders = {
        folder['name']: folder['family']
        for folder in client.get('/api/v1/piece-folders').json()}
    assert folders['psfs'] == 'psf'
    assert folders['galaxies'] is None
    assert 'setups' in folders


def test_the_lines_of_the_catalogue_are_served(client):
    lines = {line['name']: line for line in client.get(
        '/api/v1/lines').json()}
    assert lines['halpha']['rest'] == '6564.61 Angstrom'
    assert lines['hi21']['rest'] == '1.420406 GHz'
    assert lines['paalpha']['rest'] == '1.87561 um'
    assert lines['halpha']['value'] is None

    def asked(**query):
        return {line['name']: line for line in client.get(
            '/api/v1/lines', params=query).json()}
    # In the unit of an axis, in vacuum and in air: Halpha is at 6562.80
    # Angstrom in air; lines of the other kind have none
    assert asked(unit='nm')['halpha']['value'] == pytest.approx(656.461)
    air = asked(unit='Angstrom', medium='air')
    assert air['halpha']['value'] == pytest.approx(6562.797, abs=1e-3)
    assert air['hi21']['value'] is None
    assert asked(unit='MHz')['hi21']['value'] == pytest.approx(
        1420.405751768)
    # Their velocities from a rest, in its convention: [NII] 6583 is
    # some 940 km/s (optical) from Halpha
    near = asked(unit='Angstrom', near='6564.61 Angstrom')
    assert near['halpha']['velocity'] == pytest.approx(0, abs=1e-6)
    assert near['nii6583']['velocity'] == pytest.approx(940, abs=10)
    assert client.get('/api/v1/lines', params=dict(
        unit='km/s')).status_code == 400


def test_the_preferences_of_the_user_are_set_and_read(client, user_home):
    info = client.get('/api/v1/preferences').json()
    assert info == dict(file=str(user_home / 'preferences.json'), values={})
    response = client.patch(
        '/api/v1/preferences', json={'theme': 'clay', 'colour-map': dict(
            map='viridis', inverted=False)})
    assert response.status_code == 200
    client.patch('/api/v1/preferences', json=dict(theme='amber'))
    assert client.get('/api/v1/preferences').json()['values'] == {
        'theme': 'amber', 'colour-map': dict(map='viridis', inverted=False)}
    assert client.patch(
        '/api/v1/preferences', json=['clay']).status_code == 422


# A lens of an SIE and a shear, its strengths quoted for a source at 1.5
LENS = dict(name='lens', redshift=0.5, source_redshift=1.5, pieces=[
    dict(type='sie'), dict(type='shear')])
LENS_PROPERTIES = dict(
    sie_theta_e=1.2, sie_q=1, sie_posa=0, sie_xpos=0, sie_ypos=0,
    shear_gamma=0, shear_posa=0)


def test_the_parameters_of_a_lens_are_described(client):
    # By the names of the lens: of each piece, by its name; each with
    # its piece; a lens with a problem has none
    info = client.post('/api/v1/lenses/describe', json=dict(
        project='study', lens=LENS)).json()
    owners = {p['name']: (p['owner'], p['key']) for p in info['parameters']}
    assert owners['sie_theta_e'] == (['pieces', 0], 'theta_e')
    assert owners['shear_gamma'] == (['pieces', 1], 'gamma')
    assert info['problems'] == []
    info = client.post('/api/v1/lenses/describe', json=dict(
        project='study', lens=LENS | dict(source_redshift=None))).json()
    assert info['parameters'] == []
    assert info['problems'][0]['path'] == ['source_redshift']
    # Each problem at its path, of several at once too
    lens = {key: value for key, value in LENS.items()
            if key not in ('name', 'redshift')}
    info = client.post('/api/v1/lenses/describe', json=dict(
        project='study', lens=lens)).json()
    assert [(p['path'], p['severity']) for p in info['problems']] == [
        (['name'], 'error'), (['redshift'], 'error')]
    # A name the library refuses, at its piece
    lens = LENS | dict(pieces=[dict(type='sie', name='main lens')])
    info = client.post('/api/v1/lenses/describe', json=dict(
        project='study', lens=lens)).json()
    assert [p['path'] for p in info['problems']] == [['pieces', 0]]
    assert 'main lens' in info['problems'][0]['message']


def test_the_field_of_a_lens_is_fitted_to_it(client):
    # About the middle of the centres of its pieces, round; one of no
    # Einstein radius, of 4 arcsec; a field given is kept
    def view(lens, properties, **field):
        return client.post('/api/v1/views/lens', json=dict(
            project='study', lens=lens, properties=properties, size=32,
            **field)).json()
    moved = view(LENS, LENS_PROPERTIES | dict(sie_xpos=3, sie_ypos=-1))
    assert (moved['half'], moved['centre']) == (4, [3, -1])
    wider = view(LENS, LENS_PROPERTIES | dict(sie_theta_e=5))
    assert wider['half'] == 15
    sheared = view(
        LENS | dict(pieces=[dict(type='shear')]),
        dict(shear_gamma=0.05, shear_posa=0))
    assert (sheared['half'], sheared['centre']) == (2, [0, 0])
    assert sheared['critical'] == []
    given = view(LENS, LENS_PROPERTIES, half=1.5, centre=[0.5, 0])
    assert (given['half'], given['centre']) == (1.5, [0.5, 0])


def test_a_lens_is_drawn_without_its_hidden_pieces(client):
    # As if they deflected nothing, the lens still the whole of it: its
    # source_redshift, which only its hidden shear takes, is no problem
    lens = LENS | dict(pieces=[
        dict(type='sie', source_redshift=3.0), dict(type='shear')])

    def view(properties, hidden):
        response = client.post('/api/v1/views/lens', json=dict(
            project='study', lens=lens, properties=properties, size=32,
            half=3, centre=[0, 0], hidden=hidden))
        assert response.status_code == 200, response.text
        return response.json()
    sheared = LENS_PROPERTIES | dict(shear_gamma=0.1)
    alone = view(LENS_PROPERTIES, [])
    hidden = view(sheared, [1])
    assert hidden['alpha_x'] == alone['alpha_x']
    assert hidden['critical'] == alone['critical']
    assert view(sheared, [])['alpha_x'] != alone['alpha_x']


def test_a_lens_is_drawn_without_the_masses_of_galaxies(client):
    # Which their setups lay out: drawn as if they bent nothing, and
    # said to be left out
    def view(pieces):
        response = client.post('/api/v1/views/lens', json=dict(
            project='study', lens=LENS | dict(pieces=pieces),
            properties=LENS_PROPERTIES, size=32, half=3, centre=[0, 0]))
        assert response.status_code == 200, response.text
        return response.json()
    alone = view(LENS['pieces'])
    with_mass = view([*LENS['pieces'], dict(type='mass', galaxy='ngc')])
    assert with_mass['alpha_x'] == alone['alpha_x']
    assert with_mass['left_out'] == ['mass']


def test_a_lens_is_drawn_for_one_source(client):
    # That of the lens, each piece scaled to it from its own: an SIE
    # quoted for a farther source makes a smaller ring for the nearer
    # source of the lens; of the first quoted piece, if the lens has
    # none
    def ring(lens):
        view = client.post('/api/v1/views/lens', json=dict(
            project='study', lens=lens, properties=LENS_PROPERTIES,
            size=96)).json()
        curve = max(view['critical'], key=len)
        return sum(math.hypot(x, y) for x, y in curve) / len(curve)
    farther = LENS | dict(pieces=[
        dict(type='sie', source_redshift=3.0), dict(type='shear')])
    assert ring(farther) < 0.9 * ring(LENS)
    own = dict(name='lens', redshift=0.5, pieces=[
        dict(type='sie', source_redshift=3.0),
        dict(type='shear', source_redshift=1.5)])
    assert ring(own) == pytest.approx(1.2, rel=0.02)


def test_a_lens_shows_its_critical_curves_and_caustics(client):
    # Of a singular isothermal sphere: the Einstein ring, of the
    # Einstein radius, whose caustic is a point at its centre; the field
    # of the view fitted to it: 2.5 Einstein radii, rounded up to
    # 8 arcsec across
    view = client.post('/api/v1/views/lens', json=dict(
        project='study', lens=LENS, properties=LENS_PROPERTIES,
        size=96)).json()
    assert view['half'] == 4
    assert view['centre'] == [0, 0]
    assert view['source_redshift'] == 1.5
    assert len(view['alpha_x']) == 96 * 96
    ring = max(view['critical'], key=len)
    radii = [math.hypot(x, y) for x, y in ring]
    assert sum(radii) / len(radii) == pytest.approx(1.2, rel=0.02)
    caustic = view['caustics'][view['critical'].index(ring)]
    assert max(math.hypot(x, y) for x, y in caustic) < 0.05
    assert view['left_out'] == []
    response = client.post('/api/v1/views/lens', json=dict(
        project='study', lens=LENS, properties=dict(sie_theta_e=1),
        size=32))
    assert response.status_code in (400, 422)


# Code review 2026-12 (setup proposals)


def test_a_galaxy_may_name_a_driver_and_the_lines_of_the_setups(
        client, root):
    # The setups of the project declare the line; one places it on a
    # driver
    pathlib.Path(root, 'study/setups').mkdir(exist_ok=True)
    pathlib.Path(root, 'study/setups/mg.yaml').write_text(
        "lines: {mgii2796: 2796.35 Angstrom}\n", encoding='utf-8')
    disk = dict(
        type='line_thin_disk', rnodes=[0, 2, 4],
        rptraits=dict(type='exponential'),
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'), lines=['mgii2796'])
    info = client.post('/api/v1/parameters', json=dict(
        project='study', galaxy=dict(driver='gpu', components=[disk]))).json()
    assert info['problems'] == [] and info['parameters']
