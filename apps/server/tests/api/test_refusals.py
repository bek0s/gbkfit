"""
The errors for requests that cannot be done, the same for all routes. If
the subject of the request does not exist, the error is not-found. If
the options name something that does not exist, it is invalid, with the
path of the option. If the project has an older format, it is
other-format. If the subject is at work, it is in-use.
"""

import pathlib
from urllib.parse import quote

import pytest
import ruamel.yaml
from fastapi.testclient import TestClient

from gbkfit_server.api import create_app
from gbkfit_server.server import Server

from builders import make_older, write_data, write_run
from stand_ins import HeldExecutor, RendersHere


yaml = ruamel.yaml.YAML(typ='safe')

RUN = 'study/runs/disk/1'
ANY = {'if-match': '*'}


def of_project(name):
    """Yield the requests that name only a project or write to it."""
    new = dict(kind='template', project=name, folder='psfs', name='new')
    yield 'get', f'/projects/{name}', None
    yield 'get', f'/pieces?project={name}&folder=psfs', None
    yield 'get', f'/notes/{name}', None
    yield 'get', f'/runs?project={name}', None
    yield 'get', f'/setup-checks?project={name}', None
    yield 'post', '/pieces', new
    yield 'put', f'/notes/{name}', dict(text='')
    yield 'patch', f'/projects/{name}', dict(path='other')
    yield 'delete', f'/projects/{name}', None


def of_pieces(project, name):
    """Yield the requests for the pieces with a name in a project."""
    piece = dict(project=project, content=name)
    data = dict(project=project, dataset=name)
    yield 'get', f'/pieces/galaxies/{name}?project={project}', None
    yield 'delete', f'/pieces/galaxies/{name}?project={project}', None
    yield 'post', '/pieces', dict(
        kind='copy', project=project, folder='galaxies', source=name)
    for kind in ('galaxy', 'galaxy-values', 'lens', 'observation', 'psf',
                 'lsf', 'noise', 'fitter', 'dataset', 'dataset-values'):
        yield 'post', f'/descriptions/{kind}', piece
    yield 'post', '/descriptions/dataset-sampling', data
    for kind in ('galaxy-maps', 'galaxy-curves', 'galaxy-light',
                 'galaxy-slices', 'galaxy-volume', 'lens', 'psf', 'lsf',
                 'regions'):
        yield 'post', f'/renders/{kind}', piece
    yield 'post', '/renders/dataset-thumbnail', data
    yield 'post', '/evaluations', dict(of=piece | dict(kind='galaxy'))
    yield 'post', '/evaluations', dict(of=piece | dict(
        kind='galaxy-through', observation=name))
    yield 'post', '/views', dict(
        of=data | dict(kind='dataset'), views=[dict(view='planes')])


def of_setup(project, name):
    """Yield the requests that use a setup of a project."""
    recipe = dict(kind='setup', project=project, setup=name)
    yield 'post', '/runs', dict(request_id='a', project=project, setup=name)
    yield 'get', f'/exports/{name}?project={project}', None
    yield 'get', f'/export-files/{name}?project={project}', None
    yield 'post', '/recipe-changes', dict(of=recipe, since=recipe)
    yield 'post', '/renders/setup-curves', dict(project=project, setup=name)
    model = dict(kind='setup', project=project, setup=name)
    yield 'post', '/evaluations', dict(of=model)
    yield 'post', '/evaluations/fits', dict(of=model, item='brightness')


def of_model(run_id):
    """Yield the requests that evaluate the model of a run."""
    model = dict(kind='run', run_id=run_id)
    yield 'get', f'/runs/{quote(run_id, safe="")}/light', None
    yield 'get', f'/runs/{quote(run_id, safe="")}/curves', None
    yield 'post', '/evaluations', dict(of=model)
    yield 'post', '/evaluations/fits', dict(of=model, item='brightness')
    yield 'post', '/views', dict(of=model, views=[dict(view='planes')])


def of_run(run_id):
    """Yield the other requests for a run."""
    path = f'/runs/{quote(run_id, safe="")}'
    for what in ('', '/progress', '/log', '/recipe', '/posterior'):
        yield 'get', path + what, None
    yield 'post', f'{path}/stop', {}
    yield 'post', f'{path}/resume', None
    yield 'delete', path, None


def of_file(name):
    """Yield the requests for a data file."""
    yield 'get', f'/data-headers/{quote(name, safe="")}', None
    yield 'delete', f'/data-files/{quote(name, safe="")}', None
    yield 'post', '/descriptions/data-file', dict(file=name)
    yield 'post', '/data-files', dict(project='study', file=name)
    yield 'post', '/views', dict(
        of=dict(kind='data-file', file=name), views=[dict(view='planes')])


def check(client, requests, type_, path=None):
    """
    Check that all requests are refused with an error of a type. With
    `path` the first problem of the error must have this path.
    """
    for method, route, body in requests:
        response = client.request(
            method, f'/api/v1{route}', json=body, headers=ANY)
        said = f'{method} {route} {body}: {response.text[:300]}'
        assert response.status_code >= 400, said
        assert response.json()['type'] == type_, said
        if path is not None:
            assert response.json()['problems'][0]['path'] == path, said


def test_what_a_request_is_about_is_not_found(client):
    check(client, [
        *of_project('gone'), *of_pieces('gone', 'disk'),
        *of_setup('gone', 'disk'), *of_pieces('study', 'none'),
        *of_setup('study', 'none'), *of_model(RUN), *of_run(RUN),
        *of_file('study/data/none.fits')], 'not-found')


def test_what_its_options_name_is_a_mistake_in_them(client, root):
    setup = pathlib.Path(root, 'study/setups/disk.yaml')
    yaml.dump(yaml.load(setup) | dict(galaxies=['none']), setup)
    check(client, of_setup('study', 'disk'), 'invalid', ['galaxies', 0])
    write_data(root)
    pathlib.Path(root, 'study/data/map.fits').unlink()
    data = dict(project='study', dataset='map')
    check(client, [
        ('post', '/descriptions/dataset-sampling', data),
        ('post', '/renders/dataset-thumbnail', data),
        ('post', '/views', dict(
            of=data | dict(kind='dataset'), views=[dict(view='planes')]))],
        'invalid', ['data'])


def test_what_needs_the_current_format_says_so_of_an_older_project(
        client, root):
    write_run(root, 'disk/1')
    make_older(root)
    check(client, [
        *of_setup('study', 'disk'), *of_model(RUN),
        ('post', f'/runs/{quote(RUN, safe="")}/resume', None),
        ('put', '/notes/study', dict(text='')),
        ('post', '/pieces', dict(
            kind='copy', project='study', folder='galaxies', source='disk'))],
        'other-format')


@pytest.mark.parametrize('number', [1, 2])
@pytest.mark.usefixtures('fittable')
def test_a_run_or_a_preparation_at_work_is_in_use(root, token, number):
    # The first starts, and the second waits
    server = Server(root, HeldExecutor(), renders=RendersHere(root))
    with TestClient(
            create_app(server, token, {}),
            headers=dict(authorization=f'Bearer {token}')) as client:
        for name in 'ab':
            client.post('/api/v1/runs', json=dict(
                request_id=name, project='study', setup='disk'))
        preparations = [
            client.post('/api/v1/preparations', json=dict(
                request_id=name, project='study', options={},
                task='prep_pixel_brightness', is_preview=True)).json()['id']
            for name in 'ab']
        run_id = f'study/runs/disk/{number}'
        check(client, [
            *of_model(run_id),
            ('delete', f'/runs/{quote(run_id, safe="")}', None),
            ('delete', '/pieces/setups/disk?project=study', None),
            ('patch', '/projects/study', dict(path='other')),
            ('delete', '/projects/study', None),
            ('post', f'/preparations/{preparations[number - 1]}/keep', None)],
            'in-use')
