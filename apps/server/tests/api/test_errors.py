"""The responses to requests with errors (see api/errors.py)."""

import errno
import pathlib

import pytest
from fastapi.testclient import TestClient

import gbkfit.project

import pieces
from builders import RENDERED


VALUES = '/api/v1/descriptions/galaxy-values'


@pytest.fixture
def quiet(client):
    """
    A client that returns the response if the server raises an error.
    """
    return TestClient(
        client.app, headers=client.headers, raise_server_exceptions=False)


def test_an_error_says_its_type_and_what_happened(client):
    response = client.get('/api/v1/projects/gone')
    assert response.headers['content-type'] == 'application/problem+json'
    error = response.json()
    assert error.pop('detail') == "no project 'gone'"
    assert error == dict(
        type='not-found', title='Not found', status=404, problems=[])


def test_a_request_without_the_token_is_told_which_it_needs(client):
    response = client.get(
        '/api/v1/projects', headers=dict(authorization=''))
    assert response.json()['type'] == 'unauthorized'
    assert response.headers['www-authenticate'] == 'Bearer'


def test_a_request_of_the_wrong_form_has_the_paths_of_its_problems(client):
    response = client.post('/api/v1/piece-text', json=dict(content=3))
    assert response.status_code == 422
    error = response.json()
    assert error['type'] == 'invalid'
    [problem] = error['problems']
    assert problem['path'] == ['content']
    assert problem['message'] == error['detail']

    def paths(of):
        answer = client.post('/api/v1/evaluations', json=dict(of=of))
        return [problem['path'] for problem in answer.json()['problems']]
    # The paths leave out the kind of the subject, because the request
    # has no such key
    galaxy = dict(kind='galaxy', project='study', content='disk')
    assert paths(galaxy | dict(size='wide', more=1)) == [
        ['of', 'size'], ['of', 'more']]
    assert paths(dict(kind='run')) == [['of', 'run_id']]
    assert {*map(tuple, paths(galaxy | dict(content=3)))} == {
        ('of', 'content')}


@pytest.mark.parametrize('body', ['data', '{"content": 3', '["a", ]', ''])
def test_a_body_that_is_not_json_is_refused_as_a_whole(client, body):
    response = client.post(
        '/api/v1/piece-text', content=body,
        headers={'content-type': 'application/json'})
    assert response.status_code == 422
    assert response.json()['type'] == 'invalid'
    assert [each['path'] for each in response.json()['problems']] == [[]]


def test_a_query_parameter_that_is_none_of_the_route_is_refused(client):
    response = client.delete(
        '/api/v1/pieces/setups/disk', headers={'if-match': '*'},
        params=dict(project='study', with_run=True))
    assert response.status_code == 422
    [problem] = response.json()['problems']
    assert problem['path'] == ['with_run']
    assert pieces.read(client, 'setups', 'disk').status_code == 200


def test_a_request_of_no_route_is_answered_as_the_others(client):
    response = client.get('/api/v1/nothing')
    assert (response.status_code, response.json()['type']) \
        == (404, 'not-found')
    response = client.delete('/api/v1/server')
    assert (response.status_code, response.json()['type']) \
        == (405, 'method-not-allowed')
    assert 'GET' in response.headers['allow'].split(', ')
    # The allowed methods come from all routes with this path
    response = client.post('/api/v1/pieces/galaxies/disk')
    assert response.status_code == 405
    assert {'DELETE', 'GET', 'PATCH', 'PUT'} <= set(
        response.headers['allow'].split(', '))
    assert 'POST' not in response.headers['allow']


def test_a_project_of_a_newer_gbkfit_is_of_another_format(client, root):
    marker = pathlib.Path(root, 'study', gbkfit.project.MARKER)
    marker.write_text(
        f'format: {gbkfit.project.FORMAT}\nversion: 999\n', encoding='utf-8')
    for response in (
            client.get('/api/v1/projects/study'),
            pieces.delete(client, 'galaxies', 'disk')):
        assert response.status_code == 409
        assert response.json()['type'] == 'other-format'
        assert 'newer' in response.json()['detail']


def test_what_the_machine_cannot_do_now_is_unavailable(
        client, quiet, monkeypatch):
    def fail(error):
        def raise_it(*args):
            raise error
        return raise_it

    monkeypatch.setattr(
        'gbkfit_server.workspace.piece_files.write_text',
        fail(OSError(errno.ENOSPC, "No space left on device")))
    monkeypatch.setattr(
        'gbkfit_server.describe.galaxies.param_values',
        fail(MemoryError("no memory left on the device")))
    for response in (
            pieces.create(client, 'comparisons', 'all', {}),
            quiet.post(VALUES, json=dict(project='study', content=RENDERED))):
        assert response.status_code == 503
        assert response.json()['type'] == 'unavailable'
        assert "left on" in response.json()['detail']


def test_a_mistake_of_the_code_is_answered_and_raised(
        client, quiet, monkeypatch):
    # The request is not at fault. After the response the error is
    # raised, so that the web server logs its traceback.
    def fail(*args):
        raise TypeError("a mistake of the code")

    monkeypatch.setattr(
        'gbkfit_server.describe.galaxies.param_values', fail)
    values = dict(project='study', content=RENDERED)
    with pytest.raises(TypeError, match="a mistake of the code"):
        client.post(VALUES, json=values)
    response = quiet.post(VALUES, json=values)
    assert response.status_code == 500
    assert response.json()['type'] == 'failed'
    assert "a mistake of the code" in response.json()['detail']
