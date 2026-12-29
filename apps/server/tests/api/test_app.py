"""
The app of the API: its token, its contract, its errors, its pages, and
what works in its event loop.
"""

import asyncio
import json
import pathlib

import pytest
from fastapi.testclient import TestClient

from gbkfit_server.api import create_app, openapi
from gbkfit_server.errors import Cancelled

from builders import RENDERED


CONTRACT = pathlib.Path(__file__).parents[2] / 'openapi.json'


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
        'gbkfit_server.describe.galaxies.param_values', fail)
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


def test_a_render_hears_that_its_client_goes_away(server, token, monkeypatch):
    heard = []

    async def render(request, gone):
        await gone()
        heard.append(request.title)
        raise Cancelled("the client went away")
    monkeypatch.setattr(server.renders, 'render', render)

    async def main():
        # The request, and then the end of its connection
        body = json.dumps(dict(project='study', galaxy={})).encode()
        received = [
            dict(type='http.request', body=body), dict(type='http.disconnect')]
        sent = []

        async def receive():
            return received.pop(0)

        async def send(message):
            sent.append(message)
        await create_app(server, token, {})(dict(
            type='http', method='POST', path='/api/v1/views/galaxy',
            query_string=b'', headers=[
                (b'authorization', f'Bearer {token}'.encode()),
                (b'content-type', b'application/json')]), receive, send)
        return sent[0]['status']

    assert asyncio.run(main()) == 409
    assert heard == ['a galaxy, sky']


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
