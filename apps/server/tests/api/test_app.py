"""
The app of the API: its token, its contract, its pages, and what works
in its event loop.
"""

import asyncio
import json
import pathlib

import pytest
from fastapi.testclient import TestClient

from gbkfit_server.api import create_app, openapi
from gbkfit_server.errors import Cancelled
from gbkfit_server.runs.executor import LocalExecutor
from gbkfit_server.server import Server

from stand_ins import RendersHere


CONTRACT = pathlib.Path(__file__).parents[2] / 'openapi.json'


def test_the_api_needs_the_token(client, token):
    assert client.get('/api/v1/projects').json() == [
        dict(path='study', name='study', problem=None)]
    assert client.get(
        '/api/v1/projects', headers=dict(authorization='Bearer wrong')
    ).status_code == 401
    assert client.get(
        '/api/v1/projects', headers=dict(authorization=''),
        params=dict(token=token)).status_code == 200


def test_the_server_says_which_it_is_and_which_folder_it_serves(
        server, client, root):
    said = client.get('/api/v1/server').json()
    assert (said['name'], said['pages']) == ('gbkfit-server', [])
    assert said['workspace'] == dict(
        folder=root, name=pathlib.Path(root).name, is_project=False)
    # The same as long as it runs, and another once it is started again
    again = Server(root, LocalExecutor(), renders=RendersHere(root))
    assert server.identity(()).instance == said['instance']
    assert again.identity(()).instance != said['instance']


def test_the_devices_of_the_machine_are_listed(client):
    first = client.get('/api/v1/devices').json()[0]
    assert first == dict(
        name='Processor', driver=dict(type='host'), memory=None)


def test_the_contract_is_that_of_the_api():
    # Python -m gbkfit_server.api > openapi.json writes it
    assert json.loads(CONTRACT.read_text()) == openapi()


def test_an_operation_is_called_by_a_verb_and_is_of_a_subject():
    operations = [
        operation for path in openapi()['paths'].values()
        for operation in path.values()]
    names = [operation['operationId'] for operation in operations]
    assert len(set(names)) == len(names)
    assert {name.split('_')[0] for name in names} == {
        'check', 'compare', 'create', 'cut', 'delete', 'describe',
        'evaluate', 'export', 'follow', 'format', 'import', 'keep', 'list',
        'migrate', 'read', 'rename', 'render', 'resume', 'start', 'stop',
        'update', 'upload', 'write'}
    assert all(len(operation['tags']) == 1 for operation in operations)


def test_an_answer_without_content_is_of_no_type(client):
    for path in ('/pieces/setups/disk?project=study', '/projects/study'):
        answer = client.delete(
            f'/api/v1{path}', headers={'if-match': '*'})
        assert answer.status_code == 204, path
        assert 'content-type' not in answer.headers


def test_the_contract_says_what_each_body_is_as_openapi_does():
    # In a schema: OpenAPI 3.1 has no other place for it
    contract = openapi()
    names = contract['components']['schemas']
    assert 'ServerEvent' in names
    for path, operations in contract['paths'].items():
        for operation in operations.values():
            for body in (operation.get('requestBody', {}),
                         *operation['responses'].values()):
                for content in body.get('content', {}).values():
                    assert set(content) == {'schema'}, path
                    assert content['schema'], path


def requests_of_projects():
    """
    Yield the path and a request of each route whose request names the
    project it works in: one that does not exist.
    """
    given = dict(
        project='gone', family='psf', path='study/params/disk.yaml',
        folder='psfs', content={}, task='prep_pixel_brightness', options={})
    contract = openapi()
    for path, route in contract['paths'].items():
        content = route.get('post', {}).get('requestBody', {}).get(
            'content', {}).get('application/json')
        if content is None:
            continue
        for each in content['schema'].get('oneOf', [content['schema']]):
            schema = contract['components']['schemas'][
                each['$ref'].rsplit('/', 1)[-1]]
            options = schema['properties']
            needed = schema.get('required', ())
            if 'project' in needed:
                yield f'/api/v1{path}', {
                    name: given.get(name, {} if options[name].get(
                        'type') == 'object' else 'nothing')
                    for name in needed} | {
                    name: option['const'] for name, option in options.items()
                    if 'const' in option}


@pytest.mark.parametrize('path, request_', [
    pytest.param(*request, id=request[0].removeprefix('/api/v1/'))
    for request in requests_of_projects()])
def test_a_project_that_is_gone_is_not_found(client, path, request_):
    response = client.post(path, json=request_)
    assert response.status_code == 404
    assert response.json()['detail'] == "no project 'gone'"


def test_what_a_project_that_is_gone_had_is_not_found(client):
    for path in ('projects/gone', 'runs?project=gone'):
        response = client.get(f'/api/v1/{path}')
        assert response.status_code == 404
        assert response.json()['detail'] == "no project 'gone'"
    response = client.get('/api/v1/runs/gone%2Fruns%2Fdisk%2F1/curves')
    assert response.status_code == 404
    assert response.json()['detail'] == 'no run 1 of disk'


def test_the_renders_are_stopped_in_the_loop(server, client, monkeypatch):
    # That of the server, in which they render: what they keep is not
    # for other threads
    loops = []
    monkeypatch.setattr(server.renders, 'stop', lambda id_: loops.append(
        asyncio.get_running_loop()))
    assert client.post('/api/v1/renders/one/stop').status_code == 204
    assert len(loops) == 1


def test_a_render_hears_that_its_client_goes_away(server, token, monkeypatch):
    heard = []

    async def render(request, gone):
        await gone()
        heard.append(request.title)
        raise Cancelled("the client went away")
    monkeypatch.setattr(server.renders, 'render', render)

    async def main():
        # The request, and then the end of its connection
        body = json.dumps(dict(project='study', content={})).encode()
        received = [
            dict(type='http.request', body=body), dict(type='http.disconnect')]
        sent = []

        async def receive():
            return received.pop(0)

        async def send(message):
            sent.append(message)
        await create_app(server, token, {})(dict(
            type='http', method='POST', path='/api/v1/renders/galaxy-maps',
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
        assert client.get(
            '/api/v1/server', params=dict(token=token)).json()['pages'] \
            == ['studio']


def test_without_pages_the_link_leads_to_what_the_server_says(client, token):
    response = client.get(f'/?token={token}')
    assert response.json()['name'] == 'gbkfit-server'
