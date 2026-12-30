"""
The routes of the projects of the workspace, their notes and their
migration.
"""

import os
import pathlib
import shutil

import pytest
from fastapi.testclient import TestClient

import gbkfit.project
from gbkfit_server.api import create_app
from gbkfit_server.errors import Invalid
from gbkfit_server.server import Server
from gbkfit_server.tasks.executor import LocalExecutor
from gbkfit_server.workspace.projects import (
    delete_project,
    migrate_project,
    rename_project,
)
from gbkfit_server.workspace.workspace import Workspace

import pieces
from answers import described, names_in
from builders import make_older, write_data, write_run


def paths(client):
    """Return the paths of the projects of the workspace."""
    return [each['path'] for each in client.get('/api/v1/projects').json()]


def test_a_project_gives_the_links_of_its_pieces(client):
    # A link leads from a piece to a piece that it names. After the
    # target is deleted, the link stays and is marked as missing.
    def link(folder, name, missing=False):
        return dict(
            source=dict(folder='setups', name='disk'),
            target=dict(folder=folder, name=name), is_missing=missing)
    assert client.get('/api/v1/projects/study').json()['links'] == [
        link('galaxies', 'disk'), link('observations', 'image'),
        link('params', 'disk')]
    pieces.delete(client, 'observations', 'image')
    assert link('observations', 'image', True) in client.get(
        '/api/v1/projects/study').json()['links']


def test_a_dataset_paired_in_a_setup_is_linked_and_follows_its_name(
        client, root):
    # The setup names the dataset in its section `datasets`, so the link
    # and the name follow a renamed dataset
    write_data(root)
    content = pieces.read(client, 'setups', 'disk').json()['content']
    pieces.write(client, 'setups', 'disk', content | dict(datasets=['map']))
    assert dict(
        source=dict(folder='setups', name='disk'),
        target=dict(folder='datasets', name='map'), is_missing=False) \
        in client.get('/api/v1/projects/study').json()['links']
    pieces.rename(client, 'datasets', 'map', 'hi')
    assert pieces.read(client, 'setups', 'disk').json()['content'][
        'datasets'] == ['hi']


def write_notes(client, text, based_on='*', project='study'):
    """
    Write the notes of a project if they have the revision `based_on`.
    """
    return client.put(
        f'/api/v1/notes/{project}', json=dict(text=text),
        headers={'if-match': based_on})


def test_the_notes_of_a_project_are_written_over_those_that_were_read(
        client, root):
    file = pathlib.Path(root, 'study/README.md')
    none = client.get('/api/v1/notes/study').json()
    assert none['text'] == ''
    based_on = f'"{none["revision"]}"'
    first = write_notes(client, '# Notes, é\n', based_on)
    assert first.json()['text'] == '# Notes, é\n'
    again = client.get('/api/v1/notes/study')
    assert first.json() == again.json()
    assert first.headers['etag'] == again.headers['etag'] \
        == f'"{first.json()["revision"]}"'
    assert file.read_text(encoding='utf-8') == '# Notes, é\n'
    # Another client has written the notes since. A change that is based
    # on the old revision is refused, unless the text is the same. A
    # change for any revision is accepted.
    assert write_notes(client, 'mine', based_on).json()['type'] == 'changed'
    assert write_notes(client, '# Notes, é\n', based_on).status_code == 200
    assert file.read_text(encoding='utf-8') == '# Notes, é\n'
    assert write_notes(client, '').json() == none
    assert file.read_text(encoding='utf-8') == ''


def test_a_change_says_what_it_is_based_on(client):
    response = client.put('/api/v1/notes/study', json=dict(text='mine'))
    assert (response.status_code, response.json()['type']) == (
        428, 'revision-needed')
    assert client.get('/api/v1/notes/study').json()['text'] == ''


def test_nothing_is_written_in_a_project_that_is_gone(client, root):
    client.patch('/api/v1/projects/study', json=dict(path='lecture'))
    assert write_notes(client, 'notes').json()['type'] == 'not-found'
    assert os.listdir(root) == ['lecture']


def test_a_project_of_an_older_gbkfit_is_updated_beside_a_copy(client, root):
    def files(folder):
        return {
            path.relative_to(folder): path.read_bytes()
            for path in folder.rglob('*') if path.is_file()}

    def problems(project):
        galaxy = pieces.read(
            client, 'galaxies', 'cloudy', project).json()['content']
        return described(
            client, 'galaxy', galaxy, project=project)['problems']

    def migrated():
        return client.post('/api/v1/migrations', json=dict(project='study'))

    make_older(root)
    study = pathlib.Path(root, 'study')
    write_data(root)
    before = files(study)
    assert client.get('/api/v1/projects/study').json()['is_older']
    assert problems('study')
    assert migrated().json() == dict(project='study', backup='study_old')
    assert files(pathlib.Path(root, 'study_old')) == before
    assert not client.get('/api/v1/projects/study').json()['is_older']
    assert not problems('study')
    # The copy is the project in its old format. Later copies do not
    # replace it.
    assert paths(client) == ['study', 'study_old']
    assert client.get('/api/v1/projects/study_old').json()['is_older']
    assert migrated().json()['type'] == 'wrong-state'
    make_older(root)
    assert migrated().json()['backup'] == 'study_old_2'
    assert files(pathlib.Path(root, 'study_old')) == before
    # If the workspace itself is the project, the copy is beside the
    # workspace
    make_older(root)
    assert migrate_project(Workspace(str(study)), '.').backup \
        == str(study.with_name('study_old_3'))


def test_nothing_is_written_in_a_project_of_an_older_gbkfit(
        client, root, setup):
    write_data(root)
    write_run(root, 'disk/1')
    make_older(root)
    study = pathlib.Path(root, 'study')
    before = sorted(study.rglob('*'))
    responses = [
        pieces.create(client, 'galaxies', 'new', {}, {}),
        pieces.write(client, 'galaxies', 'disk', dict(components=[]), {}),
        pieces.rename(client, 'galaxies', 'disk', 'new'),
        pieces.delete(client, 'galaxies', 'disk'),
        pieces.copy(client, 'galaxies', 'disk'),
        write_notes(client, 'notes'),
        client.post('/api/v1/uploads/new.fits', params=dict(
            project='study'), content=b'data'),
        client.delete('/api/v1/data-files/study/data/map.fits'),
        client.delete('/api/v1/runs/study/runs/disk/1'),
        client.post('/api/v1/runs', json=dict(
            request_id='one', project='study', setup='disk'))]
    for response in responses:
        assert response.json()['type'] == 'other-format', response.url
        assert 'older GBKFIT: update it first' in response.json()['detail']
    assert sorted(study.rglob('*')) == before


def test_a_project_that_cannot_be_updated_is_left_as_it_was(client, root):
    make_older(root)
    broken = pathlib.Path(root, 'study/setups/broken.yaml')
    broken.write_text('galaxies: [', encoding='utf-8')
    response = client.post('/api/v1/migrations', json=dict(project='study'))
    assert response.status_code == 422
    assert 'broken.yaml' in response.json()['detail']
    assert client.get('/api/v1/projects/study').json()['is_older']
    # No copy is left behind
    assert os.listdir(root) == ['study']


def test_projects_are_renamed_and_deleted(client, root):
    response = client.patch('/api/v1/projects/study', json=dict(
        path='studies/ngc1313'))
    assert response.status_code == 200
    assert response.headers['etag'] == f'"{response.json()["revision"]}"' \
        == client.get('/api/v1/projects/studies/ngc1313').headers['etag']
    assert names_in(response.json(), 'galaxies') == ['disk']
    assert paths(client) == ['studies/ngc1313']
    client.post('/api/v1/projects', json=dict(path='other'))
    # These paths do not name a new project
    for path in ('', '.', 'a/', 'other/..'):
        assert client.post('/api/v1/projects', json=dict(
            path=path)).status_code == 422, path
    assert paths(client) == ['other', 'studies/ngc1313']
    for path, refused in {
            'other': 'exists', 'other/inner': 'invalid', '.': 'invalid',
            '': 'invalid', 'a//b': 'invalid', 'a/../b': 'invalid',
            '../out': 'invalid'}.items():
        assert client.patch('/api/v1/projects/studies/ngc1313', json=dict(
            path=path)).json()['type'] == refused, path
    assert client.patch('/api/v1/projects/nothing', json=dict(
        path='x')).status_code == 404
    # A project that is the workspace cannot be deleted or renamed
    inner = Workspace(os.path.join(root, 'studies/ngc1313'))
    with pytest.raises(Invalid):
        delete_project(inner, '.')
    with pytest.raises(Invalid):
        rename_project(inner, '.', 'x')
    assert client.delete('/api/v1/projects/other').status_code == 204
    assert not os.path.exists(os.path.join(root, 'other'))
    assert paths(client) == ['studies/ngc1313']


def test_a_project_is_found_under_any_name_that_it_can_have(client):
    # A project can have the name of a folder that projects themselves
    # have, e.g. data or runs
    for path in ('data', 'runs/first'):
        client.post(
            '/api/v1/projects', json=dict(path=path)).raise_for_status()
    client.patch('/api/v1/projects/study', json=dict(
        path='runs/data')).raise_for_status()
    assert paths(client) == ['data', 'runs/data', 'runs/first']
    # The server does not look for projects in these folders
    for path in ('.lvhis', 'lvhis/.old/one', 'node_modules/one'):
        for ask, project in (
                (client.post, ''), (client.patch, '/data')):
            response = ask(
                f'/api/v1/projects{project}', json=dict(path=path))
            assert response.status_code == 422
            assert path in response.json()['detail']
    assert paths(client) == ['data', 'runs/data', 'runs/first']


def test_a_link_to_a_project_is_a_project(client, root, tmp_path_factory):
    # Only the first link counts as a project: it leads to a project on
    # another disk. The others lead to a folder that is not a project,
    # to the workspace, and to a project that is already listed.
    disk = tmp_path_factory.mktemp('disk')
    shutil.copytree(os.path.join(root, 'study'), disk / 'ngc')
    links = dict(
        far=os.path.relpath(disk / 'ngc', root), folder=disk, circle=root,
        again=os.path.join(root, 'study'))
    for name, target in links.items():
        os.symlink(target, os.path.join(root, name))
    assert paths(client) == ['far', 'study']
    assert names_in(
        client.get('/api/v1/projects/far').json(), 'galaxies') == ['disk']
    # Renaming and deleting change the link and not the project
    client.patch('/api/v1/projects/far', json=dict(
        path='nearby/ngc')).raise_for_status()
    assert paths(client) == ['nearby/ngc', 'study']
    client.delete('/api/v1/projects/nearby/ngc').raise_for_status()
    assert paths(client) == ['study']
    assert gbkfit.project.open(str(disk / 'ngc')).names('galaxies')


def test_a_workspace_that_is_a_project_is_named_by_a_dot(root, token):
    # Many clients remove a dot from a path, even in the form %2E, so an
    # empty name works too
    server = Server(os.path.join(root, 'study'), LocalExecutor())
    with TestClient(
            create_app(server, token, {}),
            headers=dict(authorization=f'Bearer {token}')) as client:
        for name in ('%2E', ''):
            project = client.get(f'/api/v1/projects/{name}').json()
            assert project['path'] == '.', name
            assert client.get(f'/api/v1/notes/{name}').status_code == 200
        [project] = client.get('/api/v1/projects').json()
        assert (project['path'], project['name']) == ('.', 'study')
