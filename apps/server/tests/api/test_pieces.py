"""The routes of the pieces and the setups of projects."""

import json
import pathlib

from gbkfit.config import config_text

from answers import names_in
from builders import write_data, write_run


def test_projects_and_pieces_are_created_from_templates(client):
    response = client.post('/api/v1/projects', json=dict(path='new'))
    assert response.status_code == 201
    assert response.json()['pieces'] == []
    assert client.post('/api/v1/projects', json=dict(
        path='new/inner')).status_code == 422
    path = client.post('/api/v1/pieces', json=dict(
        project='new', folder='galaxies', name='disk')).json()
    assert path == 'new/galaxies/disk.yaml'
    assert 'type: line_thin_disk' in client.get(f'/api/v1/files/{path}').text
    assert client.post('/api/v1/pieces', json=dict(
        project='new', folder='galaxies', name='disk')).status_code == 409
    assert [each['path'] for each in client.get('/api/v1/projects').json()] \
        == ['new', 'study']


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
    path = 'study/psfs/wide.json'
    [wide] = [each for each in info['pieces'] if each['folder'] == 'psfs']
    assert (wide['name'], wide['type'], wide['file']) == (
        'wide', 'gauss', path)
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
    ).status_code == 422
    assert client.patch(
        '/api/v1/pieces/study/data/disk.yaml', json=dict(name='x')
    ).status_code == 404
    assert client.delete(
        '/api/v1/pieces/study/observations/sky/image.yaml').status_code == 204
    assert names_in(
        client.get('/api/v1/projects/study').json(), 'observations') == []
    assert client.delete(
        '/api/v1/pieces/study/observations/sky/image.yaml').status_code == 404


def test_a_galaxy_is_renamed_with_its_values(client):
    # The piece of params of its name follows it, and the setups that
    # name either; a piece of params of the new name stops the rename
    response = client.patch(
        '/api/v1/pieces/study/galaxies/disk.yaml', json=dict(name='thin'))
    assert response.json() == 'study/galaxies/thin.yaml'
    project = client.get('/api/v1/projects/study').json()
    assert names_in(project, 'galaxies') == ['thin']
    assert names_in(project, 'params') == ['thin']
    setup = client.get('/api/v1/pieces/study/setups/disk.yaml').json()
    assert (setup['galaxies'], setup['params']) == (['thin'], ['thin'])
    client.post('/api/v1/pieces', json=dict(
        project='study', folder='params', name='thick', content={}))
    assert client.patch(
        '/api/v1/pieces/study/galaxies/thin.yaml', json=dict(name='thick')
    ).status_code == 409
    assert names_in(
        client.get('/api/v1/projects/study').json(), 'galaxies') == ['thin']


def test_a_galaxy_is_deleted_with_its_values(client):
    # The piece of params of its name goes too: a new galaxy of the
    # name does not take the values of the one deleted
    assert client.delete(
        '/api/v1/pieces/study/galaxies/disk.yaml').status_code == 204
    project = client.get('/api/v1/projects/study').json()
    assert names_in(project, 'galaxies') == names_in(project, 'params') == []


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
    runs = client.get('/api/v1/runs', params=dict(project='study')).json()
    assert [run['setup'] for run in runs['runs']] == ['disk', 'disk_copy']


def test_a_dataset_and_its_copy_do_not_lose_the_files_of_the_other(
        client, root):
    write_data(root)
    assert copied(client, 'datasets/map.yaml') == 'map_copy'
    client.delete('/api/v1/pieces/study/datasets/map.yaml')
    data = '/api/v1/data/study/data/map.fits'
    response = client.delete(data)
    assert response.status_code == 409
    assert 'datasets/map_copy.yaml names it' in response.json()['detail']
    client.delete('/api/v1/pieces/study/datasets/map_copy.yaml')
    assert client.delete(data).status_code == 204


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
    project = client.get('/api/v1/projects/study').json()
    assert names_in(project, 'comparisons') == ['all/first']
    links = project['links']
    assert [link for link in links
            if link['source']['folder'] == 'comparisons'] == [dict(
                source=dict(folder='comparisons', name='all/first'),
                target=dict(folder='datasets', name='map'), is_missing=False)]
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
        == 422
    assert client.delete(f'/api/v1/pieces/{path}').status_code == 204
    assert names_in(
        client.get('/api/v1/projects/study').json(), 'comparisons') == []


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
