"""The routes of the pieces of projects."""

import datetime
import json
import pathlib

import pytest

from gbkfit.config import config_text

import pieces
from answers import names_in
from builders import write_data, write_run


def project_of(client, path='study'):
    """Return the index of a project."""
    return client.get(f'/api/v1/projects/{path}').json()


def test_projects_and_pieces_are_created_from_templates(client, root):
    response = client.post('/api/v1/projects', json=dict(path='new'))
    assert response.status_code == 201
    assert response.json()['pieces'] == []
    assert client.post('/api/v1/projects', json=dict(
        path='new/inner')).status_code == 422
    response = pieces.create(client, 'galaxies', 'disk', project='new')
    assert response.status_code == 201
    disk = response.json()
    assert disk['file'] == 'new/galaxies/disk.yaml'
    # A new galaxy has the defaults of its parameters, so it has no
    # values
    assert disk['values'] == {} and disk['content']['components']
    assert 'type: line_thin_disk' in pathlib.Path(
        root, disk['file']).read_text(encoding='utf-8')
    assert pieces.create(
        client, 'galaxies', 'disk', project='new').status_code == 409
    assert [each['path'] for each in client.get('/api/v1/projects').json()] \
        == ['new', 'study']


def test_a_piece_is_created_with_its_content_and_read(client, root):
    content = dict(type='pixel_spectra', data=['data/cube.fits', 'SCI'])
    created = pieces.create(client, 'datasets', 'kmos', content)
    piece = created.json()
    assert (piece['content'], piece['values']) == (content, None)
    file = pathlib.Path(root, piece['file'])
    assert datetime.datetime.fromisoformat(piece['modified']).timestamp() \
        == pytest.approx(file.stat().st_mtime)
    response = pieces.read(client, 'datasets', 'kmos')
    assert response.json() == piece
    assert response.headers['etag'] == created.headers['etag'] \
        == f'"{piece["revision"]}"'
    missing = pieces.read(client, 'datasets', 'no').json()
    assert (missing['type'], missing['detail']) == (
        'not-found', "no piece 'no' of datasets")


def test_json_pieces_are_pieces_too(client, root):
    psf = dict(type='gauss', sigma=1.5)
    path = 'study/psfs/wide.json'
    file = pathlib.Path(root, path)
    file.write_text(json.dumps(psf), encoding='utf-8')
    [wide] = [each for each in project_of(client)['pieces']
              if each['folder'] == 'psfs']
    assert (wide['name'], wide['type'], wide['file']) == (
        'wide', 'gauss', path)
    assert pieces.read(client, 'psfs', 'wide').json()['content'] == psf
    assert pieces.write(
        client, 'psfs', 'wide', dict(psf, sigma=2.0)).status_code == 200
    assert json.loads(file.read_text(encoding='utf-8')) \
        == dict(psf, sigma=2.0)
    assert pieces.rename(client, 'psfs', 'wide', 'beam').json()['file'] \
        == 'study/psfs/beam.json'


def test_the_pieces_of_a_folder_say_which_cannot_be_read(client, root):
    psfs = pathlib.Path(root, 'study/psfs')
    (psfs / 'beam.yaml').write_text('type: gauss', encoding='utf-8')
    (psfs / 'half.yaml').write_text('type: {', encoding='utf-8')
    (psfs / 'twice.yaml').write_text('type: gauss', encoding='utf-8')
    (psfs / 'twice.json').write_text('{}', encoding='utf-8')
    beam, half, twice = client.get('/api/v1/pieces', params=dict(
        project='study', folder='psfs')).json()
    assert beam == pieces.read(client, 'psfs', 'beam').json()
    assert half['file'] == 'study/psfs/half.yaml'
    [problem] = half['problems']
    assert problem['message'].startswith("cannot read 'study/psfs/half.yaml'")
    assert twice['problems'][0]['message'].endswith(
        "has a YAML and a JSON file; keep one")
    assert client.get('/api/v1/pieces', params=dict(
        project='study', folder='data')).status_code == 422
    # A piece that cannot be read can still be deleted
    assert pieces.delete(client, 'psfs', 'half').status_code == 204


def test_pieces_are_renamed_with_their_names_and_deleted(client):
    renamed = pieces.rename(client, 'observations', 'image', 'sky/image')
    assert renamed.json()['file'] == 'study/observations/sky/image.yaml'
    assert pieces.read(client, 'setups', 'disk').json()['content'][
        'observations'] == 'sky/image'
    for name in ('../x', 'a/../b', './b', 'a//b', ''):
        assert pieces.rename(client, 'galaxies', 'disk', name).status_code \
            == 422, name
    assert pieces.delete(client, 'observations', 'sky/image').status_code \
        == 204
    assert names_in(project_of(client), 'observations') == []
    assert pieces.delete(client, 'observations', 'sky/image').status_code \
        == 404


def test_a_piece_changed_since_it_was_read_is_not_written_over(client):
    read = pieces.create(client, 'psfs', 'beam', dict(sigma=1)).json()
    mine = pieces.write(
        client, 'psfs', 'beam', dict(sigma=2), based_on=read['revision'])
    assert mine.json()['content'] == dict(sigma=2)
    # Another client read the piece before this change. Its changes are
    # refused, unless they are for any revision.
    for change in (
            lambda based_on: pieces.write(
                client, 'psfs', 'beam', dict(sigma=3), based_on=based_on),
            lambda based_on: pieces.rename(
                client, 'psfs', 'beam', 'wide', based_on=based_on),
            lambda based_on: pieces.delete(
                client, 'psfs', 'beam', based_on=based_on)):
        response = change(read['revision'])
        assert response.status_code == 412
        assert response.json()['type'] == 'changed'
    assert pieces.read(client, 'psfs', 'beam').json() == mine.json()
    assert pieces.write(client, 'psfs', 'beam', dict(sigma=3)).json()[
        'content'] == dict(sigma=3)


def test_what_a_piece_has_already_is_not_written(client, root):
    piece = pieces.create(
        client, 'psfs', 'beam', dict(type='gauss', sigma=1.0)).json()
    file = pathlib.Path(root, piece['file'])
    written = file.stat()
    # The same content is accepted for an old revision, e.g. when a
    # client sends a request again. Numbers of another type and options
    # in another order count as the same.
    again = pieces.write(
        client, 'psfs', 'beam', dict(sigma=1, type='gauss'), based_on='old')
    assert again.json() == piece
    assert file.stat().st_ino == written.st_ino


def test_a_galaxy_is_written_with_its_values(client, root):
    disk = pieces.read(client, 'galaxies', 'disk').json()
    params = pathlib.Path(root, 'study/params/disk.yaml')
    params.write_text(
        '# Mine\nproperties: {xpos: 0}\npriors: {xpos: uniform}\n',
        encoding='utf-8')
    changed = pieces.write(
        client, 'galaxies', 'disk', dict(disk['content'], name='thin'),
        dict(xpos=1.5)).json()
    assert changed['content']['name'] == 'thin'
    assert changed['values'] == dict(xpos=1.5)
    # The comments and the other options of the parameters stay
    assert params.read_text(encoding='utf-8') \
        == '# Mine\nproperties: {xpos: 1.5}\npriors: {xpos: uniform}\n'
    for missing in (
            pieces.write(client, 'galaxies', 'disk', disk['content']),
            pieces.create(client, 'lenses', 'sie', dict(name='lens'))):
        assert missing.status_code == 422
        assert missing.json()['problems'][0]['path'] == ['values']
    # Only galaxies and lenses have values
    assert pieces.write(
        client, 'params', 'disk', {}, dict(xpos=1)).status_code == 422
    made = pieces.create(
        client, 'galaxies', 'gas', disk['content'], dict(xpos=2)).json()
    assert pieces.read(client, 'galaxies', 'gas').json() == made
    assert pieces.read(client, 'params', 'gas').json()['content'] \
        == dict(properties=dict(xpos=2))
    pieces.create(client, 'galaxies', 'bare', {}, {})
    assert 'bare' not in names_in(project_of(client), 'params')


def test_a_galaxy_is_renamed_with_its_values(client):
    # The piece in params/ with the name of the galaxy is renamed too,
    # and so are the names in the setups. If params/ already has a piece
    # with the new name, the galaxy is not renamed.
    response = pieces.rename(client, 'galaxies', 'disk', 'thin')
    assert response.json()['file'] == 'study/galaxies/thin.yaml'
    project = project_of(client)
    assert names_in(project, 'galaxies') == ['thin']
    assert names_in(project, 'params') == ['thin']
    setup = pieces.read(client, 'setups', 'disk').json()['content']
    assert (setup['galaxies'], setup['params']) == (['thin'], ['thin'])
    pieces.create(client, 'params', 'thick', {})
    assert pieces.rename(client, 'galaxies', 'thin', 'thick').status_code \
        == 409
    assert names_in(project_of(client), 'galaxies') == ['thin']


def test_a_galaxy_is_deleted_with_its_values(client):
    # The piece in params/ with the name of the galaxy is deleted too,
    # so that a new galaxy with this name does not get the old values
    assert pieces.delete(client, 'galaxies', 'disk').status_code == 204
    project = project_of(client)
    assert names_in(project, 'galaxies') == names_in(project, 'params') == []


def copied(client, folder, name):
    """Copy a piece of the project, and return the name of the copy."""
    response = pieces.copy(client, folder, name)
    assert response.status_code == 201, response.json()
    assert response.json()['folder'] == folder
    return response.json()['name']


def test_a_galaxy_is_copied_with_its_values(client, root):
    study = pathlib.Path(root, 'study')

    def text(path):
        return (study / path).read_text(encoding='utf-8')

    (study / 'galaxies/disk.yaml').write_text(
        '# Of the lecture\n' + text('galaxies/disk.yaml'), encoding='utf-8')
    assert copied(client, 'galaxies', 'disk') == 'disk_copy'
    for folder in ('galaxies', 'params'):
        assert text(f'{folder}/disk_copy.yaml') == text(f'{folder}/disk.yaml')
    # The copy of a copy gets the next number. A name is taken if
    # params/ has a piece with it, even without a galaxy.
    (study / 'params/disk_copy_2.yaml').write_text(
        'properties: {}', encoding='utf-8')
    assert copied(client, 'galaxies', 'disk_copy') == 'disk_copy_3'
    # The copy is in the folder of the original, and has its format
    (study / 'galaxies/thin').mkdir()
    (study / 'galaxies/thin/old.json').write_text('{}', encoding='utf-8')
    assert copied(client, 'galaxies', 'thin/old') == 'thin/old_copy'
    assert (study / 'galaxies/thin/old_copy.json').exists()
    assert not (study / 'params/thin').exists()
    assert pieces.copy(client, 'galaxies', 'none').status_code == 404
    # The copy can have a given name that is not taken
    new = dict(kind='copy', project='study', folder='psfs', source='beam')
    pieces.create(client, 'psfs', 'beam')
    for name, status in {'sky/wide': 201, 'beam': 409, '../x': 422, 'a/./b': 422}.items():
        assert client.post('/api/v1/pieces', json=dict(
            new, name=name)).status_code == status, name


def test_a_setup_is_copied_without_runs(client, root):
    write_run(root, 'disk/1')
    # These runs are left from a setup that was deleted
    write_run(root, 'disk_copy/1')
    assert copied(client, 'setups', 'disk') == 'disk_copy_2'
    runs = client.get('/api/v1/runs', params=dict(project='study')).json()
    assert [run['setup'] for run in runs['runs']] == ['disk', 'disk_copy']


def test_a_dataset_and_its_copy_do_not_lose_the_files_of_the_other(
        client, root):
    write_data(root)
    assert copied(client, 'datasets', 'map') == 'map_copy'
    pieces.delete(client, 'datasets', 'map')
    data = '/api/v1/data-files/study/data/map.fits'
    response = client.delete(data)
    assert response.status_code == 409
    assert 'datasets/map_copy.yaml names it' in response.json()['detail']
    pieces.delete(client, 'datasets', 'map_copy')
    assert client.delete(data).status_code == 204


def test_comparisons_are_pieces_of_the_studio(client, root):
    # The library has no comparisons, so the server writes their files
    # itself. A comparison names runs, and its links lead to the
    # datasets of the project that these runs fitted.
    write_data(root)
    write_run(root, 'disk/1', ['datasets/map.yaml', 'datasets/gone.yaml'])
    content = dict(runs=['runs/disk/1', 'runs/disk/9'])
    created = pieces.create(client, 'comparisons', 'all/first', content)
    assert created.json()['file'] == 'study/comparisons/all/first.yaml'
    assert created.json()['content'] == content
    project = project_of(client)
    assert names_in(project, 'comparisons') == ['all/first']
    assert [link for link in project['links']
            if link['source']['folder'] == 'comparisons'] == [dict(
                source=dict(folder='comparisons', name='all/first'),
                target=dict(folder='datasets', name='map'), is_missing=False)]
    assert pieces.write(
        client, 'comparisons', 'all/first', dict(runs=[])).json()[
            'content'] == dict(runs=[])
    renamed = pieces.rename(client, 'comparisons', 'all/first', 'second')
    assert renamed.json()['file'] == 'study/comparisons/second.yaml'
    assert not pathlib.Path(root, 'study/comparisons/all').exists()
    for name in ('../x', 'a//b'):
        assert pieces.create(client, 'comparisons', name).status_code == 422
    assert pieces.create(client, 'comparisons', 'second').status_code == 409
    assert pieces.delete(client, 'comparisons', 'second').status_code == 204
    assert names_in(project_of(client), 'comparisons') == []


def test_pieces_are_updated_and_their_comments_stay(client, root):
    # The comment of the template stays, because it does not depend on
    # the values. The comments of the user stay too.
    file = pathlib.Path(
        root, pieces.create(client, 'psfs', 'beam').json()['file'])
    content = dict(type='moffat', alpha=1.2, beta=3)
    assert pieces.write(client, 'psfs', 'beam', content).json()['content'] \
        == content
    text = file.read_text(encoding='utf-8')
    assert text.startswith('# A PSF')
    file.write_text('# mine\n' + text, encoding='utf-8')
    pieces.write(client, 'psfs', 'beam', dict(content, beta=4))
    assert file.read_text(encoding='utf-8').startswith('# mine')
    assert pieces.write(client, 'psfs', 'no', content).status_code == 404


def test_the_text_of_a_piece_is_that_a_project_writes(client):
    content = dict(
        type='pixel_moments',
        moment0=dict(data=dict(file='data/m0.fits', hdu='SCI'), unit='K'),
        rpix=[10.5, 12.0])
    response = client.post('/api/v1/piece-text', json=dict(content=content))
    assert response.status_code == 200
    text = response.json()['text']
    assert text == config_text(content)
    assert text.splitlines() == [
        'type: pixel_moments', 'moment0:',
        '  data: {file: data/m0.fits, hdu: SCI}', '  unit: K',
        'rpix: [10.5, 12.0]']
