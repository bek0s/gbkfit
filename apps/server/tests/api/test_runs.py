"""
The routes of the runs of projects, and of the changes of their recipes.
"""

import json
import pathlib
import time
from concurrent import futures

import pytest
import ruamel.yaml
from fastapi.testclient import TestClient

import gbkfit.outputs
from gbkfit_server.api import create_app
from gbkfit_server.server import Server
from gbkfit_server.workspace.pieces import rename_piece
from gbkfit_server.workspace.revisions import ANY

import pieces
from answers import names_in
from builders import write_data, write_run, write_run_of
from stand_ins import HeldExecutor, RendersHere, write_fit


yaml = ruamel.yaml.YAML(typ='safe')


SETUP = dict(kind='setup', project='study', setup='disk')


def compared(client, of, since):
    """
    Ask for the changes of a recipe since another. A recipe is the id of
    a run or the subject of the request.
    """
    return client.post('/api/v1/recipe-changes', json={
        name: dict(kind='run', run_id=recipe)
        if isinstance(recipe, str) else recipe
        for name, recipe in dict(of=of, since=since).items()})


def changes(client, of, since):
    """Return the changes of a recipe since another."""
    return compared(client, of, since).json()['changes']


def turn(client, posa):
    """Change the position angle of the galaxy of the setup."""
    disk = pieces.read(client, 'galaxies', 'disk').json()
    pieces.write(
        client, 'galaxies', 'disk', disk['content'],
        disk['values'] | dict(posa=posa))


@pytest.mark.usefixtures('fittable')
def test_a_recipe_says_what_changed_since_a_run_that_waits(
        root, token):
    # Run a starts and run b waits. Neither has written a file.
    server = Server(root, HeldExecutor(), renders=RendersHere(root))
    with TestClient(
            create_app(server, token, {}),
            headers=dict(authorization=f'Bearer {token}')) as client:
        runs = [start(client, name).json()['id'] for name in 'ab']
        assert runs_of(client)[runs[1]]['state'] == 'queued'
        assert [changes(client, SETUP, run_id) for run_id in runs] == [[], []]
        turn(client, 31)
        for run_id in runs:
            [change] = changes(client, SETUP, run_id)
            assert (change['before'], change['after']) == (
                dict(value=30), dict(value=31))


def test_a_recipe_says_what_changed_since_a_run(client, root):
    # The recipe has not changed at first. Then a value in a piece
    # changes. A later run has the same change.
    first = write_run_of(root, 'disk', 1)
    assert changes(client, SETUP, first) == []
    turn(client, 31)
    posa = dict(
        path=['params', 'properties', 'posa'], owners=[None] * 3,
        before=dict(value=30), after=dict(value=31))
    assert changes(client, SETUP, first) == [posa]
    later = write_run_of(root, 'disk', 2)
    assert changes(client, later, first) == [posa]


def test_a_recipe_that_cannot_be_read_is_not_compared(client, root, setup):
    run_id = write_run_of(root, 'disk', 1)
    for other in ('study/runs/disk/9', SETUP | dict(setup='gone')):
        assert compared(client, run_id, other).status_code == 404
        assert compared(client, other, run_id).status_code == 404
    pathlib.Path(root, run_id, 'config.yaml').write_text(
        'galaxies: [', encoding='utf-8')
    refused = compared(client, SETUP, run_id)
    assert refused.json()['type'] == 'invalid'
    assert 'the recipe of the run' in refused.json()['detail']
    pathlib.Path(root, setup).write_text(
        'galaxies: [', encoding='utf-8')
    assert compared(client, SETUP, SETUP).status_code == 422


def runs_of(client, project='study'):
    """Return the runs of a project by their id."""
    answer = client.get('/api/v1/runs', params=dict(project=project))
    assert answer.status_code == 200, answer.json()
    return {run['id']: run for run in answer.json()['runs']}


def start(client, request_id='one', **given):
    """
    Ask for a run of the setup of the project, and return the response.
    """
    return client.post('/api/v1/runs', json=dict(
        request_id=request_id, project='study', setup='disk') | given)


@pytest.mark.usefixtures('fittable')
def test_a_run_has_its_name_as_it_is_asked_for(client):
    answer = start(client)
    assert answer.status_code == 201
    run = answer.json()
    assert (run['id'], run['setup'], run['number']) == (
        'study/runs/disk/1', 'disk', 1)
    assert start(client).json()['id'] == run['id']
    for _ in range(600):
        [now] = runs_of(client).values()
        if 'can_resume' in now and now['state'] != 'running':
            break
        time.sleep(0.1)
    assert (now['state'], now['can_resume']) == ('complete', False)
    refused = client.post('/api/v1/runs/study/runs/disk/1/resume')
    assert refused.status_code == 409
    assert refused.json()['type'] == 'wrong-state'
    assert refused.json()['detail'] == (
        "disk, run 1 cannot go on: it is complete")


@pytest.mark.usefixtures('fittable')
def test_a_setup_with_errors_is_not_run(client):
    # No run is made. All problems are reported, each at the path of its
    # option.
    setup = pieces.read(client, 'setups', 'disk').json()['content']
    for content, paths, places in (
            (setup | dict(
                observations=dict(type='pixel_brightness', steps=1),
                fitter=dict(type='scipy.least_squares', tol=1)),
             [['observations', 0], ['fitter']],
             ['observations[0]: ', 'fitter: ']),
            ({k: v for k, v in setup.items() if k != 'fitter'}, [[]], [''])):
        pieces.write(client, 'setups', 'disk', content)
        refused = start(client)
        assert refused.status_code == 422
        problems = refused.json()['problems']
        assert [problem['path'] for problem in problems] == paths
        assert refused.json()['detail'] == \
            "the setup 'disk' cannot be fitted: " + '; '.join(
                place + problem['message']
                for place, problem in zip(places, problems, strict=True))
        assert runs_of(client) == {}
    # The same request id can be used again after a refusal
    pieces.write(client, 'setups', 'disk', setup)
    assert start(client).status_code == 201


def test_a_run_is_asked_for_of_what_is_there(client):
    assert start(client, setup='gone').json()['detail'] == "no setup 'gone'"
    assert start(client, project='gone').status_code == 404
    assert start(client, more=1).status_code == 422


def test_a_run_that_is_not_there_is_not_found(client, root):
    write_run(root, 'thin/disk/1')
    for method, path in (
            ('get', ''), ('delete', ''), ('post', '/stop'),
            ('post', '/resume')):
        def ask(run_id, method=method, path=path):
            return client.request(
                method, f'/api/v1/runs/{run_id}{path}',
                json={} if path == '/stop' else None)
        answer = ask('study/runs/thin/disk/77')
        assert answer.status_code == 404
        assert answer.json()['detail'] == 'thin/disk, run 77 does not exist'
        # This path does not have the form of a run
        assert ask('study/runs/thin/disk').status_code == 404


def test_the_list_says_what_each_run_is(client, root):
    write_data(root)
    write_run(root, 'disk/1', datasets=['datasets/map.yaml', None])
    pathlib.Path(root, 'study/runs/disk/2').mkdir()
    # This folder is not a run, because its name is not a number
    pathlib.Path(root, 'study/runs/disk/old').mkdir()
    broken = write_run(root, 'thin/disk/1') / 'gbkfit.json'
    broken.write_text('{')
    write_run(root, 'discs/joint/2', datasets=[
        None, 'datasets/map.yaml', 'setups/disk.yaml'])
    joint, first, second, third = runs_of(client).values()
    # A joint fit of three observations: without data, with a dataset of
    # the project, and with a dataset that is given by its options
    assert joint['datasets'] == [
        dict(observation_index=1, name='map'),
        dict(observation_index=2, name=None)]
    assert first['state'] == 'complete'
    assert first['datasets'] == [
        dict(observation_index=0, name='map')]
    assert first['statistics'] is None and first['warnings'] == []
    assert second == dict(
        state='unreadable', id='study/runs/disk/2', project='study',
        setup='disk', number=2, order=second['order'],
        problem="it never started, or failed before it wrote anything")
    assert third['state'] == 'unreadable' and third['setup'] == 'thin/disk'
    assert third['problem'].startswith('its gbkfit.json cannot be read: ')
    assert root not in third['problem']


def test_runs_of_the_same_data_say_so(client, root):
    # A single dataset and a list with only this dataset are the same
    # data
    data = dict(type='pixel_brightness', data='data/map.fits')
    for number, changes in enumerate((
            dict(datasets=data), dict(datasets=[data]),
            dict(datasets=[data], fitter=dict(type='emcee')),
            dict(datasets=[data | dict(error=0.1)]),
            dict(datasets=[data], likelihoods=dict(noise='poisson'))), 1):
        write_run_of(root, 'disk', number, **changes)
    alone, listed, fitted, errors, noise = (
        run['data_revision'] for run in runs_of(client).values())
    assert alone == listed == fitted
    assert len({alone, errors, noise}) == 3


def compared_runs(client):
    """Return the runs that the comparison 'both' names."""
    return pieces.read(client, 'comparisons', 'both').json()['content'][
        'runs']


def test_a_run_is_deleted_and_leaves_its_comparisons(client, root):
    first, second = write_run(root, 'disk/1'), write_run(root, 'disk/2')
    pieces.create(
        client, 'comparisons', 'both',
        dict(runs=['runs/disk/1', 'runs/disk/2']))
    assert client.delete('/api/v1/runs/study/runs/disk/2').status_code == 204
    assert first.exists() and not second.exists()
    assert compared_runs(client) == ['runs/disk/1']
    # The folder of the runs of a setup is deleted with its last run
    assert client.delete('/api/v1/runs/study/runs/disk/1').status_code == 204
    assert not first.parent.exists() and compared_runs(client) == []


def test_only_a_run_that_has_ended_is_deleted(client, root):
    def delete(path):
        return client.delete(f'/api/v1/runs/{path}')

    run = write_run(root, 'disk/1')
    study = pathlib.Path(root, 'study')
    # A folder with a number that has files of the user, a folder
    # outside runs/, the folder above the runs, and a folder inside a
    # run are not deleted
    notes = study / 'runs/disk/2/notes.txt'
    elsewhere = study / 'data/3/notes.txt'
    for path in (notes, elsewhere):
        path.parent.mkdir(parents=True)
        path.write_text('mine')
    assert delete('study/runs/disk/2').json()['type'] == 'wrong-state'
    for path in ('study', 'study/runs', 'study/runs/disk', 'study/data/3',
                 'study/runs/disk/1/fit', 'study/runs/disk/9', '../out'):
        assert delete(path).status_code in (404, 422), path
    assert run.exists() and notes.exists() and elsewhere.exists()
    # A run that failed before it wrote a file is an empty folder
    (study / 'runs/disk/3').mkdir()
    assert delete('study/runs/disk/3').status_code == 204
    # A run that is not finished cannot be deleted
    with gbkfit.outputs.create(str(study / 'runs/disk/4'), 'fit'):
        response = delete('study/runs/disk/4')
    assert response.status_code == 409
    assert 'disk, run 4 is waiting or running' in response.json()['detail']
    assert delete('study/runs/disk/4').status_code == 204


def test_a_setup_is_renamed_with_its_runs(client, root):
    write_run(root, 'disk/1')
    write_run(root, 'disk/3')
    # A run of another setup, whose name begins with the name of the
    # first
    other = write_run(root, 'disk/thick/1')
    pieces.create(
        client, 'comparisons', 'both',
        dict(runs=['runs/disk/3', 'runs/disk/thick/1']))
    assert pieces.rename(client, 'setups', 'disk', 'old/thin/disk') \
        .status_code == 200
    assert list(runs_of(client)) == [
        'study/runs/disk/thick/1', 'study/runs/old/thin/disk/1',
        'study/runs/old/thin/disk/3']
    assert compared_runs(client) == [
        'runs/old/thin/disk/3', 'runs/disk/thick/1']
    assert other.exists()
    # The files in the new folder still lead to the project
    study = pathlib.Path(root, 'study')
    run = study / 'runs/old/thin/disk/3'
    for path in ('config.yaml', 'fit/best.yaml'):
        file = run / path
        assert (file.parent / yaml.load(file)['root']).resolve() == study
    project = json.loads((run / 'setup.json').read_text())['project']
    assert (run / project).resolve() == study


def test_a_setup_is_not_renamed_while_it_runs_nor_onto_other_runs(
        client, root):
    write_run(root, 'disk/1')
    # These runs are left from a setup that was deleted
    write_run(root, 'thick/1')
    response = pieces.rename(client, 'setups', 'disk', 'thick')
    assert response.json()['type'] == 'exists'
    assert 'runs/thick' in response.json()['detail']
    path = pathlib.Path(root, 'study/runs/disk/2')
    with gbkfit.outputs.create(str(path), 'fit'):
        response = pieces.rename(client, 'setups', 'disk', 'thin')
        assert response.json()['type'] == 'in-use'
        assert 'disk, run 2 is waiting or running' in response.json()['detail']
        assert pieces.delete(
            client, 'setups', 'disk', with_runs=True).status_code == 409
    # Nothing has changed
    info = client.get('/api/v1/projects/study').json()
    assert names_in(info, 'setups') == ['disk'] and len(runs_of(client)) == 3


@pytest.mark.usefixtures('fittable')
def test_no_run_starts_in_what_is_renamed(client, server, root, setup):
    with futures.ThreadPoolExecutor() as threads:
        with server.jobs.idle(setup):
            asked = threads.submit(start, client)
            time.sleep(0.3)
            assert not asked.done()
            rename_piece(
                server.workspace, 'study', 'setups', 'disk', 'new', ANY)
        assert asked.result().json()['detail'] == "no setup 'disk'"
    assert not pathlib.Path(root, 'study/runs/disk').exists()
    # A setup with a waiting or starting run cannot be renamed either
    write_fit(pathlib.Path(root, 'study/runs/new/1')).close('interrupted')
    assert client.post(
        '/api/v1/runs/study/runs/new/1/resume').status_code == 200
    refused = pieces.rename(client, 'setups', 'new', 'other')
    assert refused.json()['type'] == 'in-use'
    assert refused.json()['detail'] == (
        "new, run 1 is waiting or running: stop it first")


def test_the_runs_of_a_setup_deleted_stay_or_go_with_it(client, root):
    write_run(root, 'disk/1')
    content = pieces.read(client, 'setups', 'disk').json()['content']
    assert pieces.delete(client, 'setups', 'disk').status_code == 204
    assert len(runs_of(client)) == 1
    # A new setup with the same name gets the old runs
    pieces.create(client, 'setups', 'disk', content)
    assert pieces.delete(client, 'setups', 'disk', with_runs=True) \
        .status_code == 204
    info = client.get('/api/v1/projects/study').json()
    assert names_in(info, 'setups') == [] and runs_of(client) == {}
