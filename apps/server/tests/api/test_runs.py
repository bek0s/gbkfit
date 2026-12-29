"""The routes of the runs of projects, and of their recipes."""

import json
import pathlib
import time

import ruamel.yaml

import gbkfit.outputs

from builders import write_run


yaml = ruamel.yaml.YAML(typ='safe')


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
    assert delete('study/runs/disk/2').status_code == 422
    for path in ('study', 'study/runs', 'study/runs/disk', 'study/data/3',
                 'study/runs/disk/1/fit', 'study/runs/disk/9', '../out'):
        assert delete(path).status_code in (404, 422), path
    assert run.exists() and notes.exists() and elsewhere.exists()
    # One that failed before it wrote anything is an empty folder
    (study / 'runs/disk/3').mkdir()
    assert delete('study/runs/disk/3').status_code == 204
    # Not one that runs
    with gbkfit.outputs.create(str(study / 'runs/disk/4'), 'fit'):
        response = delete('study/runs/disk/4')
    assert response.status_code == 409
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
    assert response.json()['type'] == 'exists'
    assert 'runs/thick' in response.json()['detail']
    path = pathlib.Path(root, 'study/runs/disk/2')
    with gbkfit.outputs.create(str(path), 'fit'):
        response = client.patch(
            f'/api/v1/pieces/{setup}', json=dict(name='thin'))
        assert response.json()['type'] == 'in-use'
        assert 'still running' in response.json()['detail']
        assert client.delete(
            f'/api/v1/pieces/{setup}', params=dict(runs=True)
        ).status_code == 409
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
