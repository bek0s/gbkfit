"""
The routes that give the parts of a run: its result, light, log,
progress and samples.
"""

import json
import pathlib
import time

import numpy as np
import pytest
import ruamel.yaml
from astropy.table import Table
from fastapi.testclient import TestClient

import gbkfit.outputs
from gbkfit_server.api import create_app
from gbkfit_server.server import Server

import pieces
from answers import read_arrays
from builders import write_pair, write_run_of
from fit_results import fit_result
from stand_ins import HeldExecutor, RendersHere


yaml = ruamel.yaml.YAML(typ='safe')

RUN = 'study/runs/disk/1'
HEAD = '2026-12-28 21:21:06,615:Main(3):Thread(4):{}:gbkfit.fit:fit:50:{}\n'


def get(client, run_id=RUN, what='', **query):
    """Return the response of a route of a run."""
    return client.get(f'/api/v1/runs/{run_id}{what}', params=query)


def detail(client, run_id=RUN):
    """Return a run with its recipe and its result."""
    answer = get(client, run_id)
    assert answer.status_code == 200, answer.json()
    return answer.json()


@pytest.fixture
def rings(root):
    """
    A run of the setup of the project, with its result. The disk is
    tilted, so each of its 8 rings has a position angle, and one of them
    is free.
    """
    file = pathlib.Path(root, 'study/galaxies/disk.yaml')
    galaxy = yaml.load(file)
    galaxy['components'][0]['tilted'] = True
    yaml.dump(galaxy, file)
    properties = {
        'xpos': 0, 'ypos': 0, 'posa[0]': dict(value=20, min=0, max=360),
        'posa[1:]': 30, 'incl': 45, 'rpt_a': 1, 'rpt_s': 3}
    folder = pathlib.Path(root, write_run_of(
        root, 'disk', 1, params=dict(properties=properties),
        fitter=dict(type='scipy.least_squares')))
    best = dict(xpos=0.0, ypos=0.0) | {
        f'{name}[{ring}]': value for name, value in (
            ('posa', 30.0), ('incl', 45.0)) for ring in range(8)} | dict(
        rpt_a=1.0, rpt_s=3.0)
    with gbkfit.outputs.reopen(str(folder)) as writer:
        fit_result(properties, best | {'posa[0]': 25.0}, {'posa[0]': 2.0}, {
            f'posa[{ring}]': 360.0 for ring in range(8)}).write(writer)
    return folder


def test_a_value_says_what_it_is_of(client, rings):
    seen = detail(client)
    assert seen['run']['state'] == 'complete'
    assert seen['observations'] == [
        dict(name='image', type='pixel_brightness')]
    assert seen['recipe']['fitter'] == dict(type='scipy.least_squares')
    assert seen['result_problem'] is None and seen['elements'] == []
    values = {value['name']: value for value in seen['result']['values']}
    first, second = values['posa[0]'], values['posa[1]']
    assert (first['title'], first['unit'], first['period']) == (
        'Position angle', 'deg', 360)
    assert first['owner'] == ['galaxies', 0, 'components', 0]
    assert (first['radius'], second['radius']) == (0, 1)
    assert (first['value'], first['error']['below']) == (25, 2)
    assert (first['start'], first['limits']) == (20, dict(min=0, max=360))
    assert (second['state'], second['error']) == ('fixed', None)
    # This parameter does not belong to a ring
    assert values['rpt_s']['radius'] is None
    assert seen['result']['statistics']['npoints'] == 100


def test_a_result_is_there_without_the_data_of_its_fit(client, rings):
    # Without the data the library cannot make the parameters, so the
    # values have no titles and no radii
    config = yaml.load(rings / 'config.yaml')
    yaml.dump(config | dict(datasets=dict(
        type='pixel_brightness', data='data/gone.fits')),
        rings / 'config.yaml')
    first = detail(client)['result']['values'][2]
    assert first['name'] == 'posa[0]' and first['title'] is None
    assert (first['value'], first['start'], first['radius']) == (25, 20, None)


def test_a_run_whose_files_are_gone_says_which(client, rings):
    result = rings / 'fit/result.json'
    result.unlink()
    seen = detail(client)
    assert seen['result'] is None
    assert seen['result_problem'] == f"no file '{RUN}/fit/result.json'"
    (rings / 'config.yaml').unlink()
    refused = get(client, what='/recipe')
    assert refused.status_code == 404
    assert refused.json()['detail'] == f"no file '{RUN}/config.yaml'"
    assert detail(client)['recipe'] is None


@pytest.mark.usefixtures('fittable')
def test_the_best_fit_of_a_run_is_a_setup_of_its_project(client, root):
    client.post('/api/v1/runs', json=dict(
        request_id='one', project='study', setup='disk'))
    for _ in range(600):
        if (seen := detail(client))['best_fit_recipe'] is not None:
            break
        time.sleep(0.1)
    recipe = seen['best_fit_recipe']
    assert recipe['datasets'][0]['data'] == 'data/map.fits'
    [incl] = [
        value for value in seen['result']['values']
        if value['name'] == 'incl']
    assert recipe['params']['properties']['incl']['value'] \
        == pytest.approx(incl['value'])
    # The setup of the best fit can be fitted without changes
    pieces.create(client, 'setups', 'on', recipe)
    info = client.post('/api/v1/descriptions/setup', json=dict(
        project='study', setup='on')).json()
    assert info['fit_problem'] is None
    assert [p for p in info['problems'] if p['severity'] == 'error'] == []
    # The run names its files relative to another folder. In the setup a
    # file of the project has its path in the project, and any other
    # file its absolute path.
    file = pathlib.Path(root, RUN, 'fit/restart.yaml')
    config = yaml.load(file)
    data, there = pathlib.Path(root, 'study/data/map.fits'), \
        pathlib.Path(root, 'map.fits')
    there.write_bytes(data.read_bytes())
    config['root'] = '..'
    config['datasets'][0]['data'] = '../../../data/map.fits'
    config['datasets'][0]['mask'] = '../../../../map.fits'
    yaml.dump(config, file)
    [dataset] = detail(client)['best_fit_recipe']['datasets']
    assert dataset['data'] == 'data/map.fits'
    assert dataset['mask'] == str(there)


@pytest.mark.usefixtures('fittable')
def test_a_run_that_waits_has_its_recipe(root, token):
    # Neither the waiting run nor the one that starts first has written
    # a file
    with TestClient(
            create_app(Server(
                root, HeldExecutor(), renders=RendersHere(root)), token, {}),
            headers=dict(authorization=f'Bearer {token}')) as client:
        for name in 'ab':
            client.post('/api/v1/runs', json=dict(
                request_id=name, project='study', setup='disk'))
        for number, state in ((1, 'starting'), (2, 'queued')):
            run_id = f'study/runs/disk/{number}'
            seen = detail(client, run_id)
            assert seen['run']['state'] == state
            assert seen['sources'] == dict(
                galaxies=['disk'], lenses=[], observations=['image'])
            assert seen['observations'][0]['name'] == 'image'
            [free] = [
                element for element in seen['elements']
                if element['state'] == 'free']
            assert (free['name'], free['title'], free['start']) == (
                'incl', 'Inclination', 45)
            assert seen['result'] is None and seen['log_end'] is None
            recipe = yaml.load(get(client, run_id, '/recipe').json()['text'])
            assert recipe == seen['recipe']
            assert get(client, run_id, '/log').json() == dict(lines=[], end=0)
            assert get(client, run_id, '/progress').json() == dict(
                points=[], best=None)
            assert get(client, run_id, '/posterior').status_code == 404


def test_a_sampler_starts_from_no_value(client, root):
    write_run_of(root, 'disk', 1, fitter=dict(type='emcee', nsteps=10))
    [free] = [
        element for element in detail(client)['elements']
        if element['state'] == 'free']
    assert (free['name'], free['start']) == ('incl', None)


def test_a_run_that_does_not_say_what_it_is_is_refused(client, root):
    pathlib.Path(root, RUN).mkdir(parents=True)
    refused = get(client)
    assert refused.json()['type'] == 'wrong-state'
    assert refused.json()['detail'] == (
        "it never started, or failed before it wrote anything")
    pathlib.Path(root, RUN, 'gbkfit.json').write_text('{', encoding='utf-8')
    for what in ('', '/progress', '/recipe', '/light', '/curves'):
        assert get(client, what=what).json()['type'] == 'wrong-state', what
    assert get(client, 'study/runs/disk/2').status_code == 404


def test_the_pieces_of_a_recipe_are_told_by_name(client, root):
    file = pathlib.Path(root, write_run_of(root, 'disk', 1), 'setup.json')
    assert detail(client)['sources'] == dict(
        galaxies=['disk'], lenses=[], observations=['image'])
    file.write_text(
        '{"file": "setups/disk.yaml", "galaxies": '
        '["galaxies/far/one.yaml"], "observations": ["setups/disk.yaml"]}',
        encoding='utf-8')
    seen = detail(client)
    assert seen['sources'] == dict(
        galaxies=['far/one'], lenses=[], observations=[None])
    assert seen['observations'][0]['name'] is None


def test_the_light_of_a_run_is_that_of_each_of_its_galaxies(client, root):
    run_id = write_pair(root)
    light = get(client, run_id, '/light').json()
    assert [part['galaxy'] for part in light['parts']] == ['east', 'west']
    east, west = (part['flux'] for part in light['parts'])
    assert west == pytest.approx(3 * east, rel=1e-3)
    assert light['total'] == pytest.approx(east + west)
    assert get(client, run_id, '/light', observation_index=1).status_code == 422


def test_a_log_is_read_as_it_grows(client, root):
    with gbkfit.outputs.create(str(pathlib.Path(root, RUN)), 'fit') as writer:
        file = pathlib.Path(writer.filename('logs/gbkfit.log'))
        file.write_text(
            HEAD.format('INFO', 'result:') + 'chi2: 12\n' + '  incl',
            encoding='utf-8')
        writer.record('logs/gbkfit.log', 'log', 'log')
        # A line that is not complete is not returned yet
        first = get(client, what='/log').json()
        [line] = first['lines']
        assert line == dict(
            time='2026-12-28 21:21:06', level='info',
            message='result:\nchi2: 12',
            source='Main(3):Thread(4) · gbkfit.fit:fit:50')
        with file.open('a', encoding='utf-8') as log:
            log.write(': 40\n' + HEAD.format('WARNING', 'slow') + '\n')
        second = get(client, what='/log', after=first['end']).json()
        # The rest of the previous message, and the next line
        assert [(line['time'], line['level'], line['message'])
                for line in second['lines']] == [
            (None, '', '  incl: 40'),
            ('2026-12-28 21:21:06', 'warning', 'slow\n')]
        assert get(client, what='/log', after=second['end']).json() == dict(
            lines=[], end=second['end'])
    whole = get(client, what='/log').json()
    assert whole['end'] == second['end'] == file.stat().st_size
    assert whole['lines'][0]['message'] == 'result:\nchi2: 12\n  incl: 40'
    # After the run has ended, an incomplete line is returned too
    with file.open('a', encoding='utf-8') as log:
        log.write('Killed')
    assert get(client, what='/log').json()['lines'][-1]['message'] \
        == 'slow\n\nKilled'


def test_the_progress_of_a_fit_is_told_since_it_started(client, root):
    first, last = (dict(
        stage='fit', nevals=nevals, elapsed=0.5, merit='chi2', chi2=None,
        best_chi2=9.0, done=None, total=None, unit=None, step_models=None,
        is_final=False) for nevals in (1, 2))

    def written(point, **best):
        """Return a report of the progress as the library writes it."""
        report = point | dict(final=point['is_final'], best=best)
        del report['is_final']
        return json.dumps(report)
    lines = [
        written(first, incl=3.0), '{"stage": "of another version"}',
        written(last, incl=4.0), '{"stage": "f']
    with gbkfit.outputs.create(str(pathlib.Path(root, RUN)), 'fit') as writer:
        pathlib.Path(writer.filename('logs/progress.jsonl')).write_text(
            '\n'.join(lines), encoding='utf-8')
        writer.record('logs/progress.jsonl', 'progress', 'jsonl')
        assert get(client, what='/progress').json() == dict(
            points=[first, last], best=dict(incl=4.0))


def test_the_samples_of_a_posterior_are_of_equal_weights(client, rings):
    with gbkfit.outputs.reopen(str(rings)) as writer:
        writer.write('fit/posterior.ecsv', 'posterior', Table(dict(
            xpos=[0.0] * 4, **{'posa[0]': [1.0, 2.0, 3.0, 4.0]},
            weight=[0.1, 6.0, 0.2, 1.7])))
    header, arrays = read_arrays(get(client, what='/posterior'))
    # Only the free elements have samples. The samples keep the
    # precision of the fit.
    assert (header['names'], header['nsamples']) == (['posa[0]'], 4)
    assert arrays['samples'].dtype == np.float64
    # A sample with a large weight is repeated, and one with a small
    # weight can be left out
    assert arrays['samples'].tolist() == [[2, 2, 2, 4]]


def test_a_run_without_samples_has_no_posterior(client, rings):
    refused = get(client, what='/posterior')
    assert refused.status_code == 404
    assert refused.json()['detail'] == 'disk, run 1 has no posterior'
