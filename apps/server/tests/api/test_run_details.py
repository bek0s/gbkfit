"""What the routes say of a run: its result, its log, its samples."""

import json
import pathlib

import numpy as np
import pytest
from astropy.table import Table
from fastapi.testclient import TestClient

import gbkfit.outputs
from gbkfit_server.api import create_app
from gbkfit_server.server import Server

from answers import read_arrays
from fit_results import fit_result
from stand_ins import HeldExecutor, RendersHere


RUN = 'study/runs/disk/1'
HEAD = '2026-12-28 21:21:06,615:Main(3):Thread(4):{}:gbkfit.fit:fit:50:{}\n'


def get(client, run=RUN, what='', **query):
    """Return an answer of the routes of a run."""
    return client.get(f'/api/v1/runs/{run}{what}', params=query)


def test_a_run_that_waits_has_told_nothing(root, token):
    # It has written nothing yet; nor has the one that starts before it
    with TestClient(
            create_app(Server(
                root, HeldExecutor(), renders=RendersHere(root)), token, {}),
            headers=dict(authorization=f'Bearer {token}')) as client:
        for number in (1, 2):
            client.post('/api/v1/runs', json=dict(
                request_id=str(number), project='study', setup='disk'))
            run = f'study/runs/disk/{number}'
            assert get(client, run, '/log').json() == dict(lines=[], end=0)
            assert get(client, run, '/progress').json() == dict(
                points=[], best=None)
    assert get(client, 'study/runs/disk/3', '/log').status_code == 404


def test_a_log_is_read_as_it_grows(client, root):
    with gbkfit.outputs.create(str(pathlib.Path(root, RUN)), 'fit') as writer:
        file = pathlib.Path(writer.filename('logs/gbkfit.log'))
        file.write_text(
            HEAD.format('INFO', 'result:') + 'chi2: 12\n' + '  incl',
            encoding='utf-8')
        writer.record('logs/gbkfit.log', 'log', 'log')
        # A line that is half written waits
        first = get(client, what='/log').json()
        [line] = first['lines']
        assert line == dict(
            time='2026-12-28T21:21:06', level='info',
            message='result:\nchi2: 12',
            source='Main(3):Thread(4) · gbkfit.fit:fit:50')
        with file.open('a', encoding='utf-8') as log:
            log.write(': 40\n' + HEAD.format('WARNING', 'slow') + '\n')
        second = get(client, what='/log', after=first['end']).json()
        # The rest of the message of before, and the next
        assert [(line['time'], line['level'], line['message'])
                for line in second['lines']] == [
            (None, '', '  incl: 40'),
            ('2026-12-28T21:21:06', 'warning', 'slow\n')]
        assert get(client, what='/log', after=second['end']).json() == dict(
            lines=[], end=second['end'])
    whole = get(client, what='/log').json()
    assert whole['end'] == second['end'] == file.stat().st_size
    assert whole['lines'][0]['message'] == 'result:\nchi2: 12\n  incl: 40'
    # Of one that ended, also what was cut short
    with file.open('a', encoding='utf-8') as log:
        log.write('Killed')
    assert get(client, what='/log').json()['lines'][-1]['message'] \
        == 'slow\n\nKilled'


def test_the_progress_of_a_fit_is_told_since_it_started(client, root):
    first, last = (dict(
        stage='fit', nevals=nevals, elapsed=0.5, merit='chi2', chi2=None,
        best_chi2=9.0, done=None, total=None, unit=None, step_models=None,
        final=False) for nevals in (1, 2))
    lines = [
        json.dumps(first | dict(best=dict(incl=3.0))),
        '{"stage": "of another version"}',
        json.dumps(last | dict(best=dict(incl=4.0))),
        '{"stage": "f']
    with gbkfit.outputs.create(str(pathlib.Path(root, RUN)), 'fit') as writer:
        pathlib.Path(writer.filename('logs/progress.jsonl')).write_text(
            '\n'.join(lines), encoding='utf-8')
        writer.record('logs/progress.jsonl', 'progress', 'jsonl')
        assert get(client, what='/progress').json() == dict(
            points=[first, last], best=dict(incl=4.0))


@pytest.fixture
def fitted(root):
    """A run whose fit of one value of two has ended."""
    folder = pathlib.Path(root, RUN)
    with gbkfit.outputs.create(str(folder), 'fit') as writer:
        fit_result(
            dict(xpos=0, posa=dict(value=20)), dict(xpos=0.0, posa=25.0),
            dict(posa=2.0), dict(posa=360.0)).write(writer)
    return folder


def test_the_samples_of_a_posterior_are_of_equal_weights(client, fitted):
    with gbkfit.outputs.reopen(str(fitted)) as writer:
        writer.write('fit/posterior.ecsv', 'posterior', Table(dict(
            xpos=[0.0] * 4, posa=[1.0, 2.0, 3.0, 4.0],
            weight=[0.1, 6.0, 0.2, 1.7])))
    header, arrays = read_arrays(get(client, what='/posterior'))
    # Of the free elements, in the precision of the fit
    assert (header['names'], header['nsamples']) == (['posa'], 4)
    assert arrays['samples'].dtype == np.float64
    # One of much weight comes many times, and one of little not
    assert arrays['samples'].tolist() == [[2, 2, 2, 4]]


def test_a_run_without_samples_has_no_posterior(client, fitted):
    refused = get(client, what='/posterior')
    assert refused.status_code == 404
    assert refused.json()['detail'] == f"the run '{RUN}' has no posterior"
