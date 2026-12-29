"""What the routes say of a run: its result, its log, its samples."""

import pathlib

from fastapi.testclient import TestClient

import gbkfit.outputs
from gbkfit_server.api import create_app
from gbkfit_server.server import Server

from stand_ins import HeldExecutor, RendersHere


RUN = 'study/runs/disk/1'
HEAD = '2026-12-28 21:21:06,615:Main(3):Thread(4):{}:gbkfit.fit:fit:50:{}\n'


def get(client, run=RUN, what='', **query):
    """Return an answer of the routes of a run."""
    return client.get(f'/api/v1/runs/{run}{what}', params=query)


def test_a_run_that_waits_has_an_empty_log(root, token):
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
