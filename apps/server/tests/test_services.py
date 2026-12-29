"""
Tests for the services of the server: the workspace, the jobs (which run
the tasks of the library), the live sessions, and the preferences of
the user.
"""

import asyncio
import datetime
import io
import json
import os
import pathlib
import signal
import subprocess
import sys

import numpy as np
import pytest
import ruamel.yaml
from astropy.io import fits

import gbkfit.io
import gbkfit.outputs
import gbkfit.project
from gbkfit_server.services import frames
from gbkfit_server.services.devices import devices
from gbkfit_server.services.errors import Gone, Invalid, NotFound
from gbkfit_server.services.executors import LocalExecutor
from gbkfit_server.services.preferences import Preferences, user_folder
from gbkfit_server.services.runs import set_paused
from gbkfit_server.services.server import Server
from gbkfit_server.services.sessions import Latest
from gbkfit_server.services.views import Cube, KeptCubes, Views
from gbkfit_server.services.workspace import Workspace


yaml = ruamel.yaml.YAML(typ='safe')


def write_data_setup(root):
    """
    Write a setup of the project whose observation is paired with data
    (data/image.fits, with errors of 0.01).
    """
    study = pathlib.Path(root, 'study')
    yaml.dump(dict(
        driver=dict(type='host'), galaxies=['disk'],
        observations=['image'],
        datasets=[dict(
            type='pixel_brightness', data='data/image.fits', error=0.01,
            step=[1, 1])],
        params=['disk']),
        study / 'setups/fit.yaml')


async def ended(job, timeout=60):
    """Wait for a job to end."""
    for _ in range(int(timeout / 0.1)):
        if job.state not in ('queued', 'running'):
            return job
        await asyncio.sleep(0.1)
    raise TimeoutError(f"job {job.id} is still {job.state}")


def test_the_status_of_a_paused_run_is_paused_everywhere(root):
    path = pathlib.Path(root, 'study/runs/disk/1')
    writer = gbkfit.outputs.create(str(path), 'fit')
    writer.write('setup.json', 'setup', dict(file='setups/disk.yaml'))
    writer.close('interrupted')
    server = Server(root, LocalExecutor())

    def statuses():
        [fitted] = server.comparisons.fitted('study')
        return {
            server.workspace.run('study/runs/disk/1')['status'],
            server.workspace.project('study').latest['disk'], fitted.status}

    assert statuses() == {'interrupted'}
    set_paused(str(path), True)
    assert statuses() == {'paused'}


def test_texts_are_written_in_utf_8(root, monkeypatch):
    # Where the encoding of texts is another by default, as on Windows
    text_encoding = io.text_encoding
    monkeypatch.setattr(io, 'text_encoding', lambda encoding, *args: (
        'latin-1' if encoding is None else text_encoding(encoding, *args)))
    server = Server(root, LocalExecutor())
    server.workspace.write_text('study/README.md', 'σ = 8 km/s')
    assert pathlib.Path(root, 'study/README.md').read_bytes() \
        == 'σ = 8 km/s'.encode()
    assert server.workspace.read_text('study/README.md') == 'σ = 8 km/s'


@pytest.mark.parametrize('write', [
    lambda server: server.workspace.write_text('study/README.md', 'new'),
    lambda server: server.workspace.create_piece(
        'study', 'comparisons', 'new', dict(runs=[])),
    lambda server: server.workspace.update_piece(
        'study/comparisons/old.yaml', dict(runs=[])),
    lambda server: server.workspace.copy_piece('study/params/disk.yaml'),
    lambda server: server.preferences.update(dict(theme='clay')),
], ids=['notes', 'new comparison', 'comparison', 'copy', 'preferences'])
def test_a_write_that_fails_leaves_the_files_as_they_were(
        root, user_home, monkeypatch, write):
    server = Server(root, LocalExecutor())
    server.workspace.write_text('study/README.md', 'old')
    server.workspace.create_piece(
        'study', 'comparisons', 'old', dict(runs=['runs/disk/1']))
    server.preferences.update(dict(theme='glacier'))

    def files():
        return {
            path: path.read_text() for folder in (root, user_home)
            for path in pathlib.Path(folder).rglob('*') if path.is_file()}

    def fail(source, target):
        raise OSError("the disk is full")

    before = files()
    monkeypatch.setattr(os, 'replace', fail)
    # Said as it is, or as an error of the request
    with pytest.raises((OSError, Invalid), match='the disk is full'):
        write(server)
    assert files() == before


def test_a_file_is_described_again_only_once_it_changes(root, monkeypatch):
    server = Server(root, LocalExecutor())
    path = pathlib.Path(root, 'study/data/map.fits')
    read = []
    describe_fits = gbkfit.io.describe_fits
    monkeypatch.setattr(gbkfit.io, 'describe_fits', lambda *args, **options: (
        read.append(args), describe_fits(*args, **options))[1])
    fits.writeto(path, np.zeros((3, 2)))
    for unit in (None, None, 'Jy', None):
        (array,) = server.workspace.describe('study/data/map.fits', unit=unit)
        assert (array['shape'], array['unit']) == ([2, 3], unit)
    assert len(read) == 2
    fits.writeto(path, np.zeros((5, 4)), overwrite=True)
    (array,) = server.workspace.describe('study/data/map.fits')
    assert array['shape'] == [4, 5]


def test_the_workspace_has_projects_and_stays_in_its_folder(root):
    server = Server(root, LocalExecutor())
    assert server.workspace.projects() == ['study']
    project = server.workspace.project('study')
    assert project.pieces['setups'] == ['disk']
    assert project.pieces['observations'] == ['image']
    with pytest.raises(Invalid, match="out of the workspace"):
        server.workspace.read_text('../elsewhere.yaml')


def test_a_folder_in_a_project_stands_for_the_project(root):
    study = pathlib.Path(root, 'study')
    assert not Server(root, LocalExecutor()).workspace.is_project
    for folder in (study, study / 'observations'):
        workspace = Server(str(folder), LocalExecutor()).workspace
        assert (workspace.root, workspace.is_project) == (str(study), True)
        assert workspace.projects() == ['.']
    # One that cannot be read is served too, to say why
    (study / gbkfit.project.MARKER).write_text('format: other\n')
    workspace = Server(str(study), LocalExecutor()).workspace
    assert (workspace.root, workspace.projects()) == (str(study), ['.'])


def test_a_project_says_its_notes_types_times_and_latest_runs(root):
    server = Server(root, LocalExecutor())
    study = pathlib.Path(root, 'study')
    # A folder of runs that is not a number is not a run of the setup
    for run, status in [
            ('1', 'complete'), ('2', 'failed'), ('old', 'complete')]:
        gbkfit.outputs.create(
            str(pathlib.Path(study, 'runs/disk', run)), 'fit').close(status)
    project = server.workspace.project('study')
    assert not project.notes
    assert project.types['observations'] == {'image': 'pixel_brightness'}
    assert 'setups' not in project.types
    image = pathlib.Path(study, 'observations/image.yaml')
    assert datetime.datetime.fromisoformat(
        project.modified['observations']['image']).timestamp() \
        == pytest.approx(image.stat().st_mtime)
    assert project.latest == {'disk': 'failed'}
    pathlib.Path(study, 'README.md').write_text('', encoding='utf-8')
    assert server.workspace.project('study').notes


def test_a_job_runs_a_setup_into_its_runs(root, setup):
    async def run():
        server = Server(root, LocalExecutor())
        states = []

        async def follow():
            async for event in server.events.subscribe():
                if event.kind == 'job':
                    states.append(event.data['state'])
        following = asyncio.create_task(follow())
        await asyncio.sleep(0)  # It subscribes
        options = dict(mode='model', config=setup, profile_iters=0)
        first = await ended(server.jobs.submit('eval', options))
        second = await ended(server.jobs.submit('eval', options))
        following.cancel()
        return server, first, second, states

    server, first, second, states = asyncio.run(run())
    assert (first.state, first.run) == ('complete', 'study/runs/disk/1')
    assert second.run == 'study/runs/disk/2'
    assert states == ['queued', 'running', 'complete'] * 2
    run = server.workspace.run(first.run)
    assert run['status'] == 'complete'
    assert 'setup' in {p['kind'] for p in run['products']}


class HeldProcess:
    """A process of a task that ends when it is interrupted."""

    def __init__(self):
        self._ended = asyncio.Event()

    async def wait(self):
        await self._ended.wait()
        return 0

    def interrupt(self):
        self._ended.set()

    def output(self):
        return ''

    def result(self):
        return None


class KilledProcess(HeldProcess):
    """A process of a task that the system kills."""

    async def wait(self):
        return -signal.SIGKILL

    def output(self):
        return 'fitting'


def test_a_job_whose_process_is_killed_says_so(root, setup):
    class Executor:
        capacity = 1

        async def start(self, task, options, cwd):
            return KilledProcess()

    async def run():
        server = Server(root, Executor())
        job = await ended(server.jobs.submit('fit', dict(config=setup)))
        await server.close()
        return job

    job = asyncio.run(run())
    assert job.state == 'failed'
    assert job.output == (
        "fitting\nkilled by the system (SIGKILL): most often, out of memory")


class HeldExecutor:
    """An executor of one task at once, whose processes are held."""

    capacity = 1

    async def start(self, task, options, cwd):
        return HeldProcess()


def test_data_are_prepared_beside_a_running_fit(root, setup):
    async def run():
        server = Server(root, HeldExecutor())
        fit = dict(config=setup)
        prep = dict(output_dir='study/data')
        jobs = [
            server.jobs.submit(task, options) for task, options in [
                ('fit', fit), ('fit', fit), ('prep_pixel_brightness', prep),
                ('prep_pixel_brightness', prep)]]
        await asyncio.sleep(0.1)
        before = [job.state for job in jobs]
        # The next fit starts as the first ends, not as prep does
        server.jobs.stop(jobs[2].id)
        await asyncio.sleep(0.1)
        after = [job.state for job in jobs]
        await server.close()
        return before, after

    before, after = asyncio.run(run())
    assert before == ['running', 'queued', 'running', 'queued']
    assert after == ['running', 'queued', 'stopped', 'running']


class StartingExecutor(HeldExecutor):
    """An executor whose processes take a moment to start."""

    async def start(self, task, options, cwd):
        await asyncio.sleep(0.05)
        return await super().start(task, options, cwd)


@pytest.mark.parametrize('closes', [False, True])
def test_a_job_that_starts_is_stopped(root, setup, closes):
    # By the user, or as the server closes, before it has a process
    async def run():
        server = Server(root, StartingExecutor())
        job = server.jobs.submit('fit', dict(config=setup))
        await asyncio.sleep(0.01)
        async with asyncio.timeout(5):
            if closes:
                await server.close()
            else:
                server.jobs.stop(job.id)
                await ended(job)
                await server.close()
        return job

    assert asyncio.run(run()).state == 'stopped'


def test_a_mistake_of_the_code_in_a_job_is_logged(root, setup, caplog):
    class Executor(HeldExecutor):
        async def start(self, task, options, cwd):
            raise TypeError("a mistake of the code")

    async def run():
        server = Server(root, Executor())
        return await ended(server.jobs.submit('fit', dict(config=setup)))

    job = asyncio.run(run())
    assert job.state == 'failed' and 'a mistake of the code' in job.output
    assert 'Traceback' in caplog.text


async def until(condition, timeout=10):
    """Wait until a condition holds."""
    for _ in range(int(timeout / 0.05)):
        if condition():
            return
        await asyncio.sleep(0.05)
    raise TimeoutError


def follow(server):
    """
    Return the events of a server from now on (a list, as they come),
    and the task that listens to them.
    """
    events = []

    async def listen():
        async for event in server.events.subscribe():
            events.append(event)

    return events, asyncio.create_task(listen())


def test_a_paused_run_goes_on_or_is_stopped(root, setup):
    async def run():
        server = Server(root, HeldExecutor())
        server.start()

        async def interrupt(job, write, pause):
            """
            Interrupt the run of a job, which its task writes as write
            does; return its status.
            """
            await until(lambda: job.run is not None)
            writer = write(str(pathlib.Path(root, job.run)))
            await until(lambda: server.runs.running())
            server.runs.stop(job.run, pause)
            writer.close('interrupted')
            await ended(job)
            await until(lambda: not server.runs.running())
            return server.workspace.run(job.run)['status']

        def create(path):
            return gbkfit.outputs.create(path, 'fit', if_exists='overwrite')

        fit = server.jobs.submit('fit', dict(config=setup))
        statuses = [await interrupt(fit, create, pause=True)]
        resume = 'resume', dict(output_dir=fit.run)
        for pause in (False, True):
            statuses.append(await interrupt(
                server.jobs.submit(*resume), gbkfit.outputs.reopen, pause))
        server.runs.end_pause(fit.run)
        statuses.append(server.workspace.run(fit.run)['status'])
        await server.close()
        return statuses

    assert asyncio.run(run()) == [
        'paused', 'interrupted', 'paused', 'interrupted']


def test_a_run_that_is_not_of_a_job_is_followed(root):
    path = pathlib.Path(root, 'study/runs/disk/1')

    async def run():
        server = Server(root, HeldExecutor())
        server.start()
        server.runs.watch('study')
        events, listening = follow(server)
        # As the command line writes it, with a report half written
        with gbkfit.outputs.create(str(path), 'fit') as writer:
            await until(server.runs.running)
            writer.record('progress.jsonl', 'progress', 'jsonl')
            (path / 'progress.jsonl').write_text('{"done": 1}\n{"done": 2')
            await until(lambda: server.runs.running()[0].report)
            [running] = server.runs.running()
            for change in (
                    lambda: server.workspace.delete_project('study'),
                    lambda: server.workspace.rename_project('study', 'new')):
                with pytest.raises(Invalid, match='still running'):
                    change()
        await until(lambda: not server.runs.running())
        await asyncio.sleep(0)
        listening.cancel()
        await server.close()
        return running, events

    running, events = asyncio.run(run())
    name = 'study/runs/disk/1'
    assert (running.run, running.report) == (name, dict(done=1))
    assert [event.data for event in events if event.kind == 'progress'] == [
        dict(run=name, report=dict(done=1))]
    statuses = [event.data for event in events if event.kind == 'run']
    assert statuses[0] == dict(run=name, status='running')
    assert statuses[-1] == dict(run=name, status='complete')


def test_a_run_that_is_not_of_a_job_is_paused(root):
    # A process of its own, as of the command line, which Ctrl-C stops
    path = pathlib.Path(root, 'study/runs/disk/1')
    script = (
        "import sys, time; from gbkfit import outputs\n"
        "with outputs.create(sys.argv[1], 'fit'):\n"
        "    time.sleep(60)")

    async def run():
        server = Server(root, HeldExecutor())
        server.start()
        server.runs.watch('study')
        with subprocess.Popen(
                [sys.executable, '-c', script, str(path)],
                stderr=subprocess.DEVNULL) as process:
            await until(server.runs.running)
            server.runs.stop('study/runs/disk/1', pause=True)
            await until(lambda: process.poll() is not None)
        with pytest.raises(Invalid, match='is not running'):
            server.runs.stop('study/runs/disk/1')
        await server.close()
        return server.workspace.run('study/runs/disk/1')['status']

    assert asyncio.run(run()) == 'paused'


def test_runs_that_ended_before_are_not_events(root):
    path = pathlib.Path(root, 'study/runs/disk')

    async def run():
        with gbkfit.outputs.create(str(path / '1'), 'fit'):
            pass
        server = Server(root, HeldExecutor())
        server.start()
        events, listening = follow(server)
        server.runs.watch('study')
        with gbkfit.outputs.create(str(path / '2'), 'fit'):
            await until(server.runs.running)
        await until(lambda: not server.runs.running())
        await asyncio.sleep(0)
        listening.cancel()
        await server.close()
        return {event.data['run'] for event in events}

    assert asyncio.run(run()) == {'study/runs/disk/2'}


@pytest.mark.parametrize('report', [
    dict(done=3), dict(done=3, stage='a stage of a long name')],
    ids=['shorter', 'longer'])
def test_a_run_that_goes_on_reports_its_new_progress_only(root, report):
    path = pathlib.Path(root, 'study/runs/disk/1')
    progress = path / 'progress.jsonl'

    async def run():
        with gbkfit.outputs.create(str(path), 'fit') as writer:
            writer.record('progress.jsonl', 'progress', 'jsonl')
            progress.write_text('{"done": 1}\n{"done": 2}\n')
        server = Server(root, HeldExecutor())
        server.start()
        server.runs.watch('study')
        await asyncio.sleep(0.2)
        with gbkfit.outputs.reopen(str(path)):
            await until(server.runs.running)
            before = server.runs.running()[0].report
            # Its file is written anew
            progress.write_text(json.dumps(report) + '\n')
            await until(lambda: server.runs.running()[0].report)
            after = server.runs.running()[0].report
        await server.close()
        return before, after

    assert asyncio.run(run()) == (None, report)


def test_the_runs_are_followed_after_an_error(root, monkeypatch, caplog):
    looks = []

    def fail(path):
        looks.append(path)
        raise TypeError("a mistake of the code")

    async def run():
        server = Server(root, HeldExecutor())
        server.start()
        with monkeypatch.context() as patch:
            patch.setattr(gbkfit.project, 'open', fail)
            server.runs.watch('study')
            await until(lambda: len(looks) > 1)
        path = pathlib.Path(root, 'study/runs/disk/1')
        with gbkfit.outputs.create(str(path), 'fit'):
            await until(server.runs.running)
        await server.close()

    asyncio.run(run())
    # Once, however long it fails
    assert caplog.text.count('Traceback') == 1


def test_what_nothing_uses_is_released_after_an_error(root, monkeypatch):
    monkeypatch.setattr('gbkfit_server.services.server._LOOK', 0.01)
    looks = []

    def fail_once(unused):
        looks.append(unused)
        if len(looks) == 1:
            raise TypeError("a mistake of the code")

    async def run():
        server = Server(root, HeldExecutor())
        monkeypatch.setattr(server.views, 'release', fail_once)
        server.start()
        await until(lambda: len(looks) > 1)
        await server.close()

    asyncio.run(run())


def test_a_job_that_waits_runs_what_it_was_submitted_with(root, setup):
    # Its setup and a piece of it are changed while another runs: its
    # run is of them as they were, and the next one as they are
    params = pathlib.Path(root, 'study/params/disk.yaml')
    text = params.read_text(encoding='utf-8')
    changed = text.replace('30', '31')
    assert changed != text

    async def run():
        server = Server(root, LocalExecutor())
        options = dict(mode='model', config=setup, profile_iters=0)
        first = server.jobs.submit('eval', options)
        waiting = server.jobs.submit('eval', options)
        params.write_text(changed, encoding='utf-8')
        last = server.jobs.submit('eval', options)
        assert 'texts' not in waiting.info()
        # (what changed since it, as it has no run to compare with)
        [change] = server.setups.changes(setup, setup, waiting.texts)
        assert (change.before, change.after) == (30, 31)
        assert server.setups.changes(setup, setup, last.texts) == []
        return [await ended(job) for job in (first, waiting, last)]

    def posa(job):
        assert job.state == 'complete', job.output
        config = yaml.load(pathlib.Path(root, job.run, 'config.yaml'))
        return config['params']['properties']['posa']

    first, waiting, last = asyncio.run(run())
    assert [posa(job) for job in (first, waiting, last)] == [30, 30, 31]


def test_the_devices_of_the_machine_start_with_its_processor():
    first, *cards = devices()
    assert (first.driver, first.name) == (dict(type='host'), 'Processor')
    # Its cards that can be used, if any, as CUDA numbers them
    assert [card.driver for card in cards] == [
        dict(type='cuda', device=i) for i in range(len(cards))]
    assert all(card.name and card.memory > 0 for card in cards)


def test_a_job_of_a_configuration_out_of_the_setups_needs_a_folder(root):
    async def run():
        server = Server(root, LocalExecutor())
        job = server.jobs.submit('eval', dict(
            mode='model', config='study/params/disk.yaml', profile_iters=0))
        return await ended(job)
    job = asyncio.run(run())
    assert job.state == 'failed' and 'give the folder' in job.output


def test_the_jobs_of_a_folder_are_busy_until_they_end(root, setup):
    async def run():
        server = Server(root, LocalExecutor())
        job = server.jobs.submit(
            'eval', dict(mode='model', config=setup, profile_iters=0))
        busy = server.jobs.busy('study'), server.jobs.busy('elsewhere')
        # Its run too, once it has one
        while job.run is None:
            await asyncio.sleep(0.01)
        of_run = server.jobs.busy(job.run)
        await ended(job)
        return job, busy, of_run, server.jobs.busy('study')

    job, (inside, outside), of_run, after = asyncio.run(run())
    assert (inside, outside, of_run, after) == ([job], [], [job], [])


def test_the_latest_values_replace_those_not_taken():
    async def run():
        latest = Latest()
        for value in (1, 2, 3):
            latest.put(value)
        return await latest.get()
    assert asyncio.run(run()) == 3


def model(frame):
    """Return the model of the one data item of a frame of a result."""
    header, data = frames.decode(frame)
    (array,) = [
        array for info, array in zip(
            header['arrays'], frames.arrays(header, data), strict=True)
        if info['kind'] == 'model']
    return array


def test_a_session_evaluates_its_model_at_new_values(root, setup):
    async def run():
        server = Server(root, LocalExecutor())
        session = await server.sessions.open(setup)
        results = [
            await session.evaluate(values)
            for values in ({}, dict(incl=80), dict(nothing=1))]
        await server.close()
        return session.info(), results

    info, (start, steeper, unknown) = asyncio.run(run())
    assert info['free']['incl'] == dict(value=45, min=0, max=90)
    assert info['data'] is False
    image = model(start)
    assert image.shape == (12, 16) and image.sum() > 0
    assert not np.allclose(image, model(steeper))
    assert frames.decode(unknown)[0] == dict(
        type='error', message="no free elements ['nothing']", nbytes=0)


def test_a_session_of_a_sampler_starts_at_the_median_of_the_priors(
        root, setup):
    # Free elements without a value: the session failed to open; and a
    # value it refuses does not stay for the next evaluations
    params = pathlib.Path(root, 'study/params/disk.yaml')
    properties = yaml.load(params)
    properties['properties']['incl'] = dict(min=0, max=90)
    yaml.dump(properties, params)

    async def run():
        server = Server(root, LocalExecutor())
        session = await server.sessions.open(setup)
        results = [
            frames.decode(await session.evaluate(values))[0]['type']
            for values in (dict(incl='steep'), {})]
        await server.close()
        return session.info(), results

    info, results = asyncio.run(run())
    assert info['free']['incl'] == dict(min=0, max=90)
    assert results == ['error', 'result']


def test_a_session_with_data_has_residuals_and_a_chi_square(root, setup):
    # The data are the model at the start: its residuals and chi-square
    # are 0 there, and not elsewhere
    async def run():
        server = Server(root, LocalExecutor())
        session = await server.sessions.open(setup)
        fits.writeto(f'{root}/study/data/image.fits', model(
            await session.evaluate({})))
        await server.sessions.close(session.id)
        session = await server.sessions.open('study/setups/fit.yaml')
        results = [
            frames.decode(await session.evaluate(values))
            for values in ({}, dict(incl=80))]
        data = frames.decode(session.data())
        await server.close()
        return session.info(), data, results

    write_data_setup(root)
    info, data, (start, steeper) = asyncio.run(run())
    assert info['data'] is True
    assert [a['kind'] for a in data[0]['arrays']] == ['data']
    kinds = {a['kind']: x for a, x in zip(
        start[0]['arrays'], frames.arrays(*start), strict=True)}
    assert {'model', 'residual'} <= set(kinds)
    np.testing.assert_allclose(kinds['residual'], 0, atol=1e-6)
    assert start[0]['chi2'] == pytest.approx(0, abs=1e-9)
    assert steeper[0]['chi2'] > 1


def test_a_session_that_no_client_uses_is_closed(root, setup):
    async def run():
        server = Server(root, LocalExecutor())
        session = await server.sessions.open(setup)
        with session.using():
            await server.sessions.release(0)
            assert server.sessions.get(session.id) is session
        await server.sessions.release(60)
        assert server.sessions.get(session.id) is session
        await server.sessions.release(0)
        with pytest.raises(NotFound):
            server.sessions.get(session.id)
        await server.close()
    asyncio.run(run())


def test_a_session_of_an_invalid_configuration_does_not_open(root):
    async def run():
        server = Server(root, LocalExecutor())
        await server.sessions.open('study/galaxies/disk.yaml')
    with pytest.raises(Invalid, match="cannot set up"):
        asyncio.run(run())



def test_preferences_are_kept_in_the_folder_of_the_user(user_home):
    preferences = Preferences()
    assert user_folder() == user_home
    assert preferences.file == user_home / 'preferences.json'
    # None until one is set; the folder is made then
    assert preferences.read() == {} and not user_home.exists()
    assert preferences.update(dict(theme='clay', scheme='dark')) \
        == dict(theme='clay', scheme='dark')
    # Others are kept; null removes one
    assert preferences.update(dict(theme='glacier', scheme=None)) \
        == dict(theme='glacier')
    assert Preferences().read() == dict(theme='glacier')
    assert sorted(path.name for path in user_home.iterdir()) \
        == ['preferences.json']


@pytest.mark.parametrize('text', ['{"theme": ', '["clay"]'])
def test_preferences_mended_by_hand_are_kept_until_valid(user_home, text):
    user_home.mkdir()
    (user_home / 'preferences.json').write_text(text)
    with pytest.raises(Invalid, match='mend or delete'):
        Preferences().update(dict(theme='clay'))
    assert (user_home / 'preferences.json').read_text() == text


def test_the_cubes_kept_are_those_used():
    # Room for two: a third takes the place of the one not used for
    # longest; one larger than the room is kept alone
    cubes = [Cube.of(np.full((1, 2, 2), i, dtype=float)) for i in range(3)]
    kept = KeptCubes(2 * cubes[0].values.nbytes)
    assert kept.put('a', cubes[0]) == kept.put('b', cubes[1]) == []
    assert kept.get('a') is cubes[0]
    assert kept.put('c', cubes[2]) == ['b']
    assert kept.get('b') is None
    assert kept.put('large', Cube.of(np.zeros((5, 5, 5)))) == ['a', 'c']
    # Those not used for a while are released
    assert kept.release(60) == []
    assert kept.release(0) == ['large']


def test_a_cube_made_that_nothing_used_is_gone(tmp_path):
    views = Views(Workspace(str(tmp_path)))
    path = views.put(Cube.of(np.ones((2, 3, 3))))
    assert views.channel(path, 0, 1).shape == (3, 3)
    views.release(0)
    with pytest.raises(Gone, match='no longer in memory'):
        views.channel(path, 0, 1)
