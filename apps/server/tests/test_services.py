"""
Tests for the services of the server: the workspace, the jobs (which run
the tasks of the library), the live sessions, and the preferences of
the user.
"""

import asyncio
import datetime
import pathlib
import signal

import numpy as np
import pytest
import ruamel.yaml
from astropy.io import fits

import gbkfit.io
import gbkfit.outputs
import gbkfit.project
from gbkfit_server.services import frames
from gbkfit_server.services.devices import devices
from gbkfit_server.services.errors import Invalid
from gbkfit_server.services.executors import LocalExecutor
from gbkfit_server.services.preferences import Preferences, user_folder
from gbkfit_server.services.server import Server
from gbkfit_server.services.sessions import Latest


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


def test_a_paused_run_goes_on_or_is_stopped(root, setup):
    async def run():
        server = Server(root, HeldExecutor())

        async def interrupt(job, pause):
            """Return the status of the run of a job once interrupted."""
            await asyncio.sleep(0.05)
            path = str(pathlib.Path(root, job.run))
            # (the manifest that its task would write)
            gbkfit.outputs.create(path, 'fit', if_exists='overwrite') \
                .close('interrupted')
            server.jobs.stop(job.id, pause)
            await ended(job)
            return server.workspace.run(job.run)['status']

        fit = server.jobs.submit('fit', dict(config=setup))
        statuses = [await interrupt(fit, pause=True)]
        resume = 'resume', dict(output_dir=fit.run)
        for pause in (False, True):
            statuses.append(
                await interrupt(server.jobs.submit(*resume), pause))
        server.jobs.end_pause(fit.run)
        statuses.append(server.workspace.run(fit.run)['status'])
        await server.close()
        return statuses

    assert asyncio.run(run()) == [
        'paused', 'interrupted', 'paused', 'interrupted']


def test_a_run_that_goes_on_reports_its_new_progress_only(root, setup):
    async def run():
        server = Server(root, HeldExecutor())
        reports = []

        async def follow():
            async for event in server.events.subscribe():
                if event.kind == 'progress':
                    reports.append(event.data['report'])
        following = asyncio.create_task(follow())
        path = pathlib.Path(root, 'study/runs/disk/1')
        with gbkfit.outputs.create(str(path), 'fit') as writer:
            writer.record('progress.jsonl', 'progress', 'jsonl')
            progress = path / 'progress.jsonl'
            progress.write_text('1\n2\n3\n')
        server.jobs.submit('resume', dict(output_dir='study/runs/disk/1'))
        await asyncio.sleep(0.7)
        before = list(reports)
        # Its file is written anew
        progress.write_text('4\n')
        await asyncio.sleep(0.7)
        following.cancel()
        await server.close()
        return before, reports

    assert asyncio.run(run()) == ([], [4])


def test_a_job_that_waits_runs_what_it_was_submitted_with(root, setup):
    # Its setup and a piece of it are changed while another runs: its run
    # is of them as they were, and the next one as they are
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
        array for info, array in zip(header['arrays'], frames.arrays(
            header, data)) if info['kind'] == 'model']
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
        start[0]['arrays'], frames.arrays(*start))}
    assert {'model', 'residual'} <= set(kinds)
    np.testing.assert_allclose(kinds['residual'], 0, atol=1e-6)
    assert start[0]['chi2'] == pytest.approx(0, abs=1e-9)
    assert steeper[0]['chi2'] > 1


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
