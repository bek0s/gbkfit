"""The jobs: the tasks that they run, and how they end."""

import asyncio
import pathlib

import pytest
import ruamel.yaml

from gbkfit_server.runs.executor import LocalExecutor
from gbkfit_server.server import Server
from gbkfit_server.workspace.project_runs import describe_run

from stand_ins import HeldExecutor, KilledProcess, StartingExecutor
from waiting import ended


yaml = ruamel.yaml.YAML(typ='safe')


def test_a_job_runs_a_setup_into_its_runs(root, setup):
    async def run():
        server = Server(root, LocalExecutor())
        states = []

        async def follow():
            with server.events.subscribed() as events:
                async for event in events:
                    if event.type == 'job':
                        states.append(event.job.state)
        following = asyncio.create_task(follow())
        await asyncio.sleep(0)  # It subscribes
        options = dict(mode='model', config=setup, profile_iters=0)
        first = await ended(server.jobs.submit('eval', options))
        second = await ended(server.jobs.submit('eval', options))
        # The events sent are read before they end
        server.events.close()
        await following
        return server, first, second, states

    server, first, second, states = asyncio.run(run())
    assert (first.state, first.run) == ('complete', 'study/runs/disk/1')
    assert second.run == 'study/runs/disk/2'
    assert states == ['queued', 'running', 'complete'] * 2
    run = describe_run(server.workspace, first.run)
    assert run['status'] == 'complete'
    assert 'setup' in {p['kind'] for p in run['products']}


def test_a_job_whose_process_is_killed_says_so(root, setup):
    class Executor:
        capacity = 1

        async def start(self, task, options, cwd):
            return KilledProcess()

    async def run():
        server = Server(root, Executor())
        return await ended(server.jobs.submit('fit', dict(config=setup)))

    job = asyncio.run(run())
    assert job.state == 'failed'
    assert job.output == (
        "fitting\nkilled by the system (SIGKILL): most often, out of memory")


def test_data_are_prepared_beside_a_running_fit(root, setup):
    async def run():
        server = Server(root, HeldExecutor())
        fit = dict(config=setup)
        prep = dict(output_dir='study/data')
        async with server.running():
            jobs = [
                server.jobs.submit(task, options) for task, options in [
                    ('fit', fit), ('fit', fit),
                    ('prep_pixel_brightness', prep),
                    ('prep_pixel_brightness', prep)]]
            await asyncio.sleep(0.1)
            before = [job.state for job in jobs]
            # The next fit starts as the first ends, not as prep does
            server.jobs.stop(jobs[2].id)
            await asyncio.sleep(0.1)
            after = [job.state for job in jobs]
        return before, after

    before, after = asyncio.run(run())
    assert before == ['running', 'queued', 'running', 'queued']
    assert after == ['running', 'queued', 'stopped', 'running']


@pytest.mark.parametrize('closes', [False, True])
def test_a_job_that_starts_is_stopped(root, setup, closes):
    # By the user, or as the server closes, before it has a process
    async def run():
        server = Server(root, StartingExecutor())
        async with asyncio.timeout(5), server.running():
            job = server.jobs.submit('fit', dict(config=setup))
            await asyncio.sleep(0.01)
            if not closes:
                server.jobs.stop(job.id)
                await ended(job)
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
        [change] = server.recipes.changes(setup, setup, waiting.texts)
        assert (change.before, change.after) == (30, 31)
        assert server.recipes.changes(setup, setup, last.texts) == []
        return [await ended(job) for job in (first, waiting, last)]

    def posa(job):
        assert job.state == 'complete', job.output
        config = yaml.load(pathlib.Path(root, job.run, 'config.yaml'))
        return config['params']['properties']['posa']

    first, waiting, last = asyncio.run(run())
    assert [posa(job) for job in (first, waiting, last)] == [30, 30, 31]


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
