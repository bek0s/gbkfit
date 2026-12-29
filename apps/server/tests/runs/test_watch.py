"""
The runs that are running, whoever started them: followed, stopped and
paused.
"""

import asyncio
import json
import pathlib
import subprocess
import sys

import pytest

import gbkfit.outputs
import gbkfit.project
from gbkfit_server.errors import InUse, Invalid
from gbkfit_server.runs.watch import RunReported, RunStatusChanged
from gbkfit_server.server import Server
from gbkfit_server.workspace.project_runs import describe_run
from gbkfit_server.workspace.projects import delete_project, rename_project

from stand_ins import HeldExecutor
from waiting import ended, follow, until


def test_a_paused_run_goes_on_or_is_stopped(root, setup):
    async def run():
        server = Server(root, HeldExecutor())
        async with server.running():

            async def interrupt(job, write, pause):
                """
                Interrupt the run of a job, which its task writes as
                write does; return its status.
                """
                await until(lambda: job.run is not None)
                writer = write(str(pathlib.Path(root, job.run)))
                await until(lambda: server.watch.running())
                server.watch.stop(job.run, pause)
                writer.close('interrupted')
                await ended(job)
                await until(lambda: not server.watch.running())
                return describe_run(server.workspace, job.run)['status']

            def create(path):
                return gbkfit.outputs.create(
                    path, 'fit', if_exists='overwrite')

            fit = server.jobs.submit('fit', dict(config=setup))
            statuses = [await interrupt(fit, create, pause=True)]
            resume = 'resume', dict(output_dir=fit.run)
            for pause in (False, True):
                statuses.append(await interrupt(
                    server.jobs.submit(*resume), gbkfit.outputs.reopen, pause))
            server.watch.end_pause(fit.run)
            statuses.append(describe_run(server.workspace, fit.run)['status'])
        return statuses

    assert asyncio.run(run()) == [
        'paused', 'interrupted', 'paused', 'interrupted']


def test_a_run_that_is_not_of_a_job_is_followed(root):
    path = pathlib.Path(root, 'study/runs/disk/1')

    async def run():
        server = Server(root, HeldExecutor())
        async with server.running():
            server.watch.watch('study')
            events, listening = follow(server)
            # As the command line writes it, with a report half written
            with gbkfit.outputs.create(str(path), 'fit') as writer:
                await until(server.watch.running)
                writer.record('progress.jsonl', 'progress', 'jsonl')
                (path / 'progress.jsonl').write_text('{"done": 1}\n{"done": 2')
                await until(lambda: server.watch.running()[0].report)
                [running] = server.watch.running()
                for change in (
                        lambda: delete_project(server.workspace, 'study'),
                        lambda: rename_project(
                            server.workspace, 'study', 'new')):
                    with pytest.raises(InUse, match='still running'):
                        change()
            await until(lambda: not server.watch.running())
            await asyncio.sleep(0)
            listening.cancel()
        return running, events

    running, events = asyncio.run(run())
    name = 'study/runs/disk/1'
    assert (running.run, running.report) == (name, dict(done=1))
    assert [event for event in events if event.type == 'report'] == [
        RunReported(run=name, report=dict(done=1))]
    statuses = [event for event in events if event.type == 'run-status']
    assert statuses[0] == RunStatusChanged(run=name, status='running')
    assert statuses[-1] == RunStatusChanged(run=name, status='complete')


def test_a_run_that_is_not_of_a_job_is_paused(root):
    # A process of its own, as of the command line, which Ctrl-C stops
    path = pathlib.Path(root, 'study/runs/disk/1')
    script = (
        "import sys, time; from gbkfit import outputs\n"
        "with outputs.create(sys.argv[1], 'fit'):\n"
        "    time.sleep(60)")

    async def run():
        server = Server(root, HeldExecutor())
        async with server.running():
            server.watch.watch('study')
            with subprocess.Popen(
                    [sys.executable, '-c', script, str(path)],
                    stderr=subprocess.DEVNULL) as process:
                await until(server.watch.running)
                server.watch.stop('study/runs/disk/1', pause=True)
                await until(lambda: process.poll() is not None)
            with pytest.raises(Invalid, match='is not running'):
                server.watch.stop('study/runs/disk/1')
        return describe_run(server.workspace, 'study/runs/disk/1')['status']

    assert asyncio.run(run()) == 'paused'


def test_runs_that_ended_before_are_not_events(root):
    path = pathlib.Path(root, 'study/runs/disk')

    async def run():
        with gbkfit.outputs.create(str(path / '1'), 'fit'):
            pass
        server = Server(root, HeldExecutor())
        async with server.running():
            events, listening = follow(server)
            server.watch.watch('study')
            with gbkfit.outputs.create(str(path / '2'), 'fit'):
                await until(server.watch.running)
            await until(lambda: not server.watch.running())
            await asyncio.sleep(0)
            listening.cancel()
        return {event.run for event in events}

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
        async with server.running():
            server.watch.watch('study')
            await asyncio.sleep(0.2)
            with gbkfit.outputs.reopen(str(path)):
                await until(server.watch.running)
                before = server.watch.running()[0].report
                # Its file is written anew
                progress.write_text(json.dumps(report) + '\n')
                await until(lambda: server.watch.running()[0].report)
                after = server.watch.running()[0].report
        return before, after

    assert asyncio.run(run()) == (None, report)


def test_the_runs_are_followed_after_an_error(root, monkeypatch, caplog):
    looks = []

    def fail(path):
        looks.append(path)
        raise TypeError("a mistake of the code")

    async def run():
        server = Server(root, HeldExecutor())
        async with server.running():
            with monkeypatch.context() as patch:
                patch.setattr(gbkfit.project, 'open', fail)
                server.watch.watch('study')
                await until(lambda: len(looks) > 1)
            path = pathlib.Path(root, 'study/runs/disk/1')
            with gbkfit.outputs.create(str(path), 'fit'):
                await until(server.watch.running)

    asyncio.run(run())
    # Once, however long it fails
    assert caplog.text.count('Traceback') == 1
