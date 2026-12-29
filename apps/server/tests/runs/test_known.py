"""What is told of the runs, whoever started them."""

import asyncio
import json
import pathlib
import subprocess
import sys

import pytest

import gbkfit.outputs
import gbkfit.project
from gbkfit_server.errors import NotFound
from gbkfit_server.runs import known
from gbkfit_server.runs.models import (
    ProgressChanged,
    RunChanged,
    RunDeleted,
    StartRun,
)
from gbkfit_server.server import Server
from gbkfit_server.workspace.projects import rename_project

from stand_ins import FitsHere, change_process, ended_process, write_fit
from waiting import follow, is_idle, until


RUN = 'study/runs/disk/1'


@pytest.fixture(autouse=True)
def often(monkeypatch):
    """The runs are read more often than people need."""
    monkeypatch.setattr(known, '_READ', 0.01)
    monkeypatch.setattr(known, '_LOOK', 0.05)


def report(done, **more):
    """A report of a fit, as its run writes it: a line of JSON."""
    return json.dumps(dict(
        stage='fit', nevals=done, elapsed=0.5, merit='chi2', chi2=2.0,
        best_chi2=1.0, best=dict(a=1.0), final=False, done=done, total=9,
        unit='steps', step_models=1) | more) + '\n'


def scenario(root, act):
    """
    Do something with a server that follows the runs of the project;
    return the events of its runs and what it returned.
    """
    async def main():
        server = Server(root, FitsHere())
        async with asyncio.timeout(60), server.running():
            await server.runs.of('study')
            events, listening = follow(server)
            await asyncio.sleep(0)
            result = await act(server, events)
            await asyncio.sleep(0.05)
            listening.cancel()
        return events, result
    return asyncio.run(main())


async def told(events, count):
    """Wait for a number of events, and return the last."""
    await until(lambda: len(events) >= count)
    return events[-1]


async def begun(events):
    """
    Wait until a run that others started is told with the log that it
    can go on from, and return that event: it can be told before it has
    it too.
    """
    await until(lambda: events and events[-1].run.can_resume)
    return events[-1]


def test_a_run_of_the_command_line_is_followed(root):
    folder = pathlib.Path(root, RUN)

    async def act(server, events):
        writer = write_fit(folder)
        assert (await begun(events)).run.state == 'running'
        # Its reports, one of them half written
        reports = folder / 'logs/progress.jsonl'
        reports.write_text(
            report(1) + report(2) + '{"stage": ', encoding='utf-8')
        writer.record('logs/progress.jsonl', 'progress', 'jsonl')
        await until(lambda: any(e.type == 'progress' for e in events))
        [run] = server.snapshot(()).runs
        assert run.progress.done == 2
        # It is not changed by a report that says the same again
        before = len(events)
        await asyncio.sleep(0.1)
        assert len(events) == before
        writer.close('complete')
        await until(lambda: events[-1].type == 'run'
                    and events[-1].run.state == 'complete')

    events, _ = scenario(root, act)
    progress = [e for e in events if e.type == 'progress']
    assert [(e.project, e.run_id, e.progress.done) for e in progress] == [
        ('study', RUN, 2)]
    assert isinstance(progress[0], ProgressChanged)
    orders = [
        e.run.order if isinstance(e, RunChanged) else e.order
        for e in events]
    assert orders == sorted(set(orders))


def test_a_run_of_the_command_line_is_paused(root):
    # A process of its own, which Ctrl-C stops: also where the tests run
    # in the background of a shell, which has their children ignore it
    script = (
        "import signal, sys, time\n"
        "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
        "from stand_ins import write_fit\n"
        "with write_fit(sys.argv[1]):\n"
        "    time.sleep(60)")

    async def act(server, events):
        with subprocess.Popen(
                [sys.executable, '-c', script, str(pathlib.Path(root, RUN))],
                cwd=pathlib.Path(__file__).parents[1],
                stderr=subprocess.DEVNULL) as process:
            await begun(events)
            await server.control.stop(RUN, is_pause=True)
            # Asked twice, it is interrupted once
            await server.control.stop(RUN, is_pause=True)
            await until(lambda: process.poll() is not None)
        await until(lambda: events[-1].run.state == 'paused')

    events, _ = scenario(root, act)
    states = [e.run.state for e in events if e.run.state != 'running']
    assert states == ['stopping', 'paused']


@pytest.mark.parametrize('nevals', [1, 1000])
def test_a_run_that_goes_on_reports_its_new_progress_only(root, nevals):
    # Its file is written anew, shorter or longer than before
    folder = pathlib.Path(root, RUN)
    writer = write_fit(folder)
    reports = folder / 'logs/progress.jsonl'
    reports.write_text(report(8, nevals=88), encoding='utf-8')
    writer.record('logs/progress.jsonl', 'progress', 'jsonl')
    writer.close('interrupted')

    async def act(server, events):
        fits = server.control._executor
        await server.control.resume(RUN)
        await until(lambda: fits.processes)
        fits.processes[0].write()
        await until(lambda: events[-1].run.state == 'running')
        assert events[-1].run.progress is None
        reports.write_text(report(1, nevals=nevals), encoding='utf-8')
        await until(lambda: events[-1].type == 'progress')
        assert events[-1].progress.nevals == nevals
        fits.processes[0].end('complete')
    scenario(root, act)


def test_the_runs_that_were_there_are_no_events(root):
    for number in (1, 2):
        write_fit(pathlib.Path(root, f'study/runs/disk/{number}')).close()

    async def act(server, events):
        await asyncio.sleep(0.2)
        assert events == []
        # Nor are they among those that ended lately
        assert server.snapshot(()).runs == ()
    scenario(root, act)


def test_a_run_that_was_going_is_told_as_its_project_is_asked_for(root):
    # To those who connected before, whose snapshot does not have it
    async def main():
        server = Server(root, FitsHere())
        async with server.running():
            events, listening = follow(server)
            await asyncio.sleep(0)
            with write_fit(pathlib.Path(root, RUN)):
                assert server.snapshot(()).runs == ()
                [run] = (await server.runs.of('study')).runs
                await until(lambda: events)
                assert server.snapshot(()).runs == (run,)
            listening.cancel()
        return events[0], run
    event, run = asyncio.run(main())
    assert event == RunChanged(run=run)


def test_a_run_that_can_no_longer_be_read_is_told(root):
    folder = pathlib.Path(root, RUN)

    async def act(server, events):
        # Not one that never could be: it can wait in another server
        other = pathlib.Path(root, 'study/runs/disk/2')
        other.mkdir(parents=True)
        await asyncio.sleep(0.2)
        assert events == []
        assert len((await server.runs.of('study')).runs) == 1
        other.rmdir()
        gone = await told(events, 1)
        assert gone.type == 'run-deleted'
        events.clear()
        with write_fit(folder):
            order = (await begun(events)).run.order
            written = (folder / 'gbkfit.json').read_text(encoding='utf-8')
            (folder / 'gbkfit.json').write_text('{')
            await until(lambda: events[-1].run.state == 'unreadable')
            broken = events[-1]
            assert broken.run.order > order
            assert (await server.runs.of('study')).runs == (broken.run,)
            assert server.snapshot(()).runs == ()
            (folder / 'gbkfit.json').write_text(written, encoding='utf-8')
            await until(lambda: events[-1].run.state == 'running')
            assert server.snapshot(()).runs == (events[-1].run,)
    scenario(root, act)


def test_a_run_removed_by_hand_is_gone(root):
    folder = pathlib.Path(root, RUN)
    write_fit(folder).close()

    async def act(server, events):
        folder.rename(pathlib.Path(root, 'elsewhere'))
        gone = await told(events, 1)
        assert gone == RunDeleted(
            project='study', run_id=RUN, order=gone.order)
        assert (await server.runs.of('study')).runs == ()
    scenario(root, act)


def test_the_runs_of_a_project_that_moves_are_gone_from_it(root):
    write_fit(pathlib.Path(root, RUN)).close()

    async def act(server, events):
        rename_project(server.workspace, 'study', 'new')
        # Among the events of the project itself
        await until(lambda: any(
            isinstance(event, RunDeleted) for event in events))
        with pytest.raises(NotFound):
            await server.runs.of('study')
        [run] = (await server.runs.of('new')).runs
        assert (run.id, run.project) == ('new/runs/disk/1', 'new')
    scenario(root, act)


def test_a_run_killed_before_the_server_began_is_said_to_have_failed(root):
    folder = pathlib.Path(root, RUN)
    write_fit(folder)
    change_process(folder, id=ended_process())
    [run] = asyncio.run(Server(root, FitsHere()).runs.of('study')).runs
    assert (run.state, run.problem) == (
        'failed', 'its process ended before the fit did')


@pytest.mark.usefixtures('fittable')
def test_the_runs_of_other_tasks_are_left_out(root):
    async def act(server, events):
        folder = pathlib.Path(root, 'study/runs/disk')
        gbkfit.outputs.create(str(folder / '1'), 'eval').close()
        assert (await server.runs.of('study')).runs == ()
        with pytest.raises(NotFound, match='disk, run 1 does not exist'):
            await server.control.delete(RUN)
        # Its number is taken
        run = await server.control.start(StartRun(
            request_id='one', project='study', setup='disk'))
        assert run.number == 2
    scenario(root, act)


@pytest.mark.usefixtures('fittable')
def test_what_ended_lately_is_told_to_who_connects(root):
    async def act(server, events):
        fits = server.control._executor
        for number in range(10):
            await server.control.start(StartRun(
                request_id=str(number), project='study', setup='disk'))
            await until(lambda count=number: len(fits.processes) > count)
            fits.processes[-1].write()
            fits.processes[-1].end('complete')
            await until(lambda: is_idle(server))
        await server.control.start(StartRun(
            request_id='last', project='study', setup='disk'))
        shown = server.snapshot(()).runs
        assert [run.number for run in shown] == [11, *range(3, 11)]
        # Not one that is gone since
        await server.control.delete('study/runs/disk/10')
        assert [run.number for run in server.snapshot(()).runs] == [
            11, *range(2, 10)]
    scenario(root, act)


def test_the_list_is_as_its_events_told_it(root):
    write_fit(pathlib.Path(root, RUN)).close('interrupted')

    async def act(server, events):
        before = await server.runs.of('study')
        await server.control.stop(RUN, is_pause=True)
        await server.control.resume(RUN)
        after = await server.runs.of('study')
        assert after.order >= events[-1].run.order > before.order
        assert after.runs == (events[-1].run,)
    scenario(root, act)


def test_the_runs_are_followed_after_an_error(root, monkeypatch, caplog):
    looks = []

    def fail(path):
        looks.append(path)
        raise TypeError("a mistake of the code")

    async def act(server, events):
        with monkeypatch.context() as patch:
            patch.setattr(gbkfit.project, 'open', fail)
            await until(lambda: len(looks) > 1)
        with write_fit(pathlib.Path(root, RUN)):
            await told(events, 1)

    scenario(root, act)
    # Once, however long it fails
    assert caplog.text.count('Traceback') == 1
