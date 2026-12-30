"""
The states of a run: how a run gets into each state, and what can be
done with it there.
"""

import asyncio
import pathlib

import pytest

from gbkfit_server.errors import NotFound, ServiceError
from gbkfit_server.runs.known import state_of
from gbkfit_server.runs.models import StartRun
from gbkfit_server.server import Server

from stand_ins import OFTEN, FitsHere, change_process, ended_process, write_fit
from waiting import until


@pytest.mark.parametrize('stage, files, state, asked', [
    # The stage of the run in the server, the state in its files, the
    # state of the run, and its state after a request to stop it
    ('waits', None, 'queued', 'queued'),
    ('waits', 'paused', 'queued', 'queued'),
    ('waits', 'stopped', 'queued', 'queued'),
    ('waits', 'failed', 'queued', 'queued'),
    ('waits', 'dead', 'queued', 'queued'),
    ('starts', None, 'starting', 'stopping'),
    ('starts', 'running', 'running', 'stopping'),
    ('starts', 'dead', 'running', 'stopping'),
    ('starts', 'complete', 'complete', 'complete'),
    ('starts', 'failed', 'failed', 'failed'),
    ('starts', 'stopped', 'stopped', 'stopped'),
    ('starts', 'paused', 'paused', 'paused'),
    ('broke', None, 'failed', 'failed'),
    ('broke', 'paused', 'failed', 'failed'),
    ('broke', 'stopped', 'failed', 'failed'),
    ('ended', 'dead', 'failed', 'failed'),
    ('ended', 'complete', 'complete', 'complete'),
    ('ended', 'failed', 'failed', 'failed'),
    ('ended', 'stopped', 'stopped', 'stopped'),
    ('ended', 'paused', 'paused', 'paused'),
    (None, 'running', 'running', 'stopping'),
    (None, 'dead', 'failed', 'failed'),
    (None, 'complete', 'complete', 'complete'),
    (None, 'failed', 'failed', 'failed'),
    (None, 'stopped', 'stopped', 'stopped'),
    (None, 'paused', 'paused', 'paused'),
    (None, None, 'unreadable', 'unreadable')])
def test_a_run_is_in_one_state(stage, files, state, asked):
    assert state_of(stage, files) == state
    assert state_of(stage, files, is_stopping=True) == asked


# ---------------------------------------------------------------------
# These functions bring a run of the setup 'disk' into each state. They
# get the server, its executor, and the folder of the run.


async def started(server, fits, folder):
    """Start a run, and wait for its process."""
    await server.control.start(StartRun(
        request_id='one', project='study', setup='disk'))
    await until(lambda: fits.processes)


async def queued(server, fits, folder):
    """Make a run that waits behind another."""
    await server.control.start(StartRun(
        request_id='other', project='study', setup='disk'))
    await until(lambda: fits.processes)
    await server.control.start(StartRun(
        request_id='one', project='study', setup='disk'))


async def running(server, fits, folder):
    await started(server, fits, folder)
    fits.processes[-1].write()


async def running_least_squares(server, fits, folder):
    """Make a running fit that cannot be resumed."""
    await started(server, fits, folder)
    fits.processes[-1].write('scipy.least_squares')


async def stopping(server, fits, folder):
    """Make a run that has not ended yet after a request to stop."""
    await running(server, fits, folder)
    await until(lambda: (folder / 'gbkfit.json').exists())
    fits.processes[-1].interrupt = lambda: None
    await reaches(server, folder, 'running')
    await server.control.stop(name_of(folder))


async def elsewhere(server, fits, folder):
    write_fit(folder)
    change_process(folder, machine='elsewhere')


async def dead(server, fits, folder):
    """Make a run whose process was killed before the server started."""
    write_fit(folder)
    change_process(folder, id=ended_process())


async def killed(server, fits, folder):
    """Make a run whose process is killed while the server runs."""
    await running(server, fits, folder)
    await reaches(server, folder, 'running')
    fits.processes[-1].end(status=-9)


async def complete(server, fits, folder):
    write_fit(folder).close('complete')


async def failed(server, fits, folder):
    write_fit(folder).close('failed')


async def stopped(server, fits, folder):
    write_fit(folder).close('interrupted')


async def paused(server, fits, folder):
    await stopped(server, fits, folder)
    (folder / 'paused').touch()


async def least_squares(server, fits, folder):
    """Make a stopped run without the log that a resume needs."""
    write_fit(folder, 'scipy.least_squares').close('interrupted')


async def broke(server, fits, folder):
    """Make a run that failed before it wrote a file."""
    await started(server, fits, folder)
    fits.processes[-1].end(status=1, words='error: no such driver')


async def empty(server, fits, folder):
    """Make the empty folder of such a run, before the server starts."""
    folder.mkdir(parents=True)


async def paused_queued(server, fits, folder):
    """Make a paused run that waits for its turn to be resumed."""
    await paused(server, fits, folder)
    await server.control.start(StartRun(
        request_id='other', project='study', setup='disk'))
    await until(lambda: fits.processes)
    await server.control.resume(name_of(folder))


async def paused_starting(server, fits, folder):
    await paused(server, fits, folder)
    await server.control.resume(name_of(folder))
    await until(lambda: fits.processes)


async def paused_running(server, fits, folder):
    await paused_starting(server, fits, folder)
    fits.processes[-1].write()


async def paused_broke(server, fits, folder):
    """Make a paused run that failed when it was resumed."""
    await paused_starting(server, fits, folder)
    fits.processes[-1].end(status=1, words='error: no such driver')


def name_of(folder):
    """
    Return the id of a run: the path of its folder in the workspace.
    """
    return f'study/runs/disk/{folder.name}'


async def state_now(server, folder):
    """
    Return the state of a run in the list of the project, or 'gone'.
    """
    runs = (await server.runs.follow('study')).runs
    return next(
        (run.state for run in runs if run.id == name_of(folder)), 'gone')


async def reaches(server, folder, state):
    """Wait until a run is in a state."""
    for _ in range(300):
        if (now := await state_now(server, folder)) == state:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"it is {now}, not {state}")


# For each function above: the state of the run, and then the state
# after it is stopped, paused, resumed or deleted, or the type of the
# error
TABLE = [
    (queued, 'queued', 'gone', 'gone', 'queued', 'in-use'),
    (started, 'starting', 'gone', 'gone', 'starting', 'in-use'),
    (running, 'running', 'stopped', 'paused', 'running', 'in-use'),
    (running_least_squares, 'running', 'stopped', 'wrong-state', 'running',
     'in-use'),
    (stopping, 'stopping', 'stopping', 'stopping', 'stopping', 'in-use'),
    (elsewhere, 'running', 'in-use', 'in-use', 'running', 'in-use'),
    (complete, 'complete', 'complete', 'complete', 'wrong-state', 'gone'),
    (failed, 'failed', 'failed', 'failed', 'starting', 'gone'),
    (dead, 'failed', 'failed', 'failed', 'starting', 'gone'),
    (killed, 'failed', 'failed', 'failed', 'starting', 'gone'),
    (broke, 'failed', 'failed', 'failed', 'wrong-state', 'gone'),
    (stopped, 'stopped', 'stopped', 'stopped', 'starting', 'gone'),
    (least_squares, 'stopped', 'stopped', 'stopped', 'wrong-state', 'gone'),
    (paused, 'paused', 'stopped', 'paused', 'starting', 'gone'),
    (empty, 'unreadable', 'unreadable', 'unreadable', 'wrong-state', 'gone'),
    (paused_queued, 'queued', 'paused', 'paused', 'queued', 'in-use'),
    (paused_starting, 'starting', 'paused', 'paused', 'starting', 'in-use'),
    (paused_running, 'running', 'stopped', 'paused', 'running', 'in-use'),
    (paused_broke, 'failed', 'failed', 'failed', 'starting', 'gone')]
ACTIONS = ['stop', 'pause', 'resume', 'delete']


@pytest.mark.usefixtures('fittable')
@pytest.mark.parametrize('action', range(4), ids=ACTIONS)
@pytest.mark.parametrize('come, state, ends', [
    pytest.param(come, state, ends, id=come.__name__)
    for come, state, *ends in TABLE])
def test_what_can_be_done_with_a_run(
        root, come, state, ends, action):
    expected = ends[action]
    number = 2 if come is queued else 1
    folder = pathlib.Path(root, f'study/runs/disk/{number}')
    run_id = name_of(folder)

    async def main():
        fits = FitsHere()
        server = Server(root, fits, limits=OFTEN)
        async with asyncio.timeout(20), server.running():
            await come(server, fits, folder)
            await reaches(server, folder, state)
            control = server.control
            act = [
                lambda: control.stop(run_id),
                lambda: control.stop(run_id, is_pause=True),
                lambda: control.resume(run_id),
                lambda: control.delete(run_id)][action]
            if expected in ('in-use', 'wrong-state'):
                with pytest.raises(ServiceError) as error:
                    await act()
                assert error.value.type == expected
                assert await state_now(server, folder) == state
            else:
                # A second request does no harm. The exception is a run
                # that is paused again: a second stop turns the pause
                # into a stop.
                await act()
                if (ACTIONS[action], expected) != ('stop', 'paused') \
                        and expected != 'gone':
                    await act()
                await reaches(server, folder, expected)
                if expected == 'gone':
                    with pytest.raises(NotFound):
                        await act()
            for process in fits.processes:
                process.end('interrupted')
    asyncio.run(main())
