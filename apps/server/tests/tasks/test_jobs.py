"""
A project, a setup or a run cannot be changed while a run or a
preparation uses it.
"""

import asyncio
import pathlib
import threading

import numpy as np
import pytest

import gbkfit.outputs
import gbkfit.setup
from gbkfit_server.errors import InUse, NotFound
from gbkfit_server.runs.models import StartRun
from gbkfit_server.server import Server
from gbkfit_server.tasks.preparations import PreparationRequest
from gbkfit_server.workspace.pieces import rename_piece
from gbkfit_server.workspace.projects import rename_project
from gbkfit_server.workspace.revisions import ANY

from builders import write_cube
from stand_ins import HeldExecutor, write_fit
from waiting import is_idle, until


pytestmark = pytest.mark.usefixtures('fittable')

FIRST = 'study/runs/disk/1'
SECOND = 'study/runs/disk/2'
SETUP = 'study/setups/disk.yaml'

A_RUN = StartRun(request_id='run', project='study', setup='disk')


def preparation(**options):
    """Return the request for a preparation in the project."""
    return PreparationRequest(
        request_id='preparation', project='study',
        task='prep_pixel_brightness', options=options)


def said_of(server, path):
    """Return the error for a change of something that is in use."""
    with pytest.raises(InUse) as refused, server.jobs.idle(path):
        raise AssertionError("it is idle")
    return str(refused.value)


def test_what_a_run_is_of_is_kept_while_it_waits(root):
    async def main():
        server = Server(root, HeldExecutor())
        write_fit(pathlib.Path(root, FIRST)).close('interrupted')
        async with server.running():
            # The first run is new, and the second is resumed
            await server.control.start(A_RUN)
            for path in ('study', SETUP, SECOND):
                assert said_of(server, path) == (
                    "disk, run 2 is waiting or running: stop it first")
            assert is_idle(server, FIRST)
            await server.control.resume(FIRST)
            assert not is_idle(server, FIRST)
            assert said_of(server, SETUP) == (
                f"'{SETUP}' has 2 runs waiting or running: stop them first")
            for path in ('study/setups/other.yaml', 'study/runs/disk/11'):
                assert is_idle(server, path)
        assert is_idle(server, 'study')
    asyncio.run(main())


def test_what_a_run_of_the_command_line_is_of_is_kept(root):
    server = Server(root, HeldExecutor())
    writer = write_fit(pathlib.Path(root, FIRST))
    for path in ('study', SETUP, FIRST):
        assert said_of(server, path) == (
            "disk, run 1 is waiting or running: stop it first")
    assert is_idle(server, 'study/data/cube.fits')
    writer.close('complete')
    assert is_idle(server, 'study')


def test_the_files_of_a_preparation_are_kept(root):
    file = f"study/{write_cube(root, 'cube.fits', np.zeros((1, 1, 1)))}"

    async def main():
        server = Server(root, HeldExecutor())
        async with server.running():
            await server.control.start(A_RUN)
            done = await server.preparations.start(preparation(file_d=file))
            assert said_of(server, 'study') == (
                "'study' has a run and a preparation waiting or running: "
                "stop them first")
            assert said_of(server, file) == (
                f"'{file}' has a preparation waiting or running: stop it "
                f"first")
            await server.preparations.stop(done.id)
            await until(lambda: is_idle(server, file))
    asyncio.run(main())


@pytest.mark.parametrize(('move', 'said'), [
    (lambda workspace: rename_project(workspace, 'study', 'moved'), 'study'),
    (lambda workspace: rename_piece(
        workspace, 'study', 'setups', 'disk', 'new', ANY),
     "no setup 'disk'")])
def test_a_setup_that_moves_as_it_is_checked_is_not_found(
        root, monkeypatch, move, said):
    server = Server(root, HeldExecutor())
    describe = gbkfit.setup.describe

    def once_moved(*args, **options):
        move(server.workspace)
        return describe(*args, **options)
    monkeypatch.setattr(gbkfit.setup, 'describe', once_moved)
    with pytest.raises(NotFound, match=said):
        asyncio.run(server.control.start(A_RUN))


@pytest.mark.parametrize('what', ['run', 'preparation'])
def test_nothing_starts_in_a_project_that_moves(root, what):
    server = Server(root, HeldExecutor())
    is_moving, may_move = threading.Event(), threading.Event()

    def move():
        with server.jobs.idle('study'):
            is_moving.set()
            may_move.wait()
            rename_project(server.workspace, 'study', 'moved')

    async def main():
        async with server.running():
            moving = asyncio.create_task(asyncio.to_thread(move))
            await asyncio.to_thread(is_moving.wait)
            starting = asyncio.create_task(
                server.control.start(A_RUN) if what == 'run'
                else server.preparations.start(preparation()))
            await asyncio.sleep(0.1)
            assert not starting.done()
            may_move.set()
            await moving
            with pytest.raises(NotFound):
                await starting
    asyncio.run(main())
    # Nothing is left at the old path
    assert not pathlib.Path(root, 'study').exists()
    assert gbkfit.outputs.MANIFEST not in [
        path.name for path in pathlib.Path(root, 'moved').rglob('*')]
