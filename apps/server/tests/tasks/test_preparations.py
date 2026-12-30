"""The start, the order and the end of preparations."""

import asyncio
import json
import pathlib

import pytest

from gbkfit_server.errors import Invalid
from gbkfit_server.runs.models import StartRun
from gbkfit_server.server import Server
from gbkfit_server.tasks.preparation_folders import make_folder
from gbkfit_server.tasks.preparations import PreparationRequest

from stand_ins import (
    HeldExecutor,
    KilledProcess,
    StartingExecutor,
    ended_process,
)
from waiting import until


def asked(name):
    """Return the request for a preparation."""
    return PreparationRequest(
        request_id=name, project='study', task='prep_pixel_brightness',
        options={})


def states(server):
    """Return the states of the preparations, the oldest first."""
    return [one.state for one in server.preparations.all()]


@pytest.mark.usefixtures('fittable')
def test_they_run_one_at_a_time_beside_a_fit(root):
    async def main():
        server = Server(root, HeldExecutor())
        async with server.running():
            await server.control.start(StartRun(
                request_id='fit', project='study', setup='disk'))
            one, two, _ = [
                await server.preparations.start(asked(name))
                for name in 'abc']
            await until(lambda: states(server)[0] == 'running')
            [fit] = server.snapshot(()).runs
            assert fit.state == 'starting'
            assert states(server) == ['running', 'queued', 'queued']
            # A waiting preparation is cancelled at once. The next
            # starts when the first has ended.
            await server.preparations.stop(two.id)
            assert states(server) == ['running', 'cancelled', 'queued']
            await server.preparations.stop(one.id)
            await until(lambda: states(server) == [
                'cancelled', 'cancelled', 'running'])
        return states(server)

    assert asyncio.run(main()) == ['cancelled'] * 3


def test_one_asked_for_twice_runs_once(root):
    async def main():
        server = Server(root, HeldExecutor())
        async with server.running():
            first = await server.preparations.start(asked('a'))
            again = await server.preparations.start(asked('a'))
            with pytest.raises(Invalid, match="had the request_id 'a'"):
                await server.preparations.start(asked('a').model_copy(
                    update=dict(is_preview=True)))
            return first.id == again.id, len(server.preparations.all())

    assert asyncio.run(main()) == (True, 1)


@pytest.mark.parametrize('closes', [False, True])
def test_one_that_starts_is_stopped(root, closes):
    # The user or the end of the server stops a preparation that has no
    # process yet
    async def main():
        server = Server(root, StartingExecutor())
        async with asyncio.timeout(5), server.running():
            one = await server.preparations.start(asked('a'))
            await asyncio.sleep(0.01)
            if not closes:
                await server.preparations.stop(one.id)
                await until(lambda: states(server) == ['cancelled'])
        return states(server)

    assert asyncio.run(main()) == ['cancelled']


def test_one_whose_process_is_killed_says_so(root):
    class Executor:
        capacity = 1

        async def start(self, task, options, cwd):
            return KilledProcess()

    async def main():
        server = Server(root, Executor())
        async with server.running():
            await server.preparations.start(asked('a'))
            await until(lambda: states(server) == ['failed'])
            return server.preparations.all()[0]

    failed = asyncio.run(main())
    assert failed.problem == (
        "killed by the system (SIGKILL): most often, out of memory")
    assert failed.log_end == 'fitting'


def test_a_server_leaves_the_files_of_another_that_runs(root):
    # Two servers use the same folder of projects. The preparation of
    # the first goes on while the second starts and ends.
    async def main():
        first = Server(root, HeldExecutor())
        data = pathlib.Path(root, 'study/data')
        async with first.running():
            await first.preparations.start(asked('a'))
            await until(lambda: states(first) == ['running'])
            [folder] = data.glob('.prep-*')
            async with Server(root, HeldExecutor()).running():
                assert folder.exists()
            assert folder.exists()
        assert not folder.exists()
        # The next server deletes the files that a killed server left.
        # It leaves the files of a server on another machine, because it
        # cannot know whether that server still runs.
        for name, change in (
                ('killed', dict(number=ended_process())),
                ('elsewhere', dict(machine='elsewhere'))):
            left = data / f'.prep-{name}'
            make_folder(left)
            file = left / 'server.json'
            file.write_text(json.dumps(
                json.loads(file.read_text(encoding='utf-8')) | change),
                encoding='utf-8')
        async with Server(root, HeldExecutor()).running():
            return [folder.name for folder in data.glob('.prep-*')]

    assert asyncio.run(main()) == ['.prep-elsewhere']
