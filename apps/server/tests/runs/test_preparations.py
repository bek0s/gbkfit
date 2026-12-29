"""When the preparations start, and how they end."""

import asyncio

import pytest

from gbkfit_server.errors import Invalid
from gbkfit_server.runs.models import StartRun
from gbkfit_server.runs.preparations import PreparationRequest
from gbkfit_server.server import Server

from stand_ins import HeldExecutor, KilledProcess, StartingExecutor
from waiting import until


def asked(name):
    """The request of a preparation, by its name."""
    return PreparationRequest(
        request_id=name, project='study', task='prep_pixel_brightness',
        options={})


def states(server):
    """The states of the preparations, the oldest first."""
    return [one.state for one in server.preparations.all()]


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
            [fit] = server.runs.launched()
            assert fit.state == 'starting'
            assert states(server) == ['running', 'queued', 'queued']
            assert server.preparations.busy('study') == 3
            # One that waits is cancelled at once, and the next starts
            # as the first ends
            server.preparations.stop(two.id)
            assert states(server) == ['running', 'cancelled', 'queued']
            server.preparations.stop(one.id)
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
    # By the user, or as the server closes, before it has a process
    async def main():
        server = Server(root, StartingExecutor())
        async with asyncio.timeout(5), server.running():
            one = await server.preparations.start(asked('a'))
            await asyncio.sleep(0.01)
            if not closes:
                server.preparations.stop(one.id)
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
