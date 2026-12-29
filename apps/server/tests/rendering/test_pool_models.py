"""
Which worker of the pool a render is given to, and when the workers
close the models that they keep (see RenderPool); of stand-ins for the
processes of the workers.
"""

import asyncio
import dataclasses

import pytest

import gbkfit_server.rendering.pool
from gbkfit_server.errors import Unavailable
from gbkfit_server.events import Events
from gbkfit_server.rendering.pool import RenderPool
from gbkfit_server.rendering.request import CloseModels, Rendered
from gbkfit_server.workspace.workspace import Workspace

from waiting import until


@dataclasses.dataclass
class Asked:
    """
    A render of a model that is kept, if it has a key, which ends once
    it may; the room that it needs: some, all of that of the models that
    are kept, or more.
    """
    model_key: str | None = None
    may_end: asyncio.Event | None = None
    room: str = 'some'
    title = 'asked'


class Process:
    """The process of a worker, which answers with itself."""

    def __init__(self, processes):
        self._processes = processes
        self.keeps = ()
        self.asked = []
        self.has_ended = False
        processes.append(self)

    async def ask(self, message, tell):
        request, _ = message
        self.asked.append(request)
        if isinstance(request, CloseModels):
            self.keeps = ()
            return Rendered(None, ())
        if request.room == 'more' or request.room == 'all' and any(
                process.keeps for process in self._processes):
            raise Unavailable("no memory left")
        if request.may_end is not None:
            await request.may_end.wait()
        if request.model_key is not None:
            self.keeps = (*self.keeps, request.model_key)
        return Rendered(self, self.keeps)

    def kill(self):
        self.has_ended = True

    async def end(self):
        self.kill()


@pytest.fixture
def processes(monkeypatch):
    """The processes of the workers, as they start."""
    started = []

    class Processes:
        @staticmethod
        async def start(*args, **options):
            return Process(started)
    monkeypatch.setattr(
        gbkfit_server.rendering.pool, 'WorkerProcess', Processes)
    return started


@pytest.fixture
def pool(root, processes):
    """A pool of two workers, which keep their models for long."""
    return RenderPool(Workspace(root), Events(), size=2, model_life=60)


def test_a_worker_is_ready_before_the_first_render(pool, processes):
    async def main():
        async with pool:
            await until(lambda: len(processes) == 1)
            assert await pool.render(Asked()) is processes[0]
        assert processes[0].has_ended
    asyncio.run(main())


def test_a_render_goes_to_the_worker_that_keeps_its_model(pool, processes):
    async def main():
        async with pool:
            first = await pool.render(Asked('a'))
            await until(lambda: len(processes) == 2)
            # Of another model, or of none: the one used longest ago
            second = await pool.render(Asked('b'))
            assert second is not first
            for key, worker in (
                    ('a', first), ('a', first), ('b', second), ('a', first),
                    (None, second), ('b', second), ('c', first)):
                assert await pool.render(Asked(key)) is worker
            # Not once it is busy
            may_end = asyncio.Event()
            busy = asyncio.create_task(pool.render(Asked('a', may_end)))
            await until(lambda: first.asked[-1].may_end is may_end)
            assert await pool.render(Asked('a')) is second
            may_end.set()
            assert await busy is first
    asyncio.run(main())


def test_the_models_are_closed_on_demand(pool, processes):
    async def main():
        async with pool:
            may_end = asyncio.Event()
            busy = asyncio.create_task(pool.render(Asked('a', may_end)))
            await until(lambda: len(processes) == 2)
            free = await pool.render(Asked('b'))
            pool.close_models()
            await until(lambda: free.keeps == ())
            # One that renders closes them after it
            may_end.set()
            worker = await busy
            await until(lambda: worker.keeps == ())
            assert isinstance(worker.asked[-1], CloseModels)
            # The next render finds it free, and keeps its model
            assert await pool.render(Asked('c')) in (worker, free)
            await asyncio.sleep(0.01)
            assert ('c',) in (worker.keeps, free.keeps)
    asyncio.run(main())


def test_the_models_are_closed_once_nobody_asks_for_them(root, processes):
    async def main():
        async with RenderPool(
                Workspace(root), Events(), size=1, model_life=0.1) as pool:
            for _ in range(6):
                worker = await pool.render(Asked('a'))
                await asyncio.sleep(0.03)
                assert worker.keeps
            await until(lambda: worker.keeps == ())
            # It still renders
            assert await pool.render(Asked('a')) is worker
            assert worker.keeps == ('a',)
    asyncio.run(main())


def test_a_render_without_memory_is_tried_without_the_models(
        pool, processes):
    async def main():
        async with pool:
            await pool.render(Asked('a'))
            await until(lambda: len(processes) == 2)
            await pool.render(Asked('b'))
            worker = await pool.render(Asked('c', room='all'))
            assert [p.keeps for p in processes if p is not worker] == [()]
            assert worker.keeps == ('c',)
            # Without them there can still be too little
            with pytest.raises(Unavailable):
                await pool.render(Asked('d', room='more'))
            asked = [p.asked for p in processes]
            # And without any, none is won by trying again
            with pytest.raises(Unavailable):
                await pool.render(Asked('d', room='more'))
            tries = [r for own in asked for r in own if r == Asked(
                'd', room='more')]
            assert len(tries) == 3
    asyncio.run(main())
