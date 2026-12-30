"""
The pool chooses the worker for a render by the model that the worker
has loaded, and tells the workers when to close their models (see
RenderPool). The processes of the workers are replaced.
"""

import asyncio
import dataclasses

import pytest

from gbkfit_server.errors import Unavailable
from gbkfit_server.events import Events
from gbkfit_server.limits import ServerLimits
from gbkfit_server.rendering.pool import RenderPool
from gbkfit_server.rendering.task import CLOSE_MODELS, Rendered

from waiting import until


@dataclasses.dataclass
class Asked:
    """
    A render with a loaded model if it has a key.

    Attributes
    ----------
    model_key
        The key of the model.
    may_end
        The render ends when this event is set. None ends it at once.
    room
        The memory that the render needs: 'some', 'all' if every loaded
        model must be closed first, or 'more' than there is.
    """
    model_key: str | None = None
    may_end: asyncio.Event | None = None
    room: str = 'some'
    title = 'asked'


class Process:
    """
    The process of a worker. Its answer to a render is the process
    itself.
    """

    def __init__(self, processes):
        self._processes = processes
        self.keeps = ()
        self.asked = []
        self.has_ended = False
        processes.append(self)

    async def ask(self, message, tell):
        task, _ = message
        self.asked.append(task)
        if task is CLOSE_MODELS:
            self.keeps = ()
            return Rendered(None, ())
        if task.room == 'more' or task.room == 'all' and any(
                process.keeps for process in self._processes):
            raise Unavailable("no memory left")
        if task.may_end is not None:
            await task.may_end.wait()
        if task.model_key is not None:
            self.keeps = (*self.keeps, task.model_key)
        return Rendered(self, self.keeps)

    def kill(self):
        self.has_ended = True

    async def end(self):
        self.kill()


@pytest.fixture
def processes():
    """
    The processes of the workers, in the order in which they started.
    """
    return []


@pytest.fixture
def start(processes):
    """A function that starts a worker."""
    async def start():
        return Process(processes)
    return start


@pytest.fixture
def pool(start):
    """A pool of two workers that keep their models for a long time."""
    return RenderPool(start, Events())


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
            # A render with another model or without one goes to the
            # worker that has waited longest
            second = await pool.render(Asked('b'))
            assert second is not first
            for key, worker in (
                    ('a', first), ('a', first), ('b', second), ('a', first),
                    (None, second), ('b', second), ('c', first)):
                assert await pool.render(Asked(key)) is worker
            # A busy worker gets no second render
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
            # A busy worker closes its models after its render
            may_end.set()
            worker = await busy
            await until(lambda: worker.keeps == ())
            assert worker.asked[-1] is CLOSE_MODELS
            # The next render loads its model again
            assert await pool.render(Asked('c')) in (worker, free)
            await asyncio.sleep(0.01)
            assert ('c',) in (worker.keeps, free.keeps)
    asyncio.run(main())


def test_the_models_are_closed_once_nobody_asks_for_them(start):
    async def main():
        async with RenderPool(
                start, Events(), limits=ServerLimits(
                    renders=1, model_life_seconds=0.1)) as pool:
            for _ in range(6):
                worker = await pool.render(Asked('a'))
                await asyncio.sleep(0.03)
                assert worker.keeps
            await until(lambda: worker.keeps == ())
            # The worker can still render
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
            # The memory can be too small even without the loaded models
            with pytest.raises(Unavailable):
                await pool.render(Asked('d', room='more'))
            asked = [p.asked for p in processes]
            # If no model is loaded, a second attempt would not help, so
            # there is none
            with pytest.raises(Unavailable):
                await pool.render(Asked('d', room='more'))
            tries = [r for own in asked for r in own if r == Asked(
                'd', room='more')]
            assert len(tries) == 3
    asyncio.run(main())
