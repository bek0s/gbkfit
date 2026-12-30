"""
The pool of workers that do the renders of the server (see RenderTask
and worker).

A render is stopped by ending the process of its worker, because native
code cannot be interrupted. Another worker then starts in its place.

A render that takes longer than a quick one (see ServerLimits) is
announced to the clients (see RenderChanged), with the stage that it
reaches. The clients can show and stop it. Quick renders are not
announced, because a client can ask for many of them in a row.

A render is cancelled when its client goes away, e.g. because the client
asked for a newer one. If the render waits, it is dropped. If it runs,
its result is dropped. The worker is ended only if the render is not
over after the time of a quick render, because a worker that is ended
loses the models that it keeps.

A worker takes seconds to start. The first one starts with the server,
so that the first picture of a page does not wait for it.

A worker keeps the models that it loaded last, and gets the next renders
of these models if it is free. It closes the models when it has rendered
nothing for a minute, and when a fit starts (see close_models), because
the fit needs the memory. A worker that has rendered nothing for longer
is ended (see release), because its process holds memory, also on the
GPU.
"""

import asyncio
import collections
import dataclasses
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, Literal, Protocol, Self

from gbkfit_server.errors import (
    Cancelled,
    Failed,
    ServiceError,
    Unavailable,
)
from gbkfit_server.events import Publisher
from gbkfit_server.limits import ServerLimits
from gbkfit_server.model import DeviceDriver, Model, Time, now
from gbkfit_server.processes.worker import WorkerEnded, WorkerProcess
from gbkfit_server.shared_work import Gone

from .task import CLOSE_MODELS, Rendered, RenderTask


__all__ = [
    'Render',
    'RenderChanged',
    'RenderPool',
    'Renderer'
]


_log = logging.getLogger(__name__)


class Render(Model):
    """A render that takes longer than a quick one."""
    id: str
    order: int
    """A number that grows each time the render changes."""
    title: str
    """The subject of the render, e.g. 'galaxy ngc2403'."""
    stage: str
    """
    'waiting' while the render waits for a worker, then the stage that
    the render has reached.
    """
    state: Literal['running', 'complete', 'cancelled', 'failed']
    started: Time
    """The time at which the render was asked for."""


class RenderChanged(Model):
    """A render is not quick, reached a stage, or ended."""
    type: Literal['render'] = 'render'
    render: Render


class Renderer(Protocol):
    """
    An object that does the renders of the server, while the block of
    this context manager runs. See RenderPool for the methods.
    """

    async def __aenter__(self) -> Self: ...

    async def __aexit__(self, *error: object) -> None: ...

    async def render[Result](
            self,
            task: RenderTask[Result],
            gone: Gone | None = None
    ) -> Result:
        """Do a render, and return the result."""
        ...

    def running(self) -> tuple[Render, ...]:
        """Return the renders that have been announced."""
        ...

    def stop(self, render_id: str) -> None:
        """Stop a render."""

    def close_models(self) -> None:
        """Close the models that are kept, to free their memory."""

    async def release(self, unused: float) -> None:
        """Release the memory that was not used for a time (s)."""

    def close(self) -> None:
        """Cancel all renders, and refuse new ones."""


@dataclasses.dataclass(eq=False)
class _Asked:
    """
    A render that was asked for.

    Attributes
    ----------
    id : str
        The id of the render.
    task : RenderTask
        The task that renders.
    result : Future
        The result, once the render has ended.
    stage : str
        The stage that the render has reached (see Render).
    started : Time
        The time at which the render was asked for.
    known : Render or None
        The render as it was announced last. None if it was not
        announced.
    worker : _Worker or None
        The worker that does the render. None if the render waits, or
        has ended.
    """
    id: str
    task: RenderTask[Any]
    result: asyncio.Future[Any]
    stage: str = 'waiting'
    started: Time = dataclasses.field(default_factory=now)
    known: Render | None = None
    worker: _Worker | None = None

    def fail(self, error: ServiceError) -> None:
        """End the render with an error, unless it has ended."""
        if not self.result.done():
            self.result.set_exception(error)

    def state(self) -> Literal['running', 'complete', 'cancelled', 'failed']:
        """Return the state of the render (see Render)."""
        if not self.result.done():
            return 'running'
        if self.result.cancelled():
            return 'cancelled'
        error = self.result.exception()
        if error is None:
            return 'complete'
        return 'cancelled' if isinstance(error, Cancelled) else 'failed'


@dataclasses.dataclass(eq=False)
class _Worker:
    """
    A worker of the pool.

    Attributes
    ----------
    process : WorkerProcess
        The process of the worker.
    keeps : tuple of str
        The keys of the models that the worker kept at its last answer.
    closes : TimerHandle or None
        The timer that closes these models. None if the worker is not
        free.
    is_to_close : bool
        Whether the models are closed when the render ends that the
        worker does.
    """
    process: WorkerProcess
    keeps: tuple[str, ...] = ()
    closes: asyncio.TimerHandle | None = None
    is_to_close: bool = False


class RenderPool:
    """
    The pool of workers that do the renders. At the end of the block of
    this context manager, all renders are cancelled and all workers are
    ended.

    Parameters
    ----------
    start_worker : Callable
        A function that starts a worker, and returns it when it is ready
        for renders (see worker.start_worker).
    events : Publisher
        Where the renders are announced (see RenderChanged).
    driver : Callable, optional
        A function that returns the driver of the renders, e.g. from the
        preferences of the user. It is called for each render. If it
        returns None, the default driver is used (see RenderContext).
    limits : ServerLimits, optional
        How many workers there are, how long a quick render takes, and
        how long a free worker keeps its models.
    """

    def __init__(
            self,
            start_worker: Callable[[], Awaitable[WorkerProcess]],
            events: Publisher[RenderChanged],
            driver: Callable[[], DeviceDriver | None] = lambda: None,
            limits: ServerLimits = ServerLimits()
    ):
        self._start_worker = start_worker
        self._events = events
        self._driver = driver
        self._limits = limits
        # All renders that have not ended, and the ones that wait for a
        # worker, in the order in which they were asked for
        self._renders: dict[str, _Asked] = {}
        self._waiting: collections.deque[_Asked] = collections.deque()
        # All workers, and the free ones, each with the time since when
        # it is free. The worker that was used longest ago is the first.
        self._workers: set[_Worker] = set()
        self._free: dict[_Worker, float] = {}
        # The tasks that start workers, and the tasks that use them
        self._starts: set[asyncio.Task[None]] = set()
        self._works: set[asyncio.Task[None]] = set()
        # The pool is closed before its block begins and after it ends
        self._closed = True

    async def render[Result](
            self,
            task: RenderTask[Result],
            gone: Gone | None = None
    ) -> Result:
        """
        Do a render in a worker, and return the result.

        Parameters
        ----------
        task : RenderTask
            The task that renders.
        gone : Callable, optional
            A function that waits until the client goes away. The render
            is then cancelled (see the module).

        Raises
        ------
        ServiceError
            The error of the render, e.g. Invalid if the galaxy has an
            error, or Failed if the worker ended.
        Cancelled
            If the render was cancelled (see stop), or if the pool is
            closed.
        """
        if self._closed:
            raise _cancelled(task)
        render = _Asked(
            uuid.uuid4().hex[:12], task,
            asyncio.get_running_loop().create_future())
        self._renders[render.id] = render
        self._waiting.append(render)
        self._dispatch()
        watches = [asyncio.create_task(self._announce_later(render))]
        if gone is not None:
            watches.append(asyncio.create_task(self._leave(render, gone)))
        try:
            return await render.result
        finally:
            for watch in watches:
                watch.cancel()
            if render.result.cancelled():
                # The call of this method was cancelled, e.g. because
                # the server stops
                self._cancel(render, stop=False)
            del self._renders[render.id]
            if render.known is not None:
                self._announce(render)

    def running(self) -> tuple[Render, ...]:
        """
        Return the renders that have been announced and have not ended,
        in the order in which they were asked for.
        """
        return tuple(
            render.known for render in self._renders.values()
            if render.known is not None)

    def stop(self, render_id: str) -> None:
        """Cancel a render, and end its worker if the render runs."""
        if (render := self._renders.get(render_id)) is not None:
            self._cancel(render, stop=True)

    def close_models(self) -> None:
        """
        Make the workers close the models that they keep, to free their
        memory. A worker that renders does so when its render ends.
        """
        for worker in self._workers:
            if worker in self._free:
                self._close_soon(worker)
            else:
                worker.is_to_close = True

    async def release(self, unused: float) -> None:
        """
        End the workers that have rendered nothing for a time (s). New
        workers start when they are needed.
        """
        before = time.monotonic() - unused
        old = [worker for worker, since in self._free.items()
               if since <= before]
        for worker in old:
            self._forget(worker)
        await asyncio.gather(*(worker.process.end() for worker in old))

    async def __aenter__(self) -> RenderPool:
        self._closed = False
        # The first render does not have to wait then (see the module)
        self._do(self._starts, self._start())
        return self

    def close(self) -> None:
        """Cancel all renders, and refuse new ones."""
        self._closed = True
        for render in list(self._renders.values()):
            self._cancel(render, stop=True)

    async def __aexit__(self, *_: object) -> None:
        self.close()
        for start in self._starts:
            start.cancel()
        await asyncio.gather(*self._starts, return_exceptions=True)
        for worker in self._workers:
            self._cancel_closing(worker)
        await asyncio.gather(*(
            worker.process.end() for worker in self._workers))
        await asyncio.gather(*self._works)

    def _cancel(self, render: _Asked, stop: bool) -> None:
        """
        Cancel a render (see the module). If the render runs, its worker
        is ended: at once if stop is true or if the render was
        announced, and otherwise only if the render still runs after the
        time of a quick one.
        """
        render.fail(_cancelled(render.task))
        if render in self._waiting:
            self._waiting.remove(render)
        elif stop or render.known is not None:
            self._kill_worker(render)
        else:
            asyncio.get_running_loop().call_later(
                self._limits.quick_seconds, self._kill_worker, render)

    def _kill_worker(self, render: _Asked) -> None:
        """End the worker of a render, unless the render has ended."""
        if render.worker is not None:
            render.worker.process.kill()

    async def _leave(
            self, render: _Asked, gone: Gone
    ) -> None:
        """Wait until the client goes away, and cancel its render."""
        await gone()
        self._cancel(render, stop=False)

    def _dispatch(self) -> None:
        """
        Give the renders that wait to the free workers.

        If no worker is free after that, start another one, up to the
        limit, so that the next render finds a free worker. No worker is
        started if no render was given out and none waits.
        """
        for worker in [w for w in self._free if w.process.has_ended]:
            self._forget(worker)
        given = False
        while self._waiting and self._free:
            render = self._waiting.popleft()
            worker = self._worker_for(render)
            self._take(worker)
            render.worker, render.stage = worker, 'starting'
            self._do(self._works, self._work(render, worker))
            given = True
        # A worker that has started is in self._workers already
        starting = sum(not start.done() for start in self._starts)
        room = len(self._workers) + starting < self._limits.renders
        if (given or self._waiting) and not self._free and room \
                and not self._closed:
            self._do(self._starts, self._start())

    def _worker_for(self, render: _Asked) -> _Worker:
        """
        Return the free worker that keeps the model of a render. If
        there is none, return the free worker that was used longest ago.
        """
        key = render.task.model_key
        return next(
            (worker for worker in self._free
             if key is not None and key in worker.keeps),
            next(iter(self._free)))

    def _take(self, worker: _Worker) -> float:
        """Take a free worker, and return the time since it was free."""
        self._cancel_closing(worker)
        return self._free.pop(worker)

    def _set_free(self, worker: _Worker, since: float) -> None:
        """
        Make a worker free, since the given time. If it stays free, its
        models are closed later (see ServerLimits).
        """
        self._free[worker] = since
        worker.closes = asyncio.get_running_loop().call_later(
            self._limits.model_life_seconds, self._close_soon, worker)

    def _cancel_closing(self, worker: _Worker) -> None:
        """Stop the timer that closes the models of a worker."""
        if worker.closes is not None:
            worker.closes.cancel()
            worker.closes = None

    def _do(
            self, tasks: set[asyncio.Task[None]],
            work: Coroutine[Any, Any, None]
    ) -> None:
        """
        Do some work in an asyncio task, which is in the set `tasks`
        until it is done. The renders that wait are then given out
        again, because a worker can be free now, or can be started.
        """
        def end(task: asyncio.Task[None]) -> None:
            tasks.discard(task)
            self._dispatch()

        task = asyncio.create_task(work)
        tasks.add(task)
        task.add_done_callback(end)

    async def _work(self, render: _Asked, worker: _Worker) -> None:
        """Do a render in a worker, and make the worker free again."""
        try:
            result = await self._rendered(render, worker)
        except WorkerEnded as e:
            self._forget(worker)
            render.fail(Failed(
                f"the worker of the render of {render.task.title} "
                f"ended:\n{e}"))
        except ServiceError as e:
            render.fail(e)
        else:
            if not render.result.done():
                render.result.set_result(result)
        render.worker = None
        if worker in self._workers:
            self._set_free(worker, time.monotonic())
            if worker.is_to_close:
                self._close_soon(worker)

    async def _rendered(self, render: _Asked, worker: _Worker) -> Any:
        """
        Do a render in a worker, and return the result. If the machine
        has not enough memory, the free workers and this one close the
        models that they keep, and the render is tried once more.
        """
        def reach(stage: str) -> None:
            self._reach(render, stage)
        try:
            return await self._ask(worker, render.task, reach)
        except Unavailable:
            others = [other for other in self._free if other.keeps]
            if not worker.keeps and not others:
                raise
        await asyncio.gather(
            self._ask(worker, CLOSE_MODELS),
            *(self._close(other) for other in others))
        return await self._ask(worker, render.task, reach)

    async def _ask(
            self, worker: _Worker, task: RenderTask[Any],
            tell: Callable[[str], None] | None = None
    ) -> Any:
        """
        Send a task to a worker, and return the result. The function
        tell is called with each stage that the task reaches. The keys
        of the models that the worker keeps are noted.
        """
        rendered: Rendered[Any] = await worker.process.ask(
            (task, self._driver()), tell or (lambda _: None))
        worker.keeps = rendered.keeps
        return rendered.result

    def _close_soon(self, worker: _Worker) -> None:
        """Close the models of a free worker, in a task."""
        self._do(self._works, self._close(worker))

    async def _close(self, worker: _Worker) -> None:
        """
        Close the models of a free worker. This does not count as use:
        the time since when the worker is free stays the same.
        """
        if worker not in self._free:
            return
        since = self._take(worker)
        worker.is_to_close = False
        try:
            await self._ask(worker, CLOSE_MODELS)
        except (WorkerEnded, ServiceError):
            self._forget(worker)
            worker.process.kill()
        else:
            self._free[worker] = since

    def _reach(self, render: _Asked, stage: str) -> None:
        """Note the stage that a render has reached, and announce it."""
        render.stage = stage
        if render.known is not None:
            self._announce(render)

    async def _start(self) -> None:
        """
        Start a worker, and make it free. If the worker cannot start,
        the render that waits longest fails with the error. If no render
        waits, the error is logged.
        """
        try:
            process = await self._start_worker()
        except (OSError, WorkerEnded) as e:
            error = Failed(f"a worker of the renders could not start:\n{e}")
            if self._waiting:
                self._waiting.popleft().fail(error)
            else:
                _log.warning("%s", error)
        else:
            worker = _Worker(process)
            self._workers.add(worker)
            # The first one, so that it is taken before the workers that
            # keep models
            self._free = {worker: time.monotonic(), **self._free}

    def _forget(self, worker: _Worker) -> None:
        """Remove a worker that has ended, or is about to end."""
        self._cancel_closing(worker)
        self._workers.discard(worker)
        self._free.pop(worker, None)

    async def _announce_later(self, render: _Asked) -> None:
        """Announce a render if it is not over after a quick one."""
        await asyncio.sleep(self._limits.quick_seconds)
        if not render.result.done():
            self._announce(render)

    def _announce(self, render: _Asked) -> None:
        """Publish an event with the present state of a render."""
        render.known = Render(
            id=render.id, order=self._events.count(),
            title=render.task.title, stage=render.stage,
            state=render.state(), started=render.started)
        self._events.publish(RenderChanged(render=render.known))


def _cancelled(task: RenderTask[Any]) -> Cancelled:
    """Return the error of a render that was cancelled."""
    return Cancelled(f"the render of {task.title} was cancelled")
