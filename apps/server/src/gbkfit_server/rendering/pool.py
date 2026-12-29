"""
The renders of the server (see RenderRequest), each in a worker of a
pool (see worker): the server stays free while they work, and a render
can be stopped, its worker ended and another started in its place
(native code cannot be interrupted in a thread). A render that runs
longer than a moment is announced to the clients (see RenderChanged),
with the stage it reaches, so that they can show it and stop it; a quick
one is not, so that quick renders in a row do not crowd them.

A render whose client goes away (e.g. it asked for a newer one) is
cancelled: dropped if it waits; if it runs, its result is dropped, and
it is stopped if it runs for a moment more: a quick one ends by then,
and its worker keeps its models.

The first worker starts with the server, as it takes seconds, so that
the first picture of a page does not wait for it.

A worker keeps the models that it loaded last for the next renders of
them, which are given to it if it is free. It closes them once it has
rendered nothing for a minute, and as a fit starts (see close_models),
which needs the memory. One that renders nothing for longer is ended
(see release): it holds some memory, also of the GPU, as long as it
lives.
"""

import asyncio
import collections
import dataclasses
import datetime
import logging
import time
import uuid
from collections.abc import Callable, Coroutine
from typing import Any, Literal, Protocol, Self

from gbkfit_server.errors import (
    Cancelled,
    Failed,
    ServiceError,
    Unavailable,
)
from gbkfit_server.events import Publisher
from gbkfit_server.model import Model, Time
from gbkfit_server.processes.worker import WorkerEnded, WorkerProcess
from gbkfit_server.shared_work import Gone
from gbkfit_server.workspace.workspace import Workspace

from .request import (
    CloseModels,
    LoadedRenderRequest,
    Rendered,
    RenderRequest,
)


__all__ = [
    'Render',
    'RenderChanged',
    'RenderPool',
    'Renderer'
]


_log = logging.getLogger(__name__)


class Render(Model):
    """A computation that runs longer than a moment."""
    id: str
    order: int
    """Raised as it changes."""
    title: str
    """What it renders, e.g. 'galaxy ngc2403'."""
    stage: str
    """'waiting' for a worker, then those of the render."""
    state: Literal['running', 'complete', 'cancelled', 'failed']
    started: Time
    """When it was asked for."""


class RenderChanged(Model):
    """A render began to run long, reached a stage, or ended."""
    type: Literal['render'] = 'render'
    render: Render


class Renderer(Protocol):
    """
    What renders for the server, in its block: the workers of a pool
    (see RenderPool), which says what its methods do.
    """

    async def __aenter__(self) -> Self: ...

    async def __aexit__(self, *error: object) -> None: ...

    async def render[Result](
            self,
            request: RenderRequest[Result],
            gone: Gone | None = None
    ) -> Result:
        """Render, and return the result."""
        ...

    def running(self) -> tuple[Render, ...]:
        """Return the renders that run long."""
        ...

    def stop(self, id_: str) -> None:
        """Stop a render, unless it has ended."""

    def close_models(self) -> None:
        """Give back the memory of the models that are kept."""

    async def release(self, unused: float) -> None:
        """Release what was not used for a time (s)."""

    def close(self) -> None:
        """Cancel every render, and do no more."""


@dataclasses.dataclass(eq=False)
class _Asked:
    """
    A render that was asked for: its result to come, and as the clients
    know it once it has run longer than the moment (None: they do not;
    see the module), with the worker that does it.
    """
    id: str
    request: RenderRequest[Any]
    result: asyncio.Future[Any]
    stage: str = 'waiting'
    started: Time = dataclasses.field(
        default_factory=lambda: datetime.datetime.now(datetime.UTC))
    known: Render | None = None
    worker: _Worker | None = None

    @property
    def model_key(self) -> str | None:
        """The model that it is of, if that is kept."""
        return self.request.model_key \
            if isinstance(self.request, LoadedRenderRequest) else None

    def fail(self, error: ServiceError) -> None:
        """End it with an error, unless it has ended."""
        if not self.result.done():
            self.result.set_exception(error)

    def state(self) -> Literal['running', 'complete', 'cancelled', 'failed']:
        """Return its state (see Render)."""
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
        Its process.
    keeps : tuple of str
        The keys of the models that it kept as it answered last.
    closes : TimerHandle or None
        What closes these, while it is free.
    is_to_close : bool
        Whether it closes them as its render ends.
    """
    process: WorkerProcess
    keeps: tuple[str, ...] = ()
    closes: asyncio.TimerHandle | None = None
    is_to_close: bool = False


class RenderPool:
    """
    The pool of the workers of the renders of a workspace. As its block
    ends, every render is cancelled, and the workers end.

    Parameters
    ----------
    workspace : Workspace
        The workspace, whose galaxies the workers render.
    events : Publisher
        The events of the server, where long renders are announced.
    driver : Callable, optional
        A function that gives the configuration of the driver of the
        renders, asked at each render (e.g. a preference of the user);
        None for the default (see RenderContext).
    size : int, optional
        The most workers at once (see Limits.renders).
    moment : float, optional
        The seconds after which a render is announced, and after which
        it is stopped when its client goes away (see the module, and
        Limits.quick).
    model_life : float, optional
        The seconds after which a free worker closes the models that it
        keeps (see Limits.model_life).
    """

    def __init__(
            self,
            workspace: Workspace,
            events: Publisher[RenderChanged],
            driver: Callable[[], dict[str, Any] | None] = lambda: None,
            size: int = 2,
            moment: float = 1.0,
            model_life: float = 60.0
    ):
        self._workspace = workspace
        self._events = events
        self._driver = driver
        self._size = size
        self._moment = moment
        self._model_life = model_life
        # The renders asked for, and those of them that wait for a
        # worker, in the order they came
        self._renders: dict[str, _Asked] = {}
        self._waiting: collections.deque[_Asked] = collections.deque()
        # The workers, and the free ones of them, each since when, the
        # one used longest ago first
        self._workers: set[_Worker] = set()
        self._free: dict[_Worker, float] = {}
        # The workers being started, and the renders being done
        self._starts: set[asyncio.Task[None]] = set()
        self._works: set[asyncio.Task[None]] = set()
        # Until its block begins, and once it ends
        self._closed = True

    async def render[Result](
            self,
            request: RenderRequest[Result],
            gone: Gone | None = None
    ) -> Result:
        """
        Render in a worker, and return the result; cancel the render if
        its client goes away (what gone waits for; see the module).

        Raises
        ------
        ServiceError
            The error of the render (e.g. Invalid, of its galaxy), or
            Failed if its worker ended.
        Cancelled
            If the render was cancelled (see stop), or the pool is
            closed.
        """
        if self._closed:
            raise _cancelled(request)
        render = _Asked(
            uuid.uuid4().hex[:12], request,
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
                # What asked for it was, e.g. as the server stops
                self._cancel(render, stop=False)
            del self._renders[render.id]
            if render.known is not None:
                self._announce(render)

    def running(self) -> tuple[Render, ...]:
        """
        Return the renders that have been announced, in the order they
        started.
        """
        return tuple(
            render.known for render in self._renders.values()
            if render.known is not None)

    def stop(self, id_: str) -> None:
        """
        Stop a render, unless it has ended: it is then cancelled, and
        one that waits is dropped.
        """
        if (render := self._renders.get(id_)) is not None:
            self._cancel(render, stop=True)

    def close_models(self) -> None:
        """
        Have the workers close the models that they keep, now or as
        their render ends, and give back their memory.
        """
        for worker in self._workers:
            if worker in self._free:
                self._close_soon(worker)
            else:
                worker.is_to_close = True

    async def release(self, unused: float) -> None:
        """
        End the workers that have rendered nothing for a time (s);
        others start as they are next needed.
        """
        before = time.monotonic() - unused
        old = [worker for worker, since in self._free.items()
               if since <= before]
        for worker in old:
            self._forget(worker)
        await asyncio.gather(*(worker.process.end() for worker in old))

    async def __aenter__(self) -> RenderPool:
        self._closed = False
        # For the first render (see the module)
        self._do(self._starts, self._start())
        return self

    def close(self) -> None:
        """Cancel every render, and do no more."""
        self._closed = True
        for render in list(self._renders.values()):
            self._cancel(render, stop=True)

    async def __aexit__(self, *_: object) -> None:
        self.close()
        for start in self._starts:
            start.cancel()
        await asyncio.gather(*self._starts, return_exceptions=True)
        for worker in self._workers:
            self._keep_models(worker)
        await asyncio.gather(*(
            worker.process.end() for worker in self._workers))
        await asyncio.gather(*self._works)

    def _cancel(self, render: _Asked, stop: bool) -> None:
        """
        Cancel a render (see the module): drop it if it waits; if it
        runs, drop its result, and stop it: at once if stop, or if it
        has run longer than the moment, or else once the moment is over.
        """
        render.fail(_cancelled(render.request))
        if render in self._waiting:
            self._waiting.remove(render)
        elif stop or render.known is not None:
            self._kill_worker(render)
        else:
            asyncio.get_running_loop().call_later(
                self._moment, self._kill_worker, render)

    def _kill_worker(self, render: _Asked) -> None:
        """End the worker of a render, unless this has ended."""
        if render.worker is not None:
            render.worker.process.kill()

    async def _leave(
            self, render: _Asked, gone: Gone
    ) -> None:
        """Cancel a render once its client goes away."""
        await gone()
        self._cancel(render, stop=False)

    def _dispatch(self) -> None:
        """
        Give the renders that wait to the workers that are free. As one
        is given, or if one still waits, another worker starts, if there
        is room and none is free: so the next render finds one ready.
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
        # One that has started is among the workers
        starting = sum(not start.done() for start in self._starts)
        room = len(self._workers) + starting < self._size
        if (given or self._waiting) and not self._free and room \
                and not self._closed:
            self._do(self._starts, self._start())

    def _worker_for(self, render: _Asked) -> _Worker:
        """
        Return the free worker that keeps the model of a render, or else
        the one used longest ago.
        """
        key = render.model_key
        return next(
            (worker for worker in self._free
             if key is not None and key in worker.keeps),
            next(iter(self._free)))

    def _take(self, worker: _Worker) -> float:
        """Take a free worker, and return since when it was free."""
        self._keep_models(worker)
        return self._free.pop(worker)

    def _let(self, worker: _Worker, since: float) -> None:
        """
        Let a worker be free, since a time: if that is not taken back
        in a while, it closes its models.
        """
        self._free[worker] = since
        worker.closes = asyncio.get_running_loop().call_later(
            self._model_life, self._close_soon, worker)

    def _keep_models(self, worker: _Worker) -> None:
        """Do not close the models of a worker that is not free now."""
        if worker.closes is not None:
            worker.closes.cancel()
            worker.closes = None

    def _do(
            self, tasks: set[asyncio.Task[None]],
            work: Coroutine[Any, Any, None]
    ) -> None:
        """
        Do some work in a task, kept in a set until it is done; then a
        worker can be free, or there can be room for another.
        """
        def end(task: asyncio.Task[None]) -> None:
            tasks.discard(task)
            self._dispatch()

        task = asyncio.create_task(work)
        tasks.add(task)
        task.add_done_callback(end)

    async def _work(self, render: _Asked, worker: _Worker) -> None:
        """Do a render in its worker, which is free again after it."""
        try:
            result = await self._rendered(render, worker)
        except WorkerEnded as e:
            self._forget(worker)
            render.fail(Failed(
                f"the worker of the render of {render.request.title} "
                f"ended:\n{e}"))
        except ServiceError as e:
            render.fail(e)
        else:
            if not render.result.done():
                render.result.set_result(result)
        render.worker = None
        if worker in self._workers:
            self._let(worker, time.monotonic())
            if worker.is_to_close:
                self._close_soon(worker)

    async def _rendered(self, render: _Asked, worker: _Worker) -> Any:
        """
        Return the result of a render in its worker. If the machine has
        no memory left for it, it is tried again without the models that
        the workers keep.
        """
        def reach(stage: str) -> None:
            self._reach(render, stage)
        try:
            return await self._ask(worker, render.request, reach)
        except Unavailable:
            others = [other for other in self._free if other.keeps]
            if not worker.keeps and not others:
                raise
        await asyncio.gather(
            self._ask(worker, CloseModels()),
            *(self._close(other) for other in others))
        return await self._ask(worker, render.request, reach)

    async def _ask(
            self, worker: _Worker, request: RenderRequest[Any],
            tell: Callable[[str], None] | None = None
    ) -> Any:
        """
        Return what a worker answers, telling the stages it reaches, and
        note what it keeps.
        """
        rendered: Rendered[Any] = await worker.process.ask(
            (request, self._driver()), tell or (lambda _: None))
        worker.keeps = rendered.keeps
        return rendered.result

    def _close_soon(self, worker: _Worker) -> None:
        """Have a free worker close the models that it keeps."""
        self._do(self._works, self._close(worker))

    async def _close(self, worker: _Worker) -> None:
        """
        Close the models of a free worker, which is then as free as
        before.
        """
        if worker not in self._free:
            return
        since = self._take(worker)
        worker.is_to_close = False
        try:
            await self._ask(worker, CloseModels())
        except (WorkerEnded, ServiceError):
            self._forget(worker)
            worker.process.kill()
        else:
            self._free[worker] = since

    def _reach(self, render: _Asked, stage: str) -> None:
        """Note the stage that a render reaches, and announce it."""
        render.stage = stage
        if render.known is not None:
            self._announce(render)

    async def _start(self) -> None:
        """
        Start a worker, which is free once it is ready. If it cannot,
        the render that waits longest fails; without one, it is logged.
        """
        try:
            process = await WorkerProcess.start(
                'gbkfit_server.rendering.worker', self._workspace.root,
                cwd=self._workspace.root)
        except (OSError, WorkerEnded) as e:
            error = Failed(f"a worker of the renders could not start:\n{e}")
            if self._waiting:
                self._waiting.popleft().fail(error)
            else:
                _log.warning("%s", error)
        else:
            worker = _Worker(process)
            self._workers.add(worker)
            # Before those that keep the models of others
            self._free = {worker: time.monotonic(), **self._free}

    def _forget(self, worker: _Worker) -> None:
        """Leave out a worker that has ended, or will."""
        self._keep_models(worker)
        self._workers.discard(worker)
        self._free.pop(worker, None)

    async def _announce_later(self, render: _Asked) -> None:
        """Announce a render once it has run longer than the moment."""
        await asyncio.sleep(self._moment)
        if not render.result.done():
            self._announce(render)

    def _announce(self, render: _Asked) -> None:
        """Tell the clients of a render, as it is now."""
        render.known = Render(
            id=render.id, order=self._events.count(),
            title=render.request.title, stage=render.stage,
            state=render.state(), started=render.started)
        self._events.publish(RenderChanged(render=render.known))


def _cancelled(request: RenderRequest[Any]) -> Cancelled:
    """Return the error of a render that is cancelled."""
    return Cancelled(f"the render of {request.title} was cancelled")
