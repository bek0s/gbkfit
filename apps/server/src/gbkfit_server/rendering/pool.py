"""
The renders of the server (see RenderRequest), each in a worker of a
pool (see worker): the server stays free while they work, and a render
can be stopped, its worker ended and another started in its place
(native code cannot be interrupted in a thread). A render that runs
longer than a moment is announced to the pages (events 'render'), with
the stage it reaches, so that they can show it and cancel it; a quick
one is not, so that quick renders in a row do not crowd the pages.

A render whose client goes away (e.g. it asked for a newer one) is
cancelled: dropped if it waits; if it runs, its result is dropped once
it comes, but a render that has run longer than the moment is stopped.

A worker that renders nothing for a while is ended (see release): it
holds memory, also of the GPU, as long as it lives.
"""

import asyncio
import collections
import dataclasses
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, Protocol, Self

from pydantic import BaseModel

from gbkfit_server.errors import Cancelled, Failed, NotFound, ServiceError
from gbkfit_server.events import Events
from gbkfit_server.processes.worker import WorkerEnded, WorkerProcess
from gbkfit_server.workspace.workspace import Workspace

from .request import RenderRequest


__all__ = [
    'Render',
    'RenderInfo',
    'RenderPool',
    'Renderer'
]


_log = logging.getLogger(__name__)


class RenderInfo(BaseModel):
    """
    A render that runs long (see RenderPool): its id, what it renders
    (e.g. "galaxy ngc2403"), its kind ('galaxy', 'cube' or 'observed'),
    the stage it has reached (e.g. 'evaluating') and the seconds since
    it started.
    """
    id: str
    what: str
    kind: str
    stage: str
    elapsed: float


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
            gone: Callable[[], Awaitable[None]] | None = None
    ) -> Result:
        """Render, and return the result."""
        ...

    def running(self) -> list[dict[str, Any]]:
        """Return the renders that run long."""
        ...

    def cancel(self, id_: str) -> None:
        """Cancel a render."""

    async def release(self, unused: float) -> None:
        """Release what was not used for a time (s)."""


@dataclasses.dataclass(eq=False)
class Render:
    """
    A render: its id, what was asked, its result to come, the stage it
    has reached ('waiting' for a worker, then those of the render), when
    it started (time.monotonic), whether it has been announced (see the
    module), and the worker that does it.
    """
    id: str
    request: RenderRequest[Any]
    result: asyncio.Future[Any]
    stage: str = 'waiting'
    started: float = dataclasses.field(default_factory=time.monotonic)
    announced: bool = False
    worker: WorkerProcess | None = None

    def elapsed(self) -> float:
        """Return the seconds since it started."""
        return time.monotonic() - self.started

    def fail(self, error: ServiceError) -> None:
        """End it with an error, unless it has ended."""
        if not self.result.done():
            self.result.set_exception(error)

    def state(self) -> str:
        """
        Return its state: 'running', or once it has ended, 'done',
        'cancelled' or 'failed'.
        """
        if not self.result.done():
            return 'running'
        if self.result.cancelled():
            return 'cancelled'
        error = self.result.exception()
        if error is None:
            return 'done'
        return 'cancelled' if isinstance(error, Cancelled) else 'failed'

    def info(self) -> dict[str, Any]:
        """
        Return it for the pages: its id, what it renders, its kind, its
        stage and the seconds since it started.
        """
        return dict(
            id=self.id, what=self.request.title, kind=self.request.kind,
            stage=self.stage, elapsed=round(self.elapsed(), 1))


class RenderPool:
    """
    The pool of the workers of the renders of a workspace. As its block
    ends, every render is cancelled, and the workers end.

    Parameters
    ----------
    workspace : Workspace
        The workspace, whose galaxies the workers render.
    events : Events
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
    """

    def __init__(
            self,
            workspace: Workspace,
            events: Events,
            driver: Callable[[], dict[str, Any] | None] = lambda: None,
            size: int = 2,
            moment: float = 1.0
    ):
        self._workspace = workspace
        self._events = events
        self._driver = driver
        self._size = size
        self._moment = moment
        # The renders asked for, and those of them that wait for a
        # worker, in the order they came
        self._renders: dict[str, Render] = {}
        self._waiting: collections.deque[Render] = collections.deque()
        # The workers, and the free ones of them, each since when, the
        # one used longest ago first
        self._workers: set[WorkerProcess] = set()
        self._free: dict[WorkerProcess, float] = {}
        # The workers being started, and the renders being done
        self._starts: set[asyncio.Task[None]] = set()
        self._works: set[asyncio.Task[None]] = set()
        # Until its block begins, and once it ends
        self._closed = True

    async def render[Result](
            self,
            request: RenderRequest[Result],
            gone: Callable[[], Awaitable[None]] | None = None
    ) -> Result:
        """
        Render in a worker, and return the result; cancel the render if
        its client goes away (what gone waits for; see the module).

        Raises
        ------
        Invalid, NotFound, Failed
            The errors of the render (e.g. an invalid galaxy), or Failed
            if its worker ended.
        Cancelled
            If the render was cancelled (see cancel).
        """
        render = Render(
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
            if render.announced:
                self._publish(render)

    def running(self) -> list[dict[str, Any]]:
        """
        Return the renders that have been announced (see Render.info),
        in the order they started.
        """
        return [r.info() for r in self._renders.values() if r.announced]

    def cancel(self, id_: str) -> None:
        """
        Cancel a render: drop it if it waits, and stop it if it runs.

        Raises
        ------
        NotFound
            If no render of the id waits or runs.
        """
        if id_ not in self._renders:
            raise NotFound(f"no render '{id_}'")
        self._cancel(self._renders[id_], stop=True)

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
        await asyncio.gather(*(worker.end() for worker in old))

    async def __aenter__(self) -> RenderPool:
        self._closed = False
        return self

    async def __aexit__(self, *_: object) -> None:
        self._closed = True
        for render in list(self._renders.values()):
            self._cancel(render, stop=True)
        for start in self._starts:
            start.cancel()
        await asyncio.gather(*self._starts, return_exceptions=True)
        await asyncio.gather(*(worker.end() for worker in self._workers))
        await asyncio.gather(*self._works)

    def _cancel(self, render: Render, stop: bool) -> None:
        """
        Cancel a render (see the module): drop it if it waits; if it
        runs, drop its result, and stop it if stop, or if it has run
        longer than the moment.
        """
        render.fail(Cancelled(
            f"the render of {render.request.title} was cancelled"))
        if render in self._waiting:
            self._waiting.remove(render)
        elif render.worker is not None \
                and (stop or render.elapsed() > self._moment):
            render.worker.kill()

    async def _leave(
            self, render: Render, gone: Callable[[], Awaitable[None]]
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
        given = False
        while self._waiting and self._free:
            worker = next(iter(self._free))
            if worker.has_ended:
                self._forget(worker)
                continue
            del self._free[worker]
            render = self._waiting.popleft()
            render.worker, render.stage = worker, 'starting'
            self._do(self._works, self._work(render, worker))
            given = True
        room = len(self._workers) + len(self._starts) < self._size
        if (given or self._waiting) and not self._free and room \
                and not self._closed:
            self._do(self._starts, self._start())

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

    async def _work(self, render: Render, worker: WorkerProcess) -> None:
        """Do a render in its worker, which is free again after it."""
        try:
            result = await worker.ask(
                (render.request, self._driver()),
                lambda stage: self._reach(render, stage))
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
            self._free[worker] = time.monotonic()

    def _reach(self, render: Render, stage: str) -> None:
        """Note the stage that a render reaches, and announce it."""
        render.stage = stage
        if render.announced:
            self._publish(render)

    async def _start(self) -> None:
        """
        Start a worker, which is free once it is ready. If it cannot,
        the render that waits longest fails; without one, it is logged.
        """
        try:
            worker = await WorkerProcess.start(
                'gbkfit_server.rendering.worker', self._workspace.root,
                cwd=self._workspace.root)
        except (OSError, WorkerEnded) as e:
            error = Failed(f"a worker of the renders could not start:\n{e}")
            if self._waiting:
                self._waiting.popleft().fail(error)
            else:
                _log.warning("%s", error)
        else:
            self._workers.add(worker)
            self._free[worker] = time.monotonic()

    def _forget(self, worker: WorkerProcess) -> None:
        """Leave out a worker that has ended, or will."""
        self._workers.discard(worker)
        self._free.pop(worker, None)

    async def _announce_later(self, render: Render) -> None:
        """Announce a render once it has run longer than the moment."""
        await asyncio.sleep(self._moment)
        if not render.result.done():
            render.announced = True
            self._publish(render)

    def _publish(self, render: Render) -> None:
        """Tell the pages of a render, as it is now."""
        self._events.publish(
            'render', render.info() | dict(state=render.state()))
