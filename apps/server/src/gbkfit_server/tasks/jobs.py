"""
The work that is going on in the projects (see Jobs): the runs and the
preparations of this server, and the runs that others started.
"""

import asyncio
import collections
import contextlib
import dataclasses
from collections.abc import Awaitable, Callable, Generator
from pathlib import Path
from typing import Literal, NamedTuple

import gbkfit.outputs
import gbkfit.project
from gbkfit_server.errors import InUse
from gbkfit_server.workspace.names import run_name
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'Job',
    'Jobs'
]


type _Kind = Literal['run', 'preparation']


class _AtWork(NamedTuple):
    """A run or a preparation that is going on (see Job)."""
    kind: _Kind
    name: str


@dataclasses.dataclass(frozen=True, eq=False)
class Job:
    """
    A run or a preparation that this server does when its turn comes.

    Attributes
    ----------
    kind : {'run', 'preparation'}
    name : str
        The name of the run for people, or the id of the preparation.
    uses : tuple of str
        The absolute paths of the folder that the job writes in and of
        the files that it reads.
    do : Callable
        The function that does the job to its end. It raises no error.
    stop : Callable
        The function that stops the job when the server ends. A job that
        waits is dropped; a job that has begun ends soon after.
    """
    kind: _Kind
    name: str
    uses: tuple[str, ...]
    do: Callable[[], Awaitable[None]]
    stop: Callable[[], Awaitable[None]]


class Jobs:
    """
    The jobs of the server.

    A project, a setup, a run or a file of data can be moved, deleted or
    migrated only while no job uses it (see idle). A new job is added
    under the lock of its project, and so not during such a change (see
    add).

    At the end of the block of this context manager, all jobs are
    stopped, and the block waits until they have ended.

    Another server on the same workspace does not see the jobs of this
    server. It sees only the runs that are running, by their files.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    """

    def __init__(self, workspace: Workspace):
        self._workspace = workspace
        # The asyncio task of each job; None if the job has not begun.
        # Any thread can add a job; all the rest happens in the event
        # loop
        self._tasks: dict[Job, asyncio.Task[None] | None] = {}

    async def __aenter__(self) -> Jobs:
        return self

    async def __aexit__(self, *_: object) -> None:
        # Again and again, because a job can still begin until the last
        # request is answered
        while tasks := {
                job: task for job, task in list(self._tasks.items())
                if task is not None}:
            # The last job first: a job that waits must not get the turn
            # of a job that was stopped before it
            for job in reversed(tasks):
                await job.stop()
            await asyncio.wait(tasks.values())

    def add(self, job: Job) -> None:
        """
        Add a job, before it begins (see begin). From then on, the
        project is not idle. The caller must hold the lock of the
        project (see Workspace.writing), and can be in any thread.
        """
        self._tasks[job] = None

    def begin(self, job: Job, turns: asyncio.Semaphore) -> None:
        """
        Do a job that was added, as soon as the semaphore gives it a
        turn. Turns are given in the order in which jobs begin.
        """
        async def do() -> None:
            async with turns:
                await job.do()

        def end(_: asyncio.Task[None]) -> None:
            self._tasks.pop(job, None)

        self._tasks[job] = task = asyncio.create_task(do())
        task.add_done_callback(end)

    def drop(self, job: Job) -> None:
        """Drop a job that waits for its turn. It is never done."""
        if (task := self._tasks.pop(job, None)) is not None:
            task.cancel()

    @contextlib.contextmanager
    def idle(self, relative: str) -> Generator[None]:
        """
        Make sure that no job or run uses something in the workspace,
        and keep it so in the block.

        Parameters
        ----------
        relative : str
            The path of the project, setup, run or file of data that is
            to be changed, in the workspace.

        Raises
        ------
        InUse
            If a job uses it, or if a run in it is running, whoever
            started the run.
        """
        path = self._workspace.path(relative)
        with self._workspace.locked(path) as project:
            at_work = {
                _AtWork(job.kind, job.name) for job in list(self._tasks)
                if any(Path(own).is_relative_to(path) for own in job.uses)}
            if project is not None:
                at_work |= _running_in(project, path)
            if at_work:
                raise InUse(_message(relative, at_work))
            yield


def _running_in(
        project: gbkfit.project.Project, path: str) -> set[_AtWork]:
    """
    Return the running runs in a path of a project, whoever started
    them. The path is that of the project, of the file of a setup, or of
    the folder of a run.
    """
    piece = project.piece_ref(path)
    setup = piece.name if piece is not None and piece.folder == 'setups' \
        else None
    return {
        _AtWork('run', run_name(run.setup, run.number)) for run in project.runs()
        if (path in (project.path, run.path) or run.setup == setup)
        and _is_running(run.path)}


def _is_running(path: str) -> bool:
    """Return whether the run in a folder is running, by its files."""
    try:
        return gbkfit.outputs.open(path).state == 'running'
    except ValueError:
        # Without a manifest, the run is not running, or it is a job of
        # this server, which idle looks at itself
        return False


def _message(relative: str, at_work: set[_AtWork]) -> str:
    """Return the message of InUse, which names the work going on."""
    counts = collections.Counter(kind for kind, _ in at_work)
    if counts == dict(run=1):
        [(_, name)] = at_work
        return f"{name} is waiting or running: stop it first"
    busy = ' and '.join(
        f"a {kind}" if counts[kind] == 1 else f"{counts[kind]} {kind}s"
        for kind in ('run', 'preparation') if counts[kind])
    them = 'it' if len(at_work) == 1 else 'them'
    return f"'{relative}' has {busy} waiting or running: stop {them} first"
