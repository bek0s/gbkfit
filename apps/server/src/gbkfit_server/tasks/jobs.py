"""
What is at work in the projects (see Jobs): the runs and the
preparations of data that this server does, and the runs that others
started.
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
    """What is at work: its kind and its name (see Job)."""
    kind: _Kind
    name: str


@dataclasses.dataclass(frozen=True, eq=False)
class Job:
    """
    A run or a preparation that this server does in its turn.

    Attributes
    ----------
    kind : {'run', 'preparation'}
    name : str
        What tells it from others of its kind, for people.
    uses : tuple of str
        The folder that it writes in, and the files that it needs
        (absolute).
    do : Callable
        What does it, to its end, whatever happens.
    stop : Callable
        What stops it as the server ends: it is dropped, or it ends
        soon.
    """
    kind: _Kind
    name: str
    uses: tuple[str, ...]
    do: Callable[[], Awaitable[None]]
    stop: Callable[[], Awaitable[None]]


class Jobs:
    """
    What is at work in the projects of a workspace. A project, a setup,
    a run or a file of data is changed as a whole (moved, deleted or
    migrated) only while nothing is at work there (see idle), and a job
    of it starts only while nothing changes it (see add). As the block
    of this ends, the jobs are stopped, and it waits for their end.
    Another server on the same folder sees of these the runs that are
    going, and not what waits or is prepared.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    """

    def __init__(self, workspace: Workspace):
        self._workspace = workspace
        # Each with its task (None: it has not begun), from the threads
        # that add them, and the event loop, which does the rest
        self._tasks: dict[Job, asyncio.Task[None] | None] = {}

    async def __aenter__(self) -> Jobs:
        return self

    async def __aexit__(self, *_: object) -> None:
        # Another can begin until the last request is answered
        while tasks := {
                job: task for job, task in list(self._tasks.items())
                if task is not None}:
            # Those that wait first: they do not get the turns of others
            for job in reversed(tasks):
                await job.stop()
            await asyncio.wait(tasks.values())

    def add(self, job: Job) -> None:
        """
        Add a job, which is to begin next (see begin). Any thread that
        writes in its project adds it (see Workspace.writing): from then
        on the project is not idle.
        """
        self._tasks[job] = None

    def begin(self, job: Job, turns: asyncio.Semaphore) -> None:
        """
        Do a job that was added, once there is a turn for it: as soon as
        those that wait for one before it have theirs.
        """
        async def do() -> None:
            async with turns:
                await job.do()

        def end(_: asyncio.Task[None]) -> None:
            self._tasks.pop(job, None)

        self._tasks[job] = task = asyncio.create_task(do())
        task.add_done_callback(end)

    def drop(self, job: Job) -> None:
        """Drop a job that waits for its turn: it is never done."""
        if (task := self._tasks.pop(job, None)) is not None:
            task.cancel()

    @contextlib.contextmanager
    def idle(self, relative: str) -> Generator[None]:
        """
        In the block, change a project, a setup with its runs, a run or
        a file of data, by its path in the workspace: nothing is at work
        there, nor starts meanwhile.

        Raises
        ------
        InUse
            If something is, whoever started it: it waits or is running.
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
    Return the runs that say that they are running, whoever started
    them: of a project, of a setup (its file), or the one of a folder.
    """
    piece = project.piece_ref(path)
    setup = piece.name if piece is not None and piece.folder == 'setups' \
        else None
    return {
        _AtWork('run', run_name(run.setup, run.number)) for run in project.runs()
        if (path in (project.path, run.path) or run.setup == setup)
        and _is_running(run.path)}


def _is_running(path: str) -> bool:
    """Return whether the run in a folder says that it is running."""
    try:
        return gbkfit.outputs.open(path).state == 'running'
    except ValueError:
        # Without a manifest: it is one of the jobs, or it has ended
        return False


def _message(relative: str, at_work: set[_AtWork]) -> str:
    """Return what is at work somewhere, for people."""
    counts = collections.Counter(kind for kind, _ in at_work)
    if counts == dict(run=1):
        [(_, name)] = at_work
        return f"{name} is waiting or running: stop it first"
    busy = ' and '.join(
        f"a {kind}" if counts[kind] == 1 else f"{counts[kind]} {kind}s"
        for kind in ('run', 'preparation') if counts[kind])
    them = 'it' if len(at_work) == 1 else 'them'
    return f"'{relative}' has {busy} waiting or running: stop {them} first"
