"""
The preparations of files of data for the projects (see
gbkfit.tasks.prep), each in a process, one at a time: they are short,
and do not wait for the fits, which run for hours.
"""

import asyncio
import dataclasses
import datetime
import logging
import os
import shutil
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import gbkfit.tasks
import gbkfit.tasks.prep
from gbkfit.config import (
    ConfigError,
    config_leaves,
    error_message,
    from_config,
    option_types,
    type_problem,
    with_files,
)
from gbkfit_server.describe.catalogue import PreparationTask
from gbkfit_server.describe.data_files import PreparedFiles, prepared_files
from gbkfit_server.errors import InUse, Invalid, NotFound, refusal
from gbkfit_server.events import Publisher
from gbkfit_server.model import Model, Options, Problem, Time
from gbkfit_server.workspace.data import keep_prepared
from gbkfit_server.workspace.workspace import Workspace

from .executor import Execution, Executor
from .requests import KnownRequests


__all__ = [
    'Preparation',
    'PreparationChanged',
    'PreparationRequest',
    'Preparations'
]


_log = logging.getLogger(__name__)

# The previews of a project kept at most: the older ones are removed as
# a new one ends
_PREVIEWS = 3


class PreparationRequest(Model):
    """Files of data to prepare for a project, into its folder data."""
    request_id: str
    """
    Made by the client: sent twice, they are prepared once. It is known
    as long as the server runs; with another request it is refused.
    """
    project: str
    task: PreparationTask
    options: Options
    """
    Of the task (see `preparation_options` of `/library`); files in the
    workspace.
    """
    is_preview: bool = False
    """The files stay apart, to be looked at, until they are kept."""


class Preparation(Model):
    """Files of data that are prepared for a project."""
    id: str
    order: int
    """Raised as it changes."""
    project: str
    task: PreparationTask
    options: Options
    is_preview: bool
    """Its files wait to be kept, and go as those of newer ones end."""
    state: Literal['queued', 'running', 'complete', 'failed', 'cancelled']
    files: tuple[PreparedFiles, ...]
    """One for each map; none before it ends, and of a preview gone."""
    created: Time
    started: Time | None
    """null: not yet."""
    ended: Time | None
    """null: not yet."""
    problem: str | None
    """Why it failed; null: it did not."""
    log_end: str
    """The last lines of what it wrote."""


class PreparationChanged(Model):
    """A preparation began, changed its state, or was kept."""
    type: Literal['preparation'] = 'preparation'
    preparation: Preparation


@dataclasses.dataclass(eq=False)
class _Work:
    """
    A preparation as it is known, the folder of its own that its task
    writes into, the files there (absolute, by the options of prep; see
    gbkfit.tasks.prep.PreparedFiles; None: none), and its task.
    """
    known: Preparation
    folder: Path
    execution: Execution
    written: gbkfit.tasks.prep.PreparedFiles | None = None

    @property
    def is_going(self) -> bool:
        """Whether it waits or runs."""
        return self.known.state in ('queued', 'running')


class Preparations:
    """
    The preparations of the server. As its block ends, those that wait
    or run are cancelled, and the previews not kept are removed.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    executor : Executor
        What runs the tasks.
    events : Publisher
        Where they are told (see PreparationChanged).
    """

    def __init__(
            self, workspace: Workspace, executor: Executor,
            events: Publisher[PreparationChanged]):
        self._workspace = workspace
        self._executor = executor
        self._events = events
        self._works: dict[str, _Work] = {}
        self._asked = KnownRequests[PreparationRequest, _Work](self._start)
        self._turn = asyncio.Semaphore()
        self._running: set[asyncio.Task[None]] = set()

    def all(self) -> tuple[Preparation, ...]:
        """Return the preparations, the oldest first."""
        return tuple(work.known for work in self._works.values())

    def get(self, id_: str) -> Preparation:
        """
        Return a preparation.

        Raises
        ------
        NotFound
            If there is none of the id.
        """
        return self._work(id_).known

    async def start(self, request: PreparationRequest) -> Preparation:
        """
        Prepare files as soon as those asked for before are.

        Raises
        ------
        NotFound
            If the project does not exist.
        OtherFormat
            If it is of an older version.
        Invalid
            If an option is not one of the task, or not valid; or if
            another request had the id of this one.
        """
        work = await self._asked.work_of(request)
        return work.known

    async def _start(self, request: PreparationRequest) -> _Work:
        """Make the work of a request (see start)."""
        project = self._workspace.open_current_project(request.project)
        options = _checked(self._workspace, request.task, request.options)
        id_ = uuid.uuid4().hex[:12]
        folder = Path(project.path, 'data', f'.prep-{id_}')
        work = _Work(
            Preparation(
                id=id_, order=self._events.count(),
                project=self._workspace.relative(project.path),
                task=request.task, options=request.options,
                is_preview=request.is_preview, state='queued', files=(),
                created=_now(), started=None, ended=None, problem=None,
                log_end=''),
            folder,
            Execution(
                self._executor, request.task, options | dict(
                    output_dir=str(folder), if_exists='overwrite'),
                self._workspace.root))
        self._works[id_] = work
        self._events.publish(PreparationChanged(preparation=work.known))
        task = asyncio.create_task(self._run(work))
        self._running.add(task)
        task.add_done_callback(self._running.discard)
        return work

    def stop(self, id_: str) -> None:
        """
        Cancel a preparation, unless it has ended.

        Raises
        ------
        NotFound
            If there is none of the id.
        """
        work = self._work(id_)
        work.execution.stop()
        if work.known.state == 'queued':
            self._end(work, 'cancelled')

    async def keep(self, id_: str) -> Preparation:
        """
        Keep the files of a preview in the folder data of its project
        (see keep_prepared); it is then a preparation like the others.

        Raises
        ------
        NotFound
            If there is none of the id.
        InUse
            If it waits or runs.
        Invalid
            If it is not a preview whose files are there.
        """
        work = self._work(id_)
        if work.is_going:
            raise InUse(f"the preparation {id_} is waiting or running")
        if not work.known.is_preview or work.written is None:
            raise Invalid(
                f"the preparation {id_} is not a preview whose files are "
                f"there (complete, and not removed)")
        # Not to be kept again meanwhile
        written, work.written = work.written, None
        try:
            files = await self._kept(work, written)
        except OSError as e:
            raise refusal(e, f"cannot keep the prepared files: {e}") from e
        self._change(work, is_preview=False, files=files)
        return work.known

    def busy(self, relative: str) -> int:
        """
        Return how many preparations that wait or run are in a folder of
        the workspace (e.g. a project), or name a file in it, or the
        file itself.
        """
        path = Path(self._workspace.path(relative))
        return sum(
            any(Path(self._workspace.path(name)).is_relative_to(path)
                for name in (work.known.project, *_files_of(work.known)))
            for work in self._works.values() if work.is_going)

    async def __aenter__(self) -> Preparations:
        # In the event loop: nobody is served yet
        self._clear_previews()
        return self

    async def __aexit__(self, *_: object) -> None:
        for id_, work in self._works.items():
            if work.is_going:
                self.stop(id_)
        await asyncio.gather(*self._running)
        for work in self._works.values():
            shutil.rmtree(work.folder, ignore_errors=True)

    def _clear_previews(self) -> None:
        """
        Remove the previews that a server which did not close has left
        in the projects.
        """
        for project in self._workspace.projects():
            data = Path(self._workspace.path(project), 'data')
            for folder in data.glob('.prep-*'):
                shutil.rmtree(folder, ignore_errors=True)

    def _work(self, id_: str) -> _Work:
        """Return the preparation of an id; raise NotFound."""
        if id_ not in self._works:
            raise NotFound(f"no preparation '{id_}'")
        return self._works[id_]

    async def _run(self, work: _Work) -> None:
        """Prepare the files in turn, whatever happens."""
        async with self._turn:
            if work.known.state != 'queued':
                return
            self._change(work, state='running', started=_now())
            try:
                await self._prepare(work)
            except OSError as e:
                self._end(work, 'failed', problem=str(e))
            except Exception as e:  # noqa: BLE001
                _log.exception("%s failed", work.known.task)
                self._end(work, 'failed', problem=error_message(e))

    async def _prepare(self, work: _Work) -> None:
        """Run the task to its end, and keep its files."""
        ended = await work.execution.run()
        if work.execution.is_stopped or ended.problem is not None:
            shutil.rmtree(work.folder, ignore_errors=True)
            self._end(
                work, 'cancelled' if work.execution.is_stopped else 'failed',
                problem=None if work.execution.is_stopped else ended.problem,
                log_end=ended.log_end)
            return
        if work.known.is_preview:
            work.written = ended.result
            files = prepared_files(ended.result, self._workspace.relative)
            self._prune_previews(work.known.project)
        else:
            try:
                files = await self._kept(work, ended.result)
            except (Invalid, OSError) as e:
                self._end(
                    work, 'failed', log_end=ended.log_end,
                    problem=f"cannot keep the prepared files: {e}")
                return
        self._end(work, 'complete', files=files, log_end=ended.log_end)

    async def _kept(
            self, work: _Work, written: gbkfit.tasks.prep.PreparedFiles
    ) -> tuple[PreparedFiles, ...]:
        """
        Move the files that a task wrote, with the record of how, to the
        folder data of the project (see keep_prepared), remove the
        folder they were in, and return them there.
        """
        try:
            kept = await asyncio.to_thread(
                keep_prepared, self._workspace, written,
                str(work.folder.parent))
        finally:
            shutil.rmtree(work.folder, ignore_errors=True)
        return prepared_files(kept)

    def _prune_previews(self, project: str) -> None:
        """
        Remove the files of the previews of a project but the newest
        (see _PREVIEWS).
        """
        previews = [
            work for work in self._works.values()
            if work.known.project == project and work.written is not None]
        for work in previews[:-_PREVIEWS]:
            shutil.rmtree(work.folder, ignore_errors=True)
            work.written = None
            self._change(work, files=())

    def _end(
            self, work: _Work,
            state: Literal['complete', 'failed', 'cancelled'], **more: Any
    ) -> None:
        """End a preparation in a state."""
        self._change(work, state=state, ended=_now(), **more)

    def _change(self, work: _Work, **changes: Any) -> None:
        """Change what is known of a preparation, and tell it."""
        work.known = work.known.model_copy(
            update=changes | dict(order=self._events.count()))
        self._events.publish(PreparationChanged(preparation=work.known))


def _checked(
        workspace: Workspace, task: PreparationTask,
        options: Mapping[str, Any]
) -> dict[str, Any]:
    """
    Return the options of a task as it takes them, each checked against
    the annotation of its option (the task fails otherwise only where it
    uses it): the files of data that they name (in the workspace, or a
    path and where the data are in it, {file, hdu}; see DataFile)
    absolute.

    Raises
    ------
    Invalid
        If an option is not of its type, or names a file that does not
        exist or is out of the workspace.
    """
    types = option_types(gbkfit.tasks.task_function(task))
    # An option that the task does not take is the error of the task
    return {
        key: _checked_option(workspace, key, value, types[key])
        if key in types else value
        for key, value in options.items()}


def _checked_option(
        workspace: Workspace, key: str, value: Any, type_: Any) -> Any:
    """Return an option of an annotation (see _checked)."""
    try:
        files = [
            leaf.value for leaf in config_leaves(value, type_)
            if leaf.kind == 'file']
        if files:
            value = from_config(
                with_files(value, type_, workspace.path), type_)
        missing = [
            file for file in files if not os.path.exists(workspace.path(file))]
        problem = f"no file '{missing[0]}'" if missing \
            else type_problem(value, type_)
    except ConfigError as e:
        problem = str(e)
    if problem:
        raise Invalid(f"{key}: {problem}", (Problem(
            severity='error', path=('options', key), message=problem),))
    return value


def _files_of(preparation: Preparation) -> list[str]:
    """Return the files of the workspace that the options name."""
    types = option_types(gbkfit.tasks.task_function(preparation.task))
    return [
        leaf.value for key, value in preparation.options.items()
        if key in types for leaf in config_leaves(value, types[key])
        if leaf.kind == 'file']


def _now() -> datetime.datetime:
    """Return the time now."""
    return datetime.datetime.now(datetime.UTC)
