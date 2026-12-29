"""
The preparations of files of data for the projects (see
gbkfit.tasks.prep), each in a process, one at a time: they are short,
and do not wait for the fits, which run for hours.
"""

import asyncio
import dataclasses
import logging
import os
import uuid
from collections.abc import Mapping
from functools import partial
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
from gbkfit_server.errors import (
    InUse,
    Invalid,
    NotFound,
    WrongState,
    refusal,
)
from gbkfit_server.events import Publisher
from gbkfit_server.model import Model, Options, Problem, Time, now
from gbkfit_server.workspace.changes import ProjectChange
from gbkfit_server.workspace.data import keep_prepared
from gbkfit_server.workspace.workspace import Workspace

from .executor import Execution, Executor
from .jobs import Job, Jobs
from .preparation_folders import (
    make_folder,
    preparation_folder,
    remove_folder,
    remove_folders_left,
)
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
    A preparation as it is known, its job, its task, and the files that
    this wrote and that are to be kept (in its folder, by the options of
    prep; see gbkfit.tasks.prep.PreparedFiles; None: none).
    """
    known: Preparation
    job: Job
    execution: Execution
    written: gbkfit.tasks.prep.PreparedFiles | None = None

    @property
    def is_going(self) -> bool:
        """Whether it waits or runs."""
        return self.known.state in ('queued', 'running')


class Preparations:
    """
    The preparations of the server. As the server ends, those that wait
    or run are cancelled; as the block of this ends, the previews not
    kept are removed.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    executor : Executor
        What runs the tasks.
    events : Publisher
        Where they are told (see PreparationChanged).
    jobs : Jobs
        What is at work in the projects.
    """

    def __init__(
            self, workspace: Workspace, executor: Executor,
            events: Publisher[PreparationChanged], jobs: Jobs):
        self._workspace = workspace
        self._executor = executor
        self._events = events
        self._jobs = jobs
        self._works: dict[str, _Work] = {}
        self._asked = KnownRequests[PreparationRequest, _Work](self._start)
        self._turns = asyncio.Semaphore()
        # Held while files are kept: they are not kept twice
        self._keeping = asyncio.Lock()

    def all(self) -> tuple[Preparation, ...]:
        """Return the preparations, the oldest first."""
        return tuple(work.known for work in self._works.values())

    def get(self, preparation_id: str) -> Preparation:
        """
        Return a preparation.

        Raises
        ------
        NotFound
            If there is none of the id.
        """
        return self._work(preparation_id).known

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
        """Make the work of a request (see start), and let it wait."""
        work = await asyncio.to_thread(self._make, request)
        self._works[work.known.id] = work
        self._change(work)
        self._jobs.begin(work.job, self._turns)
        return work

    def _make(self, request: PreparationRequest) -> _Work:
        """Make the work of a request (see start), as a job."""
        workspace, id_ = self._workspace, uuid.uuid4().hex[:12]
        with workspace.writing(request.project):
            project = workspace.open_project(request.project)
            options = _checked(workspace, request.task, request.options)
            folder = preparation_folder(project.path, id_)
            files = map(workspace.path_to_read, _files_of(request))
            make_folder(folder)
            work = _Work(
                Preparation(
                    id=id_, order=0, project=workspace.relative(project.path),
                    task=request.task, options=request.options,
                    is_preview=request.is_preview, state='queued', files=(),
                    created=now(), started=None, ended=None, problem=None,
                    log_end=''),
                Job('preparation', id_, (str(folder), *files),
                    do=partial(self._run, id_), stop=partial(self.stop, id_)),
                Execution(
                    self._executor, request.task, options | dict(
                        output_dir=str(folder), if_exists='overwrite'),
                    workspace.root))
            self._jobs.add(work.job)
        return work

    async def stop(self, preparation_id: str) -> None:
        """
        Cancel a preparation, unless it has ended.

        Raises
        ------
        NotFound
            If there is none of the id.
        """
        work = self._work(preparation_id)
        work.execution.stop()
        if work.known.state == 'queued':
            self._jobs.drop(work.job)
            self._end(work, 'cancelled')

    async def keep(self, preparation_id: str) -> Preparation:
        """
        Keep the files of a preview in the folder data of its project
        (see keep_prepared); it is then a preparation like the others.

        Raises
        ------
        NotFound
            If there is none of the id.
        InUse
            If it waits or runs.
        WrongState
            If it is not a preview whose files are there.
        """
        work = self._work(preparation_id)
        if work.is_going:
            raise InUse(
                f"the preparation {preparation_id} is waiting or running")
        async with self._keeping:
            if not work.known.is_preview or work.written is None:
                raise WrongState(
                    f"the preparation {preparation_id} is not a preview "
                    f"whose files are there (complete, and not removed)")
            try:
                files = await self._kept(work, work.written)
            except OSError as e:
                raise refusal(
                    e, f"cannot keep the prepared files: {e}") from e
            self._change(work, is_preview=False, files=files)
            self._remove(work)
        return work.known

    def follow(self, change: ProjectChange) -> None:
        """Have the preparations of a project move, or go, with it."""
        def moved(file: str) -> str:
            return change.project + file.removeprefix(str(change.moved_from))

        for work in self._works.values():
            known = work.known
            if known.project == change.moved_from:
                self._change(
                    work, project=change.project, files=tuple(
                        files.with_paths(moved) for files in known.files))
            elif known.project == change.project \
                    and change.revision is None \
                    and work.written is not None:
                work.written = None
                self._change(work, files=())

    async def __aenter__(self) -> Preparations:
        # In the event loop: nobody is served yet
        for project in self._workspace.projects():
            remove_folders_left(self._workspace.path(project))
        return self

    async def __aexit__(self, *_: object) -> None:
        for work in self._works.values():
            self._remove(work)

    def _work(self, preparation_id: str) -> _Work:
        """Return the preparation of an id; raise NotFound."""
        if preparation_id not in self._works:
            raise NotFound(f"no preparation '{preparation_id}'")
        return self._works[preparation_id]

    async def _run(self, preparation_id: str) -> None:
        """Do a preparation to its end, whatever happens."""
        work = self._work(preparation_id)
        self._change(work, state='running', started=now())
        ended = await work.execution.run()
        if work.execution.is_stopped:
            self._end(work, 'cancelled', log_end=ended.log_end)
            return
        problem = ended.problem
        if problem is None:
            try:
                files = await self._files_written(work, ended.result)
            except (Invalid, OSError) as e:
                problem = f"cannot keep the prepared files: {e}"
            except Exception as e:  # noqa: BLE001
                _log.exception("%s failed", work.known.task)
                problem = error_message(e)
            else:
                self._end(
                    work, 'complete', files=files, log_end=ended.log_end)
                return
        self._end(work, 'failed', problem=problem, log_end=ended.log_end)

    async def _files_written(
            self, work: _Work, result: gbkfit.tasks.prep.PreparedFiles
    ) -> tuple[PreparedFiles, ...]:
        """
        Return the files that a task wrote (as it returned them): of a
        preview, where they are to be kept, else in the folder data of
        the project.
        """
        folder = self._folder(work)
        written = with_files(
            result, gbkfit.tasks.prep.PreparedFiles,
            lambda path: os.path.relpath(path, folder))
        if not work.known.is_preview:
            return await self._kept(work, written)
        work.written = written
        self._prune_previews(work.known.project)
        return prepared_files(result, self._workspace.relative)

    async def _kept(
            self, work: _Work, written: gbkfit.tasks.prep.PreparedFiles
    ) -> tuple[PreparedFiles, ...]:
        """
        Keep the files of the folder of a preparation, with the record
        of how they were made, in the folder data of the project (see
        keep_prepared), and return them there.
        """
        folder = self._folder(work)
        files = with_files(
            written, gbkfit.tasks.prep.PreparedFiles,
            lambda name: str(folder / name))
        return prepared_files(await asyncio.to_thread(
            keep_prepared, self._workspace, files, str(folder.parent)))

    def _folder(self, work: _Work) -> Path:
        """Return the folder that a preparation writes in."""
        return preparation_folder(
            self._workspace.path(work.known.project), work.known.id)

    def _remove(self, work: _Work) -> None:
        """Remove the folder of a preparation, with its files there."""
        remove_folder(self._folder(work))
        work.written = None

    def _prune_previews(self, project: str) -> None:
        """
        Remove the files of the previews of a project but the newest
        (see _PREVIEWS).
        """
        previews = [
            work for work in self._works.values()
            if work.known.project == project and work.written is not None]
        for work in previews[:-_PREVIEWS]:
            self._remove(work)
            self._change(work, files=())

    def _end(
            self, work: _Work,
            state: Literal['complete', 'failed', 'cancelled'], **more: Any
    ) -> None:
        """
        End a preparation in a state; only the files of a preview are
        still to be kept.
        """
        if work.written is None:
            self._remove(work)
        self._change(work, state=state, ended=now(), **more)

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
    uses it): the files of data that they name (a path, or that and
    where the data are in it, {file, hdu}; see DataFile) absolute.

    Raises
    ------
    Invalid
        If an option is not of its type, or names a file that does not
        exist.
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
                with_files(value, type_, workspace.path_to_read), type_)
        missing = [
            file for file in files
            if not os.path.exists(workspace.path_to_read(file))]
        problem = f"no file '{missing[0]}'" if missing \
            else type_problem(value, type_)
    except ConfigError as e:
        problem = str(e)
    if problem:
        raise Invalid(f"{key}: {problem}", (Problem(
            severity='error', path=('options', key), message=problem),))
    return value


def _files_of(request: PreparationRequest) -> list[str]:
    """Return the files that the options name."""
    types = option_types(gbkfit.tasks.task_function(request.task))
    return [
        leaf.value for key, value in request.options.items()
        if key in types for leaf in config_leaves(value, types[key])
        if leaf.kind == 'file']
