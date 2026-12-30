"""
What the server knows of the runs of fits, whether this server, the
command line or a script started them. The state of a run follows from
its files and, if this server started the run, from its process (see
state_of).
"""

import asyncio
import dataclasses
import datetime
import os
from collections.abc import Callable, Mapping
from typing import Any, Literal, NamedTuple

import gbkfit.outputs
import gbkfit.project
from gbkfit.config import FORMAT_VERSION
from gbkfit_server.background import Repeated
from gbkfit_server.errors import NotFound
from gbkfit_server.events import Publisher
from gbkfit_server.limits import ServerLimits
from gbkfit_server.model import now
from gbkfit_server.tasks.executor import Ended, Execution
from gbkfit_server.tasks.jobs import Job
from gbkfit_server.workspace.names import run_name, run_name_of
from gbkfit_server.workspace.run_folders import set_paused
from gbkfit_server.workspace.workspace import Workspace

from .files import (
    NEVER_STARTED,
    EndedFacts,
    FileState,
    RunFiles,
    read_files,
)
from .models import (
    AnyRun,
    EndedRun,
    ProgressChanged,
    Run,
    RunChanged,
    RunDeleted,
    RunningRun,
    Runs,
    UnreadableRun,
    WaitingRun,
)
from .progress import FitProgress, ReportFile


__all__ = [
    'KnownRun',
    'KnownRuns',
    'Launch',
    'Place',
    'Stage',
    'State',
    'state_of'
]


# How far this server is with a run that it starts:
# - 'waits': the run waits for its turn
# - 'starts': the process has started
# - 'broke': the process ended before it wrote the manifest of the run
# - 'ended': the process ended after it wrote the manifest
type Stage = Literal['waits', 'starts', 'broke', 'ended']

type State = Literal[
    'queued', 'starting', 'running', 'stopping', 'paused', 'stopped',
    'complete', 'failed', 'unreadable']


def state_of(
        stage: Stage | None, files: FileState | None,
        is_stopping: bool = False
) -> State:
    """
    Return the state of a run.

    Parameters
    ----------
    stage : Stage or None
        How far this server is with the run; None if this server did not
        start the run.
    files : FileState or None
        The state that the files of the run tell. None if the run has no
        manifest, or if the manifest is older than the process that this
        server started.
    is_stopping : bool, optional
        Whether the run was asked to stop.
    """
    if stage == 'waits':
        return 'queued'
    if stage == 'broke':
        return 'failed'
    is_ours = stage == 'starts'
    if files is None:
        if not is_ours:
            return 'unreadable'
        return 'stopping' if is_stopping else 'starting'
    # If a process of this server is gone, the run still counts as
    # running: the server learns in a moment how the process ended
    if files == 'running' or files == 'dead' and is_ours:
        return 'stopping' if is_stopping else 'running'
    return 'failed' if files == 'dead' else files


class Place(NamedTuple):
    """
    Where a run is.

    Attributes
    ----------
    run_id : str
        The path of the folder of the run, in the workspace.
    project : str
        The path of the project, in the workspace.
    setup : str
        The name of the setup.
    number : int
        The number of the run among the runs of the setup.
    path : str
        The absolute path of the folder of the run.
    """
    run_id: str
    project: str
    setup: str
    number: int
    path: str

    @property
    def name(self) -> str:
        """The name of the run for people, e.g. 'disk, run 2'."""
        return run_name(self.setup, self.number)


@dataclasses.dataclass(eq=False)
class Launch:
    """
    A start of a run by this server. Only the methods of KnownRun change
    a launch.

    Attributes
    ----------
    job : Job
        The job that waits for a turn and then does the run.
    setup_file : str
        The absolute path of the file of the setup.
    texts : Mapping or None
        The texts of the setup and its pieces when the run was asked
        for, by file. None if the launch resumes a run.
    execution : Execution
        The task of the library that does the fit.
    before : int or None
        When the manifest of the run was last written before the launch,
        in ns. None if there was no manifest.
    asked : datetime
        When the run was asked for.
    ended : datetime or None
        When the process ended; None before.
    stage : Stage
        How far the launch is.
    words : str or None
        Why the process failed; None if it did not fail.
    log_end : str or None
        The last lines that a process which failed wrote; None if it did
        not fail, or wrote nothing.
    """
    job: Job
    setup_file: str
    texts: Mapping[str, str] | None
    execution: Execution
    before: int | None
    asked: datetime.datetime
    ended: datetime.datetime | None = None
    stage: Stage = 'waits'
    words: str | None = None
    log_end: str | None = None

    @property
    def is_active(self) -> bool:
        """Whether the run waits for its turn, or has a process."""
        return self.stage in ('waits', 'starts')


@dataclasses.dataclass(eq=False)
class KnownRun:
    """
    A run as the server knows it. The state follows from the attributes,
    which only the methods of this class change.

    Attributes
    ----------
    place : Place
        Where the run is.
    files : RunFiles or None
        The files of the run as last read; None if the run has no
        manifest, or if the manifest cannot be read.
    unreadable : str or None
        Why the manifest cannot be read; None if it can, or if there is
        none.
    is_older : bool
        Whether the project is of an older version of the format.
    launch : Launch or None
        How this server started the run; None if it did not.
    is_stopping : bool
        Whether the run was asked to stop, and has not ended yet.
    reports : ReportFile or None
        The file of the reports of a run that is running.
    progress : FitProgress or None
        The last report of a run that is running.
    told : AnyRun or None
        The run as the clients were last told of it.
    told_files : tuple of str
        The names of the files that the run had then.
    """
    place: Place
    files: RunFiles | None = None
    unreadable: str | None = None
    is_older: bool = False
    launch: Launch | None = None
    is_stopping: bool = False
    reports: ReportFile | None = None
    progress: FitProgress | None = None
    told: AnyRun | None = None
    told_files: tuple[str, ...] = ()

    @property
    def own_files(self) -> RunFiles | None:
        """
        The files of the run; None while they are only those from before
        the process that this server started.
        """
        is_before = self.launch is not None \
            and self.launch.stage == 'starts' and self.files is not None \
            and self.files.written == self.launch.before
        return None if is_before else self.files

    @property
    def state(self) -> State:
        """The state of the run (see state_of)."""
        files = self.own_files
        return state_of(
            None if self.launch is None else self.launch.stage,
            None if files is None else files.state, self.is_stopping)

    @property
    def is_going(self) -> bool:
        """Whether the run has a process."""
        return self.state in ('starting', 'running', 'stopping')

    @property
    def not_resumed(self) -> str | None:
        """
        Why the run cannot be resumed once its process has ended; None
        if it can.
        """
        if self.files is None:
            return self.unreadable or NEVER_STARTED
        if self.is_older:
            return "its project was made with an older GBKFIT: update it first"
        return self.files.not_resumed

    def queue(self, launch: Launch) -> None:
        """Note that the run waits for its turn to start or resume."""
        self.launch = launch

    def start(self) -> None:
        """Note that the process of the run starts."""
        assert self.launch is not None
        self.launch.stage = 'starts'

    def stop(self) -> None:
        """Note that the run was asked to stop."""
        self.is_stopping = True

    def end(self, ended: Ended, has_begun: bool) -> None:
        """
        Note that the process of the run has ended.

        Parameters
        ----------
        ended : Ended
            How the process ended.
        has_begun : bool
            Whether the process wrote the manifest before it ended.
        """
        launch = self.launch
        assert launch is not None
        launch.ended = now()
        launch.stage = 'ended' if has_begun else 'broke'
        if ended.problem is not None:
            launch.words = ended.problem
            launch.log_end = ended.log_end or None

    def withdraw(self) -> None:
        """
        Undo the launch of a run that was to be resumed, before the
        process has written anything.
        """
        self.launch, self.is_stopping = None, False

    def take(self, read: _Read) -> None:
        """Take over what was read of the run."""
        self.files, self.unreadable = read.files, read.unreadable
        self.is_older = read.is_older
        self.reports, self.progress = read.reports, read.progress
        if not self.is_going:
            self.is_stopping = False

    def note(self, count: Callable[[], int]) -> bool:
        """
        Update what clients are told of the run. Return whether its
        state or its files changed since the last call; the run then
        gets a new order from count. A new report of progress alone does
        not count as a change.
        """
        shape, before = _shape_of(self), self.told
        files = self.own_files
        products = () if files is None else tuple(
            product.path for product in files.manifest.products())
        if before is not None and products == self.told_files \
                and _without_progress(before) == _without_progress(shape):
            if isinstance(before, RunningRun):
                self.told = before.model_copy(
                    update=dict(progress=self.progress))
            return False
        self.told_files = products
        self.told = shape.model_copy(update=dict(order=count()))
        return True


class _Read(NamedTuple):
    """What was read of a run (see the attributes of KnownRun)."""
    place: Place
    files: RunFiles | None
    unreadable: str | None
    is_older: bool
    reports: ReportFile | None
    progress: FitProgress | None


class KnownRuns:
    """
    The runs that the server knows: those that it started, and all the
    runs of the projects that it follows (see follow).

    In the block of this context manager, the server reads the running
    runs again at short intervals, and looks into the followed projects
    for runs that others started or removed. It publishes an event for
    each change.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    events : Publisher
        Where the events are published (see RunChanged, RunDeleted and
        ProgressChanged).
    limits : ServerLimits
        How often the runs are read, and how many ended runs a new
        client is told of.

    Attributes
    ----------
    reading : asyncio.Lock
        The lock to hold while the folders of runs are read, made or
        removed. Without it, an older reading could replace a newer one.
    """

    def __init__(
            self, workspace: Workspace,
            events: Publisher[RunChanged | RunDeleted | ProgressChanged],
            limits: ServerLimits):
        self._workspace = workspace
        self._events = events
        self._runs: dict[str, KnownRun] = {}
        self._projects: set[str] = set()
        # The ids of the runs that ended while the server knew them, the
        # latest at the end
        self._ended: list[str] = []
        self._nended = limits.ended_runs
        self.reading = asyncio.Lock()
        self._repeated = (
            Repeated(
                self._read_going, limits.run_read_every_seconds,
                "reading the runs that go"),
            Repeated(
                self._look_again, limits.run_look_every_seconds,
                "looking for new runs"))

    async def __aenter__(self) -> KnownRuns:
        for one in self._repeated:
            await one.__aenter__()
        return self

    async def __aexit__(self, *error: object) -> None:
        # This stops the reading only: the runs of others keep running
        for one in self._repeated:
            await one.__aexit__(*error)

    async def follow(self, project: str) -> Runs:
        """
        Return the runs of a project, and follow them from then on,
        until the server ends.

        Raises
        ------
        NotFound
            If the project does not exist.
        OtherFormat
            If this GBKFIT cannot read the project.
        """
        project = self._workspace.relative(self._workspace.path(project))
        async with self.reading:
            await self._look(project)
        # Nothing was awaited since the lock was released, so the list
        # agrees with the events published so far
        return Runs(order=self._events.order, runs=tuple(
            known.told for known in self._runs_of(project)
            if known.told is not None))

    def going_and_ended(self) -> tuple[Run, ...]:
        """
        Return the runs that wait or have a process, then the runs that
        ended last.
        """
        runs = [
            known.told for known in self._runs.values()
            if isinstance(known.told, WaitingRun | RunningRun)]
        ended = [
            self._runs[run_id].told for run_id in self._ended[-self._nended:]]
        return (*runs, *(run for run in ended if isinstance(run, EndedRun)))

    async def find(self, run_id: str) -> KnownRun:
        """
        Read a run again, and return it. The caller must hold the lock
        `reading`.

        Raises
        ------
        NotFound
            If there is no such run.
        """
        known = self._runs.get(run_id)
        place = known.place if known is not None \
            else await asyncio.to_thread(self._place_of, run_id)
        await self._read(known or KnownRun(place))
        if run_id not in self._runs:
            raise NotFound(f"{place.name} does not exist")
        return self._runs[run_id]

    def add(self, known: KnownRun) -> None:
        """
        Add a run that this server starts or resumes. The clients hear
        of the run only through tell. Any thread that holds the lock of
        the project can call this method (see Workspace.writing).
        """
        self._runs[known.place.run_id] = known

    def tell(self, known: KnownRun) -> None:
        """
        Publish an event for a run, if the state or the files of the run
        changed since the last event.
        """
        self._note(known, is_told=True)

    def told(self, known: KnownRun) -> Run:
        """
        Return a run as the clients were last told of it.

        Raises
        ------
        NotFound
            If the run is gone, or cannot be read.
        """
        place = known.place
        is_known = self._runs.get(place.run_id) is known
        if not is_known or known.told is None \
                or isinstance(known.told, UnreadableRun):
            raise NotFound(f"{place.name} does not exist")
        return known.told

    def forget(self, known: KnownRun) -> None:
        """Forget a run that is gone, and publish an event for it."""
        run_id = known.place.run_id
        # A new run can have the same id by now
        if self._runs.get(run_id) is not known:
            return
        del self._runs[run_id]
        if run_id in self._ended:
            self._ended.remove(run_id)
        self._events.publish(RunDeleted(
            project=known.place.project, run_id=run_id,
            order=self._events.count()))

    def launch_of(self, run_id: str) -> Launch | None:
        """
        Return the launch of a new run that waits or has a process.
        Return None if this server did not start the run, if the run has
        ended, or if the launch resumes the run.
        """
        launch = None if (known := self._runs.get(run_id)) is None \
            else known.launch
        is_new = launch is not None and launch.is_active \
            and launch.texts is not None
        return launch if is_new else None

    def _runs_of(self, project: str) -> list[KnownRun]:
        """Return the runs of a project, sorted by setup and number."""
        return sorted(
            (known for known in self._runs.values()
             if known.place.project == project),
            key=lambda known: (known.place.setup, known.place.number))

    def _place_of(self, run_id: str) -> Place:
        """
        Return where a run is.

        Raises
        ------
        NotFound
            If the id is not that of a run of a project.
        """
        path = self._workspace.path(run_id)
        project = self._workspace.project_of(path)
        if project is None:
            raise NotFound(f"{run_name_of(run_id)} does not exist")
        setup, number = os.path.split(
            os.path.relpath(path, os.path.join(project.path, 'runs')))
        if not number.isdigit():
            raise NotFound(f"{run_name_of(run_id)} does not exist")
        return Place(
            self._workspace.relative(path),
            self._workspace.relative(project.path), setup, int(number), path)

    async def _read_going(self) -> None:
        """
        Read the runs that have a process, and publish what changed.
        """
        for known in list(self._runs.values()):
            if known.is_going:
                async with self.reading:
                    await self._read(known)

    async def _look_again(self) -> None:
        """Read the runs of all the followed projects."""
        for project in list(self._projects):
            async with self.reading:
                try:
                    await self._look(project)
                except (NotFound, OSError):
                    # The project was moved or deleted (see _look), or
                    # its disk cannot be reached now
                    continue

    async def _look(self, project: str) -> None:
        """
        Read the runs of a project, and publish what changed. The first
        time, publish only the runs that are running: the client that
        asked gets the others in its answer.

        Raises
        ------
        NotFound
            If the project is gone. Its runs are then forgotten.
        """
        is_first = project not in self._projects
        try:
            read = await asyncio.to_thread(self._read_project, project)
        except NotFound:
            self._projects.discard(project)
            for known in self._runs_of(project):
                self.forget(known)
            raise
        self._projects.add(project)
        there = {one.place.run_id for one in read}
        for known in self._runs_of(project):
            if known.place.run_id not in there:
                self.forget(known)
        for one in read:
            known = self._runs.setdefault(
                one.place.run_id, KnownRun(one.place))
            is_going = one.files is not None and one.files.state == 'running'
            self._take(known, one, is_told=is_going or not is_first)

    async def _read(self, known: KnownRun) -> None:
        """Read a run again, and publish what changed."""
        read = await asyncio.to_thread(self._read_known, known)
        if read is None:
            self.forget(known)
            return
        if self._runs.setdefault(known.place.run_id, known) is known:
            self._take(known, read, is_told=True)

    def _read_project(self, project: str) -> list[_Read]:
        """Read all the runs of fits of a project."""
        opened = self._workspace.open_project(project)
        is_older = opened.version() < FORMAT_VERSION
        read = []
        for ref in opened.runs():
            run_id = self._workspace.relative(ref.path)
            known = self._runs.get(run_id) or KnownRun(Place(
                run_id, project, ref.setup, ref.number, ref.path))
            one = _read_run(opened, known, is_older)
            if _is_fit(one):
                read.append(one)
        return read

    def _read_known(self, known: KnownRun) -> _Read | None:
        """Read a run. Return None if the run is gone."""
        try:
            project = self._workspace.open_project(known.place.project)
        except NotFound:
            return None
        if not os.path.isdir(known.place.path):
            return None
        read = _read_run(
            project, known, project.version() < FORMAT_VERSION)
        return read if _is_fit(read) else None

    def _take(self, known: KnownRun, read: _Read, is_told: bool) -> None:
        """
        Take over what was read of a run, and if is_told, publish what
        changed.
        """
        before = known.progress
        known.take(read)
        self._note(known, is_told)
        if is_told and known.progress is not None \
                and known.progress != before \
                and isinstance(known.told, RunningRun):
            self._events.publish(ProgressChanged(
                project=known.place.project, run_id=known.place.run_id,
                order=self._events.count(), progress=known.progress))

    def _note(self, known: KnownRun, is_told: bool) -> None:
        """
        Update what clients are told of a run. If the run changed and
        is_told, publish an event.
        """
        before = known.told
        is_changed, told = known.note(self._events.count), known.told
        if not is_changed or told is None:
            return
        # A run that never could be read is not told of: it may be
        # waiting in another server on the same folder
        if isinstance(told, UnreadableRun) \
                and (before is None or isinstance(before, UnreadableRun)):
            return
        run_id = known.place.run_id
        if isinstance(told, WaitingRun | RunningRun) and run_id in self._ended:
            self._ended.remove(run_id)
        if isinstance(told, EndedRun) \
                and isinstance(before, WaitingRun | RunningRun):
            self._ended.append(run_id)
        if is_told:
            self._events.publish(RunChanged(run=told))


def _is_fit(read: _Read) -> bool:
    """Return whether a run is a fit, or may be one."""
    return read.files is None or read.files.manifest.task == 'fit'


def _read_run(
        project: gbkfit.project.Project, known: KnownRun, is_older: bool
) -> _Read:
    """
    Read the files of a run and, if the run is running, its last report.
    """
    path = known.place.path
    try:
        files = read_files(project, path, known.files)
    except ValueError as e:
        why = str(e) if e.__cause__ is None \
            else f"its {gbkfit.outputs.MANIFEST} cannot be read: {e.__cause__}"
        return _Read(known.place, None, why, is_older, None, None)
    if files is None or files.state != 'running' \
            or files.progress_file is None:
        return _Read(known.place, files, None, is_older, None, None)
    reports, progress = known.reports, known.progress
    if reports is None:
        reports = ReportFile(files.progress_file)
        if known.files is not None and known.files.state != 'running':
            # The run was resumed: the reports so far are old
            reports.latest()
    if known.files is not None and known.files.state == 'paused':
        set_paused(path, False)
    return _Read(
        known.place, files, None, is_older, reports,
        FitProgress.of(reports.latest()) or progress)


def _without_progress(run: AnyRun) -> dict[str, Any]:
    """
    Return the fields of a run for clients, without the progress and the
    order.
    """
    return run.model_dump(exclude={'progress', 'order'})


def _shape_of(known: KnownRun) -> AnyRun:
    """Return a run as clients see it, with order 0."""
    place, launch, files = known.place, known.launch, known.own_files
    state = known.state
    if state == 'unreadable':
        return UnreadableRun(
            id=place.run_id, project=place.project, setup=place.setup,
            number=place.number, order=0,
            problem=known.unreadable or NEVER_STARTED)
    if known.files is not None:
        manifest = known.files.manifest
        created, updated = (
            datetime.datetime.fromisoformat(time)
            for time in (manifest.created, manifest.updated))
    else:
        # This server started the run: any other run without a manifest
        # is unreadable
        assert launch is not None
        created, updated = launch.asked, launch.ended or launch.asked
    base: dict[str, Any] = dict(
        id=place.run_id, project=place.project, setup=place.setup,
        number=place.number, created=created, order=0, state=state)
    if state in ('queued', 'starting'):
        return WaitingRun(**base)
    if state in ('running', 'stopping'):
        return RunningRun(
            **base, progress=known.progress,
            can_resume=files is not None and known.not_resumed is None)
    facts = _NO_FACTS if files is None or files.facts is None else files.facts
    return EndedRun(
        **base, updated=updated, datasets=facts.datasets,
        fitter=facts.fitter, statistics=facts.statistics,
        warnings=facts.warnings, can_resume=known.not_resumed is None,
        has_posterior=facts.has_posterior, data_revision=facts.data_revision,
        problem=_problem_of(known, facts) if state == 'failed' else None)


# The facts of a run that ended before it wrote anything
_NO_FACTS = EndedFacts((), None, None, (), False, None, None)


def _problem_of(known: KnownRun, facts: EndedFacts) -> str:
    """Return why a run failed."""
    launch, files = known.launch, known.files
    words = None if launch is None else launch.words
    if launch is not None and launch.stage == 'broke':
        return words or NEVER_STARTED
    if files is not None and files.state == 'dead':
        return words or "its process ended before the fit did"
    return facts.problem or words or "it failed without a word"
