"""
The runs of fits as the server knows them, whoever started them: this
server, the command line or a script. Each is in one state, which
follows from its files and, if this server started it, from its process
(see state_of).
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


# Where this server is with a run that it starts: it waits for its turn;
# its process has started; it ended before it wrote its manifest; or it
# ended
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
        Where this server is with it; None if it did not start it.
    files : FileState or None
        What its files say; None if it has no manifest, or only that of
        before this server's process started.
    is_stopping : bool, optional
        Whether it was asked to stop.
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
    # Of a process of this server that is gone, how it ended is known in
    # a moment
    if files == 'running' or files == 'dead' and is_ours:
        return 'stopping' if is_stopping else 'running'
    return 'failed' if files == 'dead' else files


class Place(NamedTuple):
    """
    Where a run is: its folder and that of its project, in the
    workspace, its setup and its number, and its folder (absolute).
    """
    run_id: str
    project: str
    setup: str
    number: int
    path: str

    @property
    def name(self) -> str:
        """What people call it."""
        return run_name(self.setup, self.number)


@dataclasses.dataclass(eq=False)
class Launch:
    """
    How this server starts a run, or started it: its job; its setup (its
    file, absolute); of a new run, the texts of the setup and its pieces
    as it was asked for (None: it goes on); its task, when its manifest
    was written before (ns; None: there was none), when it was asked for
    and when it ended, what its process said as it failed, and the last
    lines that it wrote (None: it did not fail). The run changes it (see
    KnownRun).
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
        """Whether it waits, or has a process."""
        return self.stage in ('waits', 'starts')


@dataclasses.dataclass(eq=False)
class KnownRun:
    """
    A run: its files as last read (None: it has no manifest, or one that
    cannot be read, and why), how this server started it (None: it did
    not), whether it was asked to stop, the reports of its progress, and
    as it was last told. Its state follows from these, which only its
    own methods change.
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
        """Its files, but those of before a process that has started."""
        is_before = self.launch is not None \
            and self.launch.stage == 'starts' and self.files is not None \
            and self.files.written == self.launch.before
        return None if is_before else self.files

    @property
    def state(self) -> State:
        """Its state (see state_of)."""
        files = self.own_files
        return state_of(
            None if self.launch is None else self.launch.stage,
            None if files is None else files.state, self.is_stopping)

    @property
    def is_going(self) -> bool:
        """Whether it has a process."""
        return self.state in ('starting', 'running', 'stopping')

    @property
    def not_resumed(self) -> str | None:
        """Why it cannot go on once it is not going (None: it can)."""
        if self.files is None:
            return self.unreadable or NEVER_STARTED
        if self.is_older:
            return "its project was made with an older GBKFIT: update it first"
        return self.files.not_resumed

    def queue(self, launch: Launch) -> None:
        """It waits for its turn to start, or to go on."""
        self.launch = launch

    def start(self) -> None:
        """Its turn has come: its process starts."""
        assert self.launch is not None
        self.launch.stage = 'starts'

    def stop(self) -> None:
        """It was asked to stop, and does once its process has ended."""
        self.is_stopping = True

    def end(self, ended: Ended, has_begun: bool) -> None:
        """
        Its process has ended (has_begun: after it had written its
        manifest).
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
        It is as it was before it was to go on, as nothing was written
        since.
        """
        self.launch, self.is_stopping = None, False

    def take(self, read: _Read) -> None:
        """Take what was read of it."""
        self.files, self.unreadable = read.files, read.unreadable
        self.is_older = read.is_older
        self.reports, self.progress = read.reports, read.progress
        if not self.is_going:
            self.is_stopping = False

    def note(self, count: Callable[[], int]) -> bool:
        """
        Note it as it is to be told now, and return whether its state or
        its files changed since: it then has the next order that count
        gives. Its progress is no such change.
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
    """What was read of a run (see KnownRun)."""
    place: Place
    files: RunFiles | None
    unreadable: str | None
    is_older: bool
    reports: ReportFile | None
    progress: FitProgress | None


class KnownRuns:
    """
    The runs of the projects whose runs were asked for, and those that
    this server started. In its block, those that are going are read
    again and again, and the projects looked at; whoever follows the
    events hears what changes.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    events : Publisher
        Where the runs are told (see RunChanged, RunDeleted and
        ProgressChanged).
    limits : ServerLimits
        How often they are read, and how many that ended are told.

    Attributes
    ----------
    reading : asyncio.Lock
        Held while the folders of runs are read, made or removed: what
        was read is never older than what is known.
    """

    def __init__(
            self, workspace: Workspace,
            events: Publisher[RunChanged | RunDeleted | ProgressChanged],
            limits: ServerLimits):
        self._workspace = workspace
        self._events = events
        self._runs: dict[str, KnownRun] = {}
        self._projects: set[str] = set()
        # The runs that ended while they were known, the last at the end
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
        # The runs that others started go on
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
            If this gbkfit does not read it.
        """
        project = self._workspace.relative(self._workspace.path(project))
        async with self.reading:
            await self._look(project)
        # Nothing is awaited since: they are as the events told them
        return Runs(order=self._events.order, runs=tuple(
            known.told for known in self._runs_of(project)
            if known.told is not None))

    def going_and_ended(self) -> tuple[Run, ...]:
        """
        Return the runs that wait or are going, and the last that ended.
        """
        runs = [
            known.told for known in self._runs.values()
            if isinstance(known.told, WaitingRun | RunningRun)]
        ended = [
            self._runs[run_id].told for run_id in self._ended[-self._nended:]]
        return (*runs, *(run for run in ended if isinstance(run, EndedRun)))

    async def find(self, run_id: str) -> KnownRun:
        """
        Return a run by its folder, as it is now; whoever calls it holds
        the lock of reading.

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
        Add a run that this server starts, or is to go on with, before
        it is told (see tell). Any thread that has the lock of its
        project calls it (see Workspace.writing).
        """
        self._runs[known.place.run_id] = known

    def tell(self, known: KnownRun) -> None:
        """
        Tell the clients of a run, if its state or its files changed
        since it was last told.
        """
        self._note(known, is_told=True)

    def told(self, known: KnownRun) -> Run:
        """
        Return a run as it was last told.

        Raises
        ------
        NotFound
            If it is gone, or cannot be read.
        """
        place = known.place
        is_known = self._runs.get(place.run_id) is known
        if not is_known or known.told is None \
                or isinstance(known.told, UnreadableRun):
            raise NotFound(f"{place.name} does not exist")
        return known.told

    def forget(self, known: KnownRun) -> None:
        """Tell the clients that a run is gone."""
        run_id = known.place.run_id
        # Its name can be that of another by now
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
        Return how this server starts a new run, by its folder; None if
        the run has ended, goes on, or is not of this server.
        """
        launch = None if (known := self._runs.get(run_id)) is None \
            else known.launch
        is_new = launch is not None and launch.is_active \
            and launch.texts is not None
        return launch if is_new else None

    def _runs_of(self, project: str) -> list[KnownRun]:
        """Return the runs of a project, by setup and number."""
        return sorted(
            (known for known in self._runs.values()
             if known.place.project == project),
            key=lambda known: (known.place.setup, known.place.number))

    def _place_of(self, run_id: str) -> Place:
        """Return where a run is, by its folder; raise NotFound."""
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
        """Read the runs that are going, and tell what changed."""
        for known in list(self._runs.values()):
            if known.is_going:
                async with self.reading:
                    await self._read(known)

    async def _look_again(self) -> None:
        """Look at the projects whose runs were asked for."""
        for project in list(self._projects):
            async with self.reading:
                try:
                    await self._look(project)
                except (NotFound, OSError):
                    # Moved or deleted (see _look), or not reached now
                    # (e.g. a network disk)
                    continue

    async def _look(self, project: str) -> None:
        """
        Read the runs of a project, and tell what changed; of a project
        that was not looked at before, only the runs that are going.

        Raises
        ------
        NotFound
            If the project is gone: so are its runs.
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
        """Read a run again, and tell what changed."""
        read = await asyncio.to_thread(self._read_known, known)
        if read is None:
            self.forget(known)
            return
        if self._runs.setdefault(known.place.run_id, known) is known:
            self._take(known, read, is_told=True)

    def _read_project(self, project: str) -> list[_Read]:
        """Read the runs of the fits of a project."""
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
        """Read a run; None if it is gone."""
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
        """Take what was read of a run, and tell it if so asked."""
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
        Note a run as it is now, and tell it, if it changed and if so
        asked.
        """
        before = known.told
        is_changed, told = known.note(self._events.count), known.told
        if not is_changed or told is None:
            return
        # One that never could be read can wait in another server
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
    """Return whether a run is of a fit, as far as it is known."""
    return read.files is None or read.files.manifest.task == 'fit'


def _read_run(
        project: gbkfit.project.Project, known: KnownRun, is_older: bool
) -> _Read:
    """Read the files of a run, and the last report of one that goes."""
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
            # It goes on: its reports until now are of before
            reports.latest()
    if known.files is not None and known.files.state == 'paused':
        set_paused(path, False)
    return _Read(
        known.place, files, None, is_older, reports,
        FitProgress.of(reports.latest()) or progress)


def _without_progress(run: AnyRun) -> dict[str, Any]:
    """Return what is told of a run, but its progress and its order."""
    return run.model_dump(exclude={'progress', 'order'})


def _shape_of(known: KnownRun) -> AnyRun:
    """Return a run for the clients, without its order (0)."""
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
        # It is of this server: another without a manifest is unreadable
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


# Of a run that ended before it wrote anything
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
