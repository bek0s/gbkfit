"""
What is done with the runs of fits: started, stopped, paused, gone on
with and deleted. As many run at once as the executor has room for; the
others wait, in the order they were asked for.
"""

import asyncio
import datetime
import logging
import os
from collections.abc import Callable

import gbkfit.outputs
import gbkfit.project
import gbkfit.setup
from gbkfit.config import error_message
from gbkfit_server.errors import (
    InUse,
    Invalid,
    NotFound,
    ServiceError,
    input_errors,
    refusal,
)
from gbkfit_server.workspace.piece_files import setup_file
from gbkfit_server.workspace.project_runs import delete_run
from gbkfit_server.workspace.run_folders import delete_runs, set_paused
from gbkfit_server.workspace.workspace import Workspace

from .executor import Execution, Executor
from .files import machine_of, manifest_time
from .known import KnownRun, KnownRuns, Launch, Place
from .models import Run, StartRun
from .requests import KnownRequests


__all__ = [
    'RunControl'
]


_log = logging.getLogger(__name__)


class RunControl:
    """
    What starts, stops and deletes the runs of a workspace. As its block
    ends, the runs that this server started are stopped: each that is
    going ends with its best so far, and those that wait are as if they
    had not been asked for.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    executor : Executor
        What runs the fits.
    runs : KnownRuns
        What is known of the runs.
    make_room : Callable, optional
        What gives back memory that a fit can need, before it starts.
    """

    def __init__(
            self, workspace: Workspace, executor: Executor, runs: KnownRuns,
            make_room: Callable[[], None] = lambda: None
    ):
        self._workspace = workspace
        self._executor = executor
        self._runs = runs
        self._make_room = make_room
        self._room = asyncio.Semaphore(executor.capacity)
        # The runs asked for, and those being run
        self._asked = KnownRequests[StartRun, asyncio.Task[KnownRun]]()
        self._tasks: set[asyncio.Task[None]] = set()

    async def __aenter__(self) -> RunControl:
        return self

    async def __aexit__(self, *_: object) -> None:
        for known in self._runs.launched():
            # One that is stopping can be about to be paused
            if known.state != 'stopping':
                await self._stop(known, is_pause=False)
        await asyncio.gather(*self._tasks)

    async def start(self, request: StartRun) -> Run:
        """
        Run a setup, as it and its pieces are saved now, as soon as
        there is room; return its run, whose folder is made at once.

        Raises
        ------
        NotFound
            If there is no such project or setup.
        OtherFormat
            If the project is of an older version.
        Invalid
            If the setup cannot be read, or another request had the id
            of this one.
        """
        asked = self._asked.work_of(request)
        if asked is None:
            asked = asyncio.create_task(self._start(request))
            self._asked.add(request, asked)
        try:
            # It goes on also if this client goes away
            known = await asyncio.shield(asked)
        except ServiceError:
            self._asked.forget(request)
            raise
        return self._runs.told(known)

    async def resume(self, run: str) -> Run:
        """
        Go on with a run that ended before its fit did, as soon as there
        is room; return it, also if it waits or is going.

        Raises
        ------
        NotFound
            If there is no such run.
        OtherFormat
            If its project is of an older version.
        Invalid
            If it cannot go on.
        """
        async with self._runs.reading:
            known = await self._runs.find(run)
            if known.is_going or known.state == 'queued':
                return self._runs.told(known)
            self._workspace.check_current(run)
            if (why := known.not_resumed) is not None:
                raise Invalid(
                    f"the run {_name(known)} cannot go on: {why}")
            await asyncio.to_thread(self._take_up, known)
        self._begin(known)
        return self._runs.told(known)

    async def stop(self, run: str, is_pause: bool = False) -> None:
        """
        Stop a run, whoever started it: it ends with its best so far. It
        is then paused if so asked: it is to go on. One that has not
        begun is as if it had not been asked for; the pause of one that
        is paused ends, unless one is asked for.

        Raises
        ------
        NotFound
            If there is no such run.
        InUse
            If it is running on another machine.
        """
        async with self._runs.reading:
            known = await self._runs.find(run)
        await self._stop(known, is_pause)

    async def delete(self, run: str) -> None:
        """
        Delete a run with all its files; the comparisons that name it
        lose it.

        Raises
        ------
        NotFound
            If there is no such run.
        InUse
            If it waits or is going.
        """
        async with self._runs.reading:
            known = await self._runs.find(run)
            await asyncio.to_thread(self._delete, known)
            self._runs.forget(known)

    def _delete(self, known: KnownRun) -> None:
        """Delete the files of a run (see delete)."""
        run = known.place.run
        with self._workspace.writing(run):
            if self._runs.busy(run):
                raise InUse(
                    f"the run {_name(known)} is waiting or running: stop it "
                    f"first")
            delete_run(self._workspace, run)

    async def _start(self, request: StartRun) -> KnownRun:
        """Make a run (see start), and let it wait for its turn."""
        async with self._runs.reading:
            known = await asyncio.to_thread(self._make, request)
        self._begin(known)
        return known

    def _make(self, request: StartRun) -> KnownRun:
        """Make the folder of a new run, its number, and its launch."""
        workspace = self._workspace
        with workspace.writing(request.project):
            project = workspace.open_project(request.project)
            setup = setup_file(project, request.setup)
            with input_errors():
                texts = gbkfit.setup.config_texts(setup)
            try:
                path = project.make_run_directory(request.setup)
            except OSError as e:
                raise refusal(
                    e, f"cannot make the folder of the run: {e}") from e
            place = Place(
                workspace.relative(path), workspace.relative(project.path),
                request.setup, int(os.path.basename(path)), path)
            options = dict(
                config=setup, output_dir=path, if_exists='overwrite',
                texts=texts)
            known = KnownRun(place, launch=Launch(
                setup, texts, Execution(
                    self._executor, 'fit', options, workspace.root),
                before=None, asked=_now()))
            # Before another can write in the project: a setup that has
            # runs which wait is not renamed
            self._runs.add(known)
        return known

    def _take_up(self, known: KnownRun) -> None:
        """Make the launch of a run that is to go on (see resume)."""
        workspace, place = self._workspace, known.place
        with workspace.writing(place.run):
            if not os.path.isdir(place.path):
                raise NotFound(f"no run {place.number} of {place.setup}")
            project = workspace.open_project(place.project)
            known.launch = Launch(
                project.piece_file('setups', place.setup), None, Execution(
                    self._executor, 'resume', dict(output_dir=place.path),
                    workspace.root),
                before=manifest_time(place.path), asked=_now())

    def _begin(self, known: KnownRun) -> None:
        """Let a run that was launched wait for its turn."""
        assert known.launch is not None
        self._runs.tell(known)
        task = asyncio.create_task(self._run(known, known.launch))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _run(self, known: KnownRun, launch: Launch) -> None:
        """Run a launch in its turn to its end, whatever happens."""
        async with self._room:
            if launch.execution.is_stopped:
                return
            launch.stage = 'starts'
            self._runs.tell(known)
            self._make_room()
            try:
                ended = await launch.execution.run()
                if ended.problem is not None:
                    launch.words = ended.problem
                    launch.log_end = ended.log_end or None
            except OSError as e:
                launch.words = str(e)
            except Exception as e:  # noqa: BLE001
                _log.exception("the run %s failed", known.place.run)
                launch.words = error_message(e)
            await self._settle(known, launch)

    async def _settle(self, known: KnownRun, launch: Launch) -> None:
        """Tell how a run ended whose process has."""
        launch.ended = _now()
        has_begun = await asyncio.to_thread(
            manifest_time, known.place.path) != launch.before
        if launch.execution.is_stopped and not has_begun:
            await self._withdraw(known, launch)
            return
        launch.stage = 'ended' if has_begun else 'broke'
        async with self._runs.reading:
            await self._runs.find(known.place.run)

    async def _withdraw(self, known: KnownRun, launch: Launch) -> None:
        """
        Undo a launch that has written nothing: a new run is gone, and
        one that was to go on is as it was.
        """
        if launch.texts is None:
            known.launch, known.is_stopping = None, False
            self._runs.tell(known)
            return
        async with self._runs.reading:
            await asyncio.to_thread(self._remove, known.place)
            self._runs.forget(known)

    def _remove(self, place: Place) -> None:
        """Remove the folder of a new run that has written nothing."""
        with self._workspace.writing(place.project):
            # Stopped twice, it can be gone
            if os.path.isdir(place.path):
                delete_runs([gbkfit.project.RunRef(
                    place.setup, place.number, place.path)])

    async def _stop(self, known: KnownRun, is_pause: bool) -> None:
        """Stop a run (see stop)."""
        launch = known.launch
        match known.state:
            case 'queued':
                assert launch is not None
                launch.execution.stop()
                await self._withdraw(known, launch)
                return
            case 'starting':
                assert launch is not None
                launch.execution.stop()
            case 'running':
                set_paused(known.place.path, is_pause)
                try:
                    self._interrupt(known)
                except InUse:
                    set_paused(known.place.path, False)
                    raise
            case 'stopping' if known.own_files is not None:
                # Another Ctrl-C would end it without its best
                set_paused(known.place.path, is_pause)
                return
            case 'paused' if not is_pause:
                set_paused(known.place.path, False)
                async with self._runs.reading:
                    await self._runs.find(known.place.run)
                return
            case _:
                return
        known.is_stopping = True
        self._runs.tell(known)

    def _interrupt(self, known: KnownRun) -> None:
        """Interrupt the process of a run that is running."""
        launch, path = known.launch, known.place.path
        if launch is not None and launch.is_active:
            launch.execution.stop()
            return
        run = gbkfit.outputs.open(path)
        try:
            run.interrupt()
        except RuntimeError as e:
            if run.state != 'running':  # It has just ended
                return
            raise InUse(
                f"the run {_name(known)} is running on {machine_of(path)}: "
                f"it can be stopped there only") from e


def _name(known: KnownRun) -> str:
    """Return what people call a run by."""
    return f"{known.place.setup} #{known.place.number}"


def _now() -> datetime.datetime:
    """Return the time now."""
    return datetime.datetime.now(datetime.UTC)
