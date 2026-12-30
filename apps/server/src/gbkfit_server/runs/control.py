"""
What is done with the runs of fits: started, stopped, paused, gone on
with and deleted. As many run at once as the executor has room for; the
others wait, in the order they were asked for.
"""

import asyncio
import os
from collections.abc import Callable
from functools import partial

import gbkfit.outputs
import gbkfit.project
import gbkfit.setup
from gbkfit.config import format_location
from gbkfit_server.describe.checks import Checker
from gbkfit_server.describe.setup_checks import SetupCheck
from gbkfit_server.errors import (
    InUse,
    Invalid,
    NotFound,
    WrongState,
    input_errors,
    refusal,
)
from gbkfit_server.model import Problem, now
from gbkfit_server.tasks.executor import Execution, Executor
from gbkfit_server.tasks.jobs import Job, Jobs
from gbkfit_server.tasks.requests import KnownRequests
from gbkfit_server.workspace.piece_files import setup_file
from gbkfit_server.workspace.project_runs import delete_run
from gbkfit_server.workspace.run_folders import delete_runs, set_paused
from gbkfit_server.workspace.workspace import Workspace

from .files import machine_of, manifest_time
from .known import KnownRun, KnownRuns, Launch, Place
from .models import Run, StartRun


__all__ = [
    'RunControl'
]


class RunControl:
    """
    What starts, stops and deletes the runs of a workspace. As the
    server ends, the runs that it started are stopped: each that is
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
    jobs : Jobs
        What is at work in the projects.
    checks : Checker
        What checks the setups.
    make_room : Callable, optional
        What gives back memory that a fit can need, before it starts.
    """

    def __init__(
            self, workspace: Workspace, executor: Executor, runs: KnownRuns,
            jobs: Jobs, checks: Checker[SetupCheck],
            make_room: Callable[[], None] = lambda: None
    ):
        self._workspace = workspace
        self._executor = executor
        self._runs = runs
        self._jobs = jobs
        self._checks = checks
        self._make_room = make_room
        self._turns = asyncio.Semaphore(executor.capacity)
        self._asked = KnownRequests[StartRun, KnownRun](self._start)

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
            If the setup cannot be fitted, or another request had the id
            of this one.
        """
        return self._runs.told(await self._asked.work_of(request))

    async def resume(self, run_id: str) -> Run:
        """
        Go on with a run that ended before its fit did, as soon as there
        is room; return it, also if it waits or is going.

        Raises
        ------
        NotFound
            If there is no such run.
        OtherFormat
            If its project is of an older version.
        WrongState
            If it cannot go on.
        """
        async with self._runs.reading:
            known = await self._runs.find(run_id)
            if known.is_going or known.state == 'queued':
                return self._runs.told(known)
            self._workspace.check_current(run_id)
            if (why := known.not_resumed) is not None:
                raise WrongState(
                    f"{known.place.name} cannot go on: {why}")
            await asyncio.to_thread(self._take_up, known)
        self._begin(known)
        return self._runs.told(known)

    async def stop(self, run_id: str, is_pause: bool = False) -> None:
        """
        Stop a run, whoever started it: it ends with its best so far. It
        is then paused if so asked: it is to go on. One that has not
        begun is as if it had not been asked for; the pause of one that
        is paused ends, unless one is asked for.

        Raises
        ------
        NotFound
            If there is no such run.
        WrongState
            If it is to be paused, and could not go on.
        InUse
            If it is running on another machine.
        """
        async with self._runs.reading:
            known = await self._runs.find(run_id)
        await self._stop(known, is_pause)

    async def delete(self, run_id: str) -> None:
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
            known = await self._runs.find(run_id)
            await asyncio.to_thread(self._delete, known)
            self._runs.forget(known)

    def _delete(self, known: KnownRun) -> None:
        """Delete the files of a run (see delete)."""
        with self._jobs.idle(known.place.run_id):
            delete_run(self._workspace, known.place.run_id)

    async def _start(self, request: StartRun) -> KnownRun:
        """Make a run (see start), and let it wait for its turn."""
        await asyncio.to_thread(self._check, request)
        async with self._runs.reading:
            known = await asyncio.to_thread(self._make, request)
        self._begin(known)
        return known

    def _check(self, request: StartRun) -> None:
        """Refuse a setup that cannot be fitted, with all its errors."""
        project = self._workspace.open_current_project(request.project)
        setup_file(project, request.setup)
        check = self._checks.one(project, request.setup)
        errors = tuple(
            problem for problem in check.problems
            if problem.severity == 'error')
        if check.fit_problem is not None:
            errors = (Problem(
                severity='error', path=(), message=check.fit_problem),)
        if errors:
            # The files of a project that moved meanwhile are missing
            self._workspace.open_project(request.project)
            raise Invalid(
                f"the setup '{request.setup}' cannot be fitted: "
                + '; '.join(map(_text_of, errors)), errors)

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
            known = KnownRun(place)
            self._queue(
                known, setup, texts,
                Execution(self._executor, 'fit', options, workspace.root))
            self._runs.add(known)
        return known

    def _take_up(self, known: KnownRun) -> None:
        """Let a run be one that is to go on (see resume)."""
        workspace, place = self._workspace, known.place
        with workspace.writing(place.run_id):
            if not os.path.isdir(place.path):
                raise NotFound(f"{place.name} does not exist")
            project = workspace.open_project(place.project)
            self._queue(
                known, project.piece_file('setups', place.setup), None,
                Execution(
                    self._executor, 'resume', dict(output_dir=place.path),
                    workspace.root))

    def _queue(
            self, known: KnownRun, setup: str, texts: dict[str, str] | None,
            execution: Execution
    ) -> None:
        """Make the job of a run of a setup (see Launch)."""
        path = known.place.path
        job = Job(
            'run', known.place.name, (path, setup), do=partial(self._run, known),
            stop=partial(self._stop_at_end, known))
        known.queue(Launch(
            job, setup, texts, execution, before=manifest_time(path),
            asked=now()))
        self._jobs.add(job)

    def _begin(self, known: KnownRun) -> None:
        """Let a run that was launched wait for its turn."""
        assert known.launch is not None
        self._runs.tell(known)
        self._jobs.begin(known.launch.job, self._turns)

    async def _run(self, known: KnownRun) -> None:
        """Do a launch to its end, whatever happens."""
        launch = known.launch
        assert launch is not None
        if launch.execution.is_stopped:
            return
        known.start()
        self._runs.tell(known)
        self._make_room()
        ended = await launch.execution.run()
        has_begun = await asyncio.to_thread(
            manifest_time, known.place.path) != launch.before
        if launch.execution.is_stopped and not has_begun:
            await self._withdraw(known, launch)
            return
        known.end(ended, has_begun)
        async with self._runs.reading:
            await self._runs.find(known.place.run_id)

    async def _withdraw(self, known: KnownRun, launch: Launch) -> None:
        """
        Undo a launch that has written nothing: a new run is gone, and
        one that was to go on is as it was.
        """
        if launch.texts is None:
            known.withdraw()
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

    async def _stop_at_end(self, known: KnownRun) -> None:
        """Stop a run as the server ends."""
        # One that is stopping can be about to be paused
        if known.state != 'stopping':
            await self._stop(known, is_pause=False)

    async def _stop(self, known: KnownRun, is_pause: bool) -> None:
        """Stop a run (see stop)."""
        launch = known.launch
        if is_pause and known.state in ('running', 'stopping') \
                and known.own_files is not None \
                and (why := known.not_resumed) is not None:
            raise WrongState(
                f"{known.place.name} could not go on after a pause: {why}")
        match known.state:
            case 'queued':
                assert launch is not None
                launch.execution.stop()
                await self._withdraw(known, launch)
                self._jobs.drop(launch.job)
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
                    await self._runs.find(known.place.run_id)
                return
            case _:
                return
        known.stop()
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
                f"{known.place.name} is running on {machine_of(path)}: "
                f"it can be stopped there only") from e


def _text_of(problem: Problem) -> str:
    """Return a problem after its option, as the library writes it."""
    where = format_location(problem.path)
    return f"{where}: {problem.message}" if where else problem.message
