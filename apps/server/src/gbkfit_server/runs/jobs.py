"""
The jobs: the tasks of the library that the server runs for its clients
(see gbkfit.tasks), in a queue, by an executor (see executor). A job is
its run (see gbkfit.outputs): its folder is chosen as the job starts,
and the state of the job follows its process.
"""

import asyncio
import collections
import dataclasses
import datetime
import logging
import os
import signal
import uuid
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic import BaseModel

import gbkfit.outputs
import gbkfit.project
import gbkfit.setup
from gbkfit.config import (
    ConfigError,
    error_message,
)
from gbkfit_server.errors import (
    Invalid,
    NotFound,
    ServiceError,
    refusal,
)
from gbkfit_server.events import Events
from gbkfit_server.model import Model
from gbkfit_server.workspace.workspace import Workspace

from .executor import Executor, Process


__all__ = [
    'TASKS',
    'Job',
    'JobChanged',
    'JobInfo',
    'Jobs',
    'State',
    'Task'
]


_log = logging.getLogger(__name__)

# The tasks of the jobs: those that make a run, and that which continues
# one (in the folder of its option output_dir)
_MakeRun = Literal['eval', 'fit']
Task = Literal[_MakeRun, 'resume']
TASKS: tuple[Task, ...] = get_args(Task)
_MAKE_RUN = get_args(_MakeRun)

State = Literal[
    'queued', 'running', 'complete', 'failed', 'stopped', 'cancelled']


class JobInfo(BaseModel):
    """
    A job: its id, task and options, its state, its run, when it was
    created, started and ended, the exit status of its process, and the
    end of its log.
    """
    id: str
    task: str
    options: dict[str, Any]
    created: str
    state: Literal[
        'queued', 'running', 'complete', 'failed', 'stopped', 'cancelled']
    run: str | None
    started: str | None
    ended: str | None
    status: int | None
    output: str


class JobChanged(Model):
    """The state of a job changed."""
    type: Literal['job'] = 'job'
    job: JobInfo


@dataclasses.dataclass
class Job:
    """
    A job: its id, task and options (those of the task, with its paths
    relative to the workspace), the texts of its configuration and of
    the pieces that this names as it was submitted, which its run is of
    (see gbkfit.setup.config_texts), its state, its run (relative to the
    workspace), when it was created, started and ended (ISO 8601, UTC),
    the exit status of its process, and the end of its log.
    """
    id: str
    task: Task
    options: dict[str, Any]
    created: str
    texts: dict[str, str] | None = None
    state: State = 'queued'
    run: str | None = None
    started: str | None = None
    ended: str | None = None
    status: int | None = None
    output: str = ''

    def info(self) -> dict[str, Any]:
        """Return it as JSON values, without its texts."""
        info = dataclasses.asdict(self)
        del info['texts']
        return info


@dataclasses.dataclass
class _Execution:
    """
    A job that has left the queue: its process, once it has one, and
    whether it was asked to stop, which can be before.
    """
    process: Process | None = None
    stopped: bool = False

    def stop(self) -> None:
        """Interrupt its process, or else as soon as it has one."""
        self.stopped = True
        if self.process is not None:
            self.process.interrupt()


class Jobs:
    """
    The jobs of the server. As its block ends, the queued ones are
    cancelled, and the running ones stopped.

    Parameters
    ----------
    workspace : Workspace
        The workspace, where the processes of the jobs run.
    executor : Executor
        What runs the tasks.
    events : Events
        Where the events of the jobs go (see JobChanged). Those of their
        runs are of the RunWatch.
    """

    def __init__(
            self, workspace: Workspace, executor: Executor, events: Events):
        self._workspace = workspace
        self._executor = executor
        self._events = events
        self._jobs: dict[str, Job] = {}
        self._queue: collections.deque[Job] = collections.deque()
        self._executions: dict[str, _Execution] = {}
        self._running: dict[asyncio.Task[None], Job] = {}

    def all(self) -> list[Job]:
        """Return the jobs, oldest first."""
        return list(self._jobs.values())

    def get(self, id_: str) -> Job:
        """
        Return a job.

        Raises
        ------
        NotFound
            If there is no job of the id.
        """
        if id_ not in self._jobs:
            raise NotFound(f"no job '{id_}'")
        return self._jobs[id_]

    def submit(self, task: Task, options: Mapping[str, Any]) -> Job:
        """
        Queue a job, and start it if there is room: of a task that makes
        a run, with its configuration as it is now, whatever is changed
        in it, or in its pieces, while it waits.

        Raises
        ------
        Invalid
            If the task is not one of TASKS, or an option it needs is
            missing or out of the workspace, or in a project of an older
            version (see Workspace.check_current).
        """
        if task not in TASKS:
            raise Invalid(
                f"the task of a job is one of {TASKS}; it is {task!r}")
        key = 'config' if task in _MAKE_RUN else 'output_dir'
        if not isinstance(options.get(key), str):
            raise Invalid(f"the task {task} needs the option '{key}'")
        self._workspace.check_current(options[key])
        job = Job(
            uuid.uuid4().hex[:12], task, dict(options), _now(),
            self._texts(options[key]) if task in _MAKE_RUN else None)
        self._jobs[job.id] = job
        self._queue.append(job)
        self._publish(job)
        self._start_queued()
        return job

    def busy(self, relative: str) -> list[Job]:
        """
        Return the jobs queued or running whose options, or whose run,
        name a path in a folder of the workspace (e.g. a project), or
        the folder itself.
        """
        folder = self._workspace.path(relative)

        def paths(value: Any) -> Iterator[str]:
            if isinstance(value, str):
                yield value
            elif isinstance(value, Mapping):
                for item in value.values():
                    yield from paths(item)
            elif isinstance(value, list):
                for item in value:
                    yield from paths(item)

        def inside(value: str) -> bool:
            try:
                path = self._workspace.path(value)
            except (Invalid, ValueError):
                return False
            return path == folder or path.startswith(folder + os.sep)

        return [
            job for job in self.all()
            if job.state in ('queued', 'running')
            and any(inside(value) for value in paths([job.options, job.run]))]

    def stop(self, id_: str) -> Job:
        """
        Stop a job: cancel it if queued, or interrupt its process, as
        Ctrl-C does (e.g. a fit ends with its best so far).

        Raises
        ------
        NotFound
            If there is no job of the id.
        """
        job = self.get(id_)
        if id_ in self._executions:
            self._executions[id_].stop()
        elif job.state == 'queued':
            self._queue.remove(job)
            self._end(job, 'cancelled')
        return job

    async def __aenter__(self) -> Jobs:
        return self

    async def __aexit__(self, *_: object) -> None:
        for job in list(self._queue):
            self.stop(job.id)
        for execution in self._executions.values():
            execution.stop()
        await asyncio.gather(*self._running)

    def _start_queued(self) -> None:
        """
        Start the queued jobs that there is room for: as many as the
        executor runs at once.
        """
        while self._queue and len(self._running) < self._executor.capacity:
            job = self._queue.popleft()
            self._executions[job.id] = _Execution()
            task = asyncio.create_task(self._run(job))
            self._running[task] = job
            task.add_done_callback(self._ended)

    def _ended(self, task: asyncio.Task[None]) -> None:
        """Start the next jobs when one ends."""
        del self._running[task]
        self._start_queued()

    async def _run(self, job: Job) -> None:
        """Run a job until it ends, whatever happens."""
        execution = self._executions[job.id]
        try:
            await self._execute(job, execution)
        except (ServiceError, OSError) as e:
            job.output = str(e)
            self._end(job, 'failed')
        except Exception as e:  # noqa: BLE001
            _log.exception("the job %s of %s failed", job.id, job.task)
            job.output = error_message(e)
            self._end(job, 'failed')
        finally:
            del self._executions[job.id]

    async def _execute(self, job: Job, execution: _Execution) -> None:
        """
        Run the task of a job in a process, and wait for it to end.
        """
        options = self._prepare(job)
        process = await self._executor.start(
            job.task, options, self._workspace.root)
        execution.process = process
        if execution.stopped:
            process.interrupt()
        job.state, job.started = 'running', _now()
        self._publish(job)
        job.status = await process.wait()
        job.output = process.output()
        state: State = 'stopped' if execution.stopped \
            else 'complete' if job.status == 0 else 'failed'
        if state == 'failed' and job.status < 0:
            job.output = f'{job.output}\n{_killed(-job.status)}'.lstrip()
        self._end(job, state)

    def _end(self, job: Job, state: State) -> None:
        """End a job, in a state."""
        job.state, job.ended = state, _now()
        self._publish(job)

    def _prepare(self, job: Job) -> dict[str, Any]:
        """
        Return the options of the task of a job, with absolute paths,
        and set its run: for a task that makes a run, a new folder (by
        default in the runs of its setup; see gbkfit.project), which the
        task writes into.

        Raises
        ------
        Invalid
            If the configuration is not a setup of a project and the
            options give no folder, or the folder cannot be made.
        """
        options = dict(job.options)
        if job.task == 'resume':
            options['output_dir'] = self._workspace.path(options['output_dir'])
            job.run = self._workspace.relative(options['output_dir'])
            return options
        config = self._workspace.path(options['config'])
        folder = options.get('output_dir')
        try:
            path = _setup_runs(config) if folder is None \
                else gbkfit.outputs.make_directory(
                    self._workspace.path(folder),
                    options.get('if_exists', 'unique'))
        except (OSError, ValueError) as e:
            raise refusal(
                e, f"cannot make the folder of the run: {e}") from e
        job.run = self._workspace.relative(path)
        return options | dict(
            config=config, output_dir=path, if_exists='overwrite',
            texts=job.texts)

    def _texts(self, config: str) -> dict[str, str] | None:
        """
        Return the texts of a configuration and of its pieces
        (see gbkfit.setup.config_texts); None if it cannot be read,
        which its task says.
        """
        try:
            return gbkfit.setup.config_texts(self._workspace.path(config))
        except (ConfigError, OSError):
            return None

    def _publish(self, job: Job) -> None:
        """Publish the state of a job."""
        self._events.publish(
            JobChanged(job=JobInfo.model_validate(job.info())))


def _setup_runs(config: str) -> str:
    """
    Make the folder of the next run of a setup of a project, and return
    it (runs/<setup>/<n>; see Project.make_run_directory).

    Raises
    ------
    Invalid
        If the configuration is not a setup of a project.
    """
    try:
        project = gbkfit.project.find(config)
    except ValueError as e:
        raise Invalid(str(e)) from e
    name = None if project is None else project.setup_name(config)
    if project is None or name is None:
        raise Invalid(
            f"{Path(config).name} is not a setup of a project (in its folder "
            f"setups): give the folder of the run (output_dir)")
    return project.make_run_directory(name)


def _killed(number: int) -> str:
    """
    Return what a job says whose process a signal of a number ended,
    which itself says nothing.
    """
    name = signal.Signals(number).name
    if name == 'SIGKILL':
        return f"killed by the system ({name}): most often, out of memory"
    return f"ended by the system ({name})"


def _now() -> str:
    """Return the time now (ISO 8601, UTC)."""
    return datetime.datetime.now(datetime.UTC).isoformat(timespec='seconds')
