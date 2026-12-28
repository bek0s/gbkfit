"""
The jobs: the tasks of the library that the server runs for its clients
(see gbkfit.tasks), in a queue, by an executor (see executors). A job is
its run (see gbkfit.outputs): its folder is chosen as the job starts,
and the state of the job follows its process.
"""

import asyncio
import collections
import dataclasses
import datetime
import json
import os
import shutil
import signal
import uuid
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Literal

import gbkfit.outputs
import gbkfit.project
import gbkfit.setup
import gbkfit.tasks
from gbkfit.config import (
    ConfigError, config_leaves, from_config, option_types, type_problem,
    with_files)
from gbkfit.tasks.prep import PreparedFiles

from .errors import Invalid, NotFound
from .events import Events
from .executors import Executor, Process
from .runs import set_paused
from .workspace import Workspace


__all__ = [
    'TASKS',
    'Job',
    'Jobs'
]


# The tasks of the jobs: those that make a run, those that continue one
# (in the folder of their option output_dir), and those of prep, which
# prepare files of data into the folder of their option output_dir
# (see gbkfit.tasks.prep)
_MAKE_RUN = ('eval', 'fit')
_CONTINUE_RUN = ('resume',)
_PREPARE = ('prep_pixel_brightness', 'prep_pixel_spectra', 'prep_pixel_moments')
TASKS = _MAKE_RUN + _CONTINUE_RUN + _PREPARE

# The previews of prep (see Jobs.submit) of a folder kept at most: the
# older ones are removed as a new one ends
_PREVIEWS = 3

# How often the run of a job is read, for its events (seconds)
_POLL = 0.5

State = Literal[
    'queued', 'running', 'complete', 'failed', 'stopped', 'cancelled']


@dataclasses.dataclass
class Job:
    """
    A job: its id, task and options (those of the task, with its paths
    relative to the workspace), whether it is a preview of prep (its
    files stay in a folder of their own until kept; see Jobs.submit),
    the texts of its configuration and of the pieces that this names as
    it was submitted, which its run is of (see
    gbkfit.setup.config_texts), its state, its run (relative to the
    workspace), the files that a job of prep prepared,
    by the options of their files (e.g. file_d; relative to the
    workspace; of moment maps, a list, None for a file not prepared;
    none for a preview removed), when it was created, started and ended
    (ISO 8601, UTC), the exit status of its process, and the end of its
    log.
    """
    id: str
    task: str
    options: dict[str, Any]
    created: str
    preview: bool = False
    texts: dict[str, str] | None = None
    state: State = 'queued'
    run: str | None = None
    files: dict[str, str | list[str | None]] | None = None
    started: str | None = None
    ended: str | None = None
    status: int | None = None
    output: str = ''

    def info(self) -> dict[str, Any]:
        """Return it as JSON values, without its texts."""
        info = dataclasses.asdict(self)
        del info['texts']
        return info


class Jobs:
    """
    The jobs of the server.

    Parameters
    ----------
    workspace : Workspace
        The workspace, where the processes of the jobs run.
    executor : Executor
        What runs the tasks.
    events : Events
        Where the events of the jobs go: 'job' (the job, when its state
        changes), 'run' (its run, when its manifest changes) and
        'progress' (each report of the progress of a fit;
        see gbkfit.tasks.fit).
    """

    def __init__(
            self, workspace: Workspace, executor: Executor, events: Events):
        self._workspace = workspace
        self._executor = executor
        self._events = events
        self._jobs: dict[str, Job] = {}
        self._queue: collections.deque[Job] = collections.deque()
        self._processes: dict[str, Process] = {}
        self._stopping: set[str] = set()
        self._running: dict[asyncio.Task[None], Job] = {}

    def list(self) -> list[Job]:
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

    def submit(
            self, task: str, options: Mapping[str, Any], preview: bool = False
    ) -> Job:
        """
        Queue a job, and start it if there is room: of a task that makes
        a run, with its configuration as it is now, whatever is changed
        in it, or in its pieces, while it waits. A job of prep can be
        a preview: its files stay in a folder of their own (in that of
        its output_dir) to be looked at, until they are kept (see keep)
        or removed (as newer previews of that folder end, or as the
        server closes or starts).

        Raises
        ------
        Invalid
            If the task is not one of TASKS, or an option it needs is
            missing or out of the workspace, or in a project of an older
            version (see Workspace.check_current), or a preview is not
            of prep.
        """
        if task not in TASKS:
            raise Invalid(
                f"the task of a job is one of {TASKS}; it is {task!r}")
        if preview and task not in _PREPARE:
            raise Invalid(f"only a job of prep is a preview, not {task}")
        key = 'config' if task in _MAKE_RUN else 'output_dir'
        if not isinstance(options.get(key), str):
            raise Invalid(f"the task {task} needs the option '{key}'")
        self._workspace.check_current(options[key])
        job = Job(
            uuid.uuid4().hex[:12], task, dict(options), _now(), preview,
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
            job for job in self._jobs.values()
            if job.state in ('queued', 'running')
            and any(inside(value) for value in paths([job.options, job.run]))]

    def stop(self, id_: str, pause: bool = False) -> Job:
        """
        Stop a job: cancel it if queued, or interrupt its process if
        running, as Ctrl-C does (e.g. a fit ends with its best so far).
        With pause, the run of one that runs is then paused: it waits
        for a job that resumes it, or for the end of its pause
        (see end_pause).

        Raises
        ------
        NotFound
            If there is no job of the id.
        """
        job = self.get(id_)
        if job.state == 'queued':
            self._queue.remove(job)
            job.state, job.ended = 'cancelled', _now()
            self._publish(job)
        elif job.id in self._processes:
            self._stopping.add(job.id)
            if job.run is not None:
                set_paused(self._workspace.path(job.run), pause)
            self._processes[job.id].interrupt()
        return job

    def end_pause(self, run: str) -> None:
        """
        End the pause of a run (its folder, relative to the workspace),
        which is then stopped.

        Raises
        ------
        NotFound
            If the folder is not a run.
        """
        run = self._workspace.run(run)['path']
        set_paused(self._workspace.path(run), False)
        info = self._workspace.run(run)
        self._events.publish('run', dict(
            job=None, run=run, status=info['status'],
            updated=info['updated']))

    def keep(self, id_: str) -> Job:
        """
        Keep the files of a preview of prep (see submit) into the folder
        of its output_dir, as the files of a job of prep are kept
        (see Workspace.keep_prepared); the job is then one of prep like
        the others, of the files kept.

        Raises
        ------
        NotFound
            If there is no job of the id.
        Invalid
            If the job is not a complete preview whose files are there.
        """
        job = self.get(id_)
        if not job.preview or job.state != 'complete' or job.files is None:
            raise Invalid(
                f"the job {id_} is not a preview of prep whose files are "
                f"there (complete, and not removed)")
        folder = self._prep_folder(job)
        target = self._workspace.path(job.options['output_dir'])
        try:
            job.files = self._workspace.keep_prepared(
                with_files(job.files, PreparedFiles, self._workspace.path),
                target)
        except OSError as e:
            raise Invalid(f"cannot keep the prepared files: {e}") from e
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        job.preview = False
        self._publish(job)
        return job

    def clear_previews(self) -> None:
        """
        Remove the folders of previews of prep left in the folders of
        data of the projects (e.g. by a server that did not close).
        """
        for project in self._workspace.projects():
            data = Path(self._workspace.path(project), 'data')
            for folder in data.glob('.prep-*'):
                shutil.rmtree(folder, ignore_errors=True)

    async def close(self) -> None:
        """
        Cancel the queued jobs, stop the running ones, and remove the
        previews not kept.
        """
        for job in list(self._queue):
            self.stop(job.id)
        for id_ in list(self._processes):
            self.stop(id_)
        await asyncio.gather(*self._running)
        for job in self._jobs.values():
            if job.preview:
                shutil.rmtree(self._prep_folder(job), ignore_errors=True)

    def _start_queued(self) -> None:
        """
        Start the queued jobs that there is room for: as many as the
        executor runs at once and, beside them, one of prep, which is
        short (data are prepared while a fit runs for hours).
        """
        for job in list(self._queue):
            prepares = job.task in _PREPARE
            running = sum(
                (other.task in _PREPARE) == prepares
                for other in self._running.values())
            if running < (1 if prepares else self._executor.capacity):
                self._queue.remove(job)
                task = asyncio.create_task(self._run(job))
                self._running[task] = job
                task.add_done_callback(self._ended)

    def _ended(self, task: asyncio.Task[None]) -> None:
        """Start the next jobs when one ends."""
        del self._running[task]
        self._start_queued()

    async def _run(self, job: Job) -> None:
        """Run a job, and follow its run until it ends."""
        try:
            options = self._prepare(job)
            process = await self._executor.start(
                job.task, options, self._workspace.root)
        except (Invalid, OSError) as e:
            job.state, job.ended, job.output = 'failed', _now(), str(e)
            self._publish(job)
            return
        self._processes[job.id] = process
        job.state, job.started = 'running', _now()
        self._publish(job)
        # Prep makes no run to watch
        watching = asyncio.create_task(self._watch(job)) if job.run else None
        job.status = await process.wait()
        if watching is not None:
            watching.cancel()
        del self._processes[job.id]
        job.output = process.output()
        job.state = 'stopped' if job.id in self._stopping \
            else 'complete' if job.status == 0 else 'failed'
        if job.state == 'failed' and job.status < 0:
            job.output = f'{job.output}\n{_killed(-job.status)}'.lstrip()
        if job.task in _PREPARE:
            self._keep_prepared(job, options, process.result())
        job.ended = _now()
        self._publish(job)

    def _prepare(self, job: Job) -> dict[str, Any]:
        """
        Return the options of the task of a job, with absolute paths,
        and set its run: for a task that makes a run, a new folder (by
        default in the runs of its setup; see gbkfit.project), which the
        task writes into. Prep writes into a folder of its own, in the
        folder of its output_dir.

        Raises
        ------
        Invalid
            If the configuration is not a setup of a project and the
            options give no folder, or the folder cannot be made, or an
            option of prep is not one (see _prep_options).
        """
        options = dict(job.options)
        if job.task in _PREPARE:
            options = self._prep_options(job.task, options)
            # Prep writes into a folder of its own, whose files are
            # kept as it ends; see _keep_prepared
            return options | dict(
                output_dir=str(self._prep_folder(job)),
                if_exists='overwrite')
        if job.task in _CONTINUE_RUN:
            options['output_dir'] = self._workspace.path(options['output_dir'])
            job.run = self._workspace.relative(options['output_dir'])
            set_paused(options['output_dir'], False)
            return options
        config = self._workspace.path(options['config'])
        folder = options.get('output_dir')
        try:
            path = _setup_runs(config) if folder is None \
                else gbkfit.outputs.make_directory(
                    self._workspace.path(folder),
                    options.get('if_exists', 'unique'))
        except OSError as e:
            raise Invalid(f"cannot make the folder of the run: {e}") from e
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

    def _prep_options(
            self, task: str, options: Mapping[str, Any]
    ) -> dict[str, Any]:
        """
        Return the options of a task of prep as it takes them, each
        checked against the annotation of its option (the task fails
        otherwise only where it uses it): the files of data they name
        (paths relative to the workspace, or a path and where the data
        are in it, {file, hdu}; see DataFile) absolute.

        Raises
        ------
        Invalid
            If an option is not of its type, or names a file out of the
            workspace.
        """
        types = option_types(gbkfit.tasks.task_function(task))
        checked = {}
        for key, value in options.items():
            # (an option the task does not take is the task's error)
            type_ = types.get(key)
            if type_ is not None:
                value = self._prep_option(key, value, type_)
            checked[key] = value
        return checked

    def _prep_option(self, key: str, value: Any, type_: Any) -> Any:
        """
        Return an option of prep of an annotation (see _prep_options).
        """
        try:
            if any(leaf.kind == 'file'
                   for leaf in config_leaves(value, type_)):
                value = from_config(
                    with_files(value, type_, self._workspace.path), type_)
            problem = type_problem(value, type_)
        except ConfigError as e:
            problem = str(e)
        if problem:
            raise Invalid(f"{key}: {problem}")
        return value

    def _keep_prepared(
            self, job: Job, options: dict[str, Any],
            files: PreparedFiles | None
    ) -> None:
        """
        Keep the files that a complete job of prep wrote (files, as it
        returned them) in a folder of its own (see _prepare: its
        options) into that of its option output_dir, as imported files
        are kept, with the record of how they were prepared
        (see Workspace.keep_prepared), as its files, and remove its
        folder; of a preview, its files stay in its folder (see keep),
        and the older previews of that output_dir go.
        """
        folder = options['output_dir']
        previewed = False
        try:
            if job.state == 'complete' and job.preview:
                job.files = with_files(
                    files, PreparedFiles, self._workspace.relative)
                previewed = True
                self._prune_previews(job)
            elif job.state == 'complete':
                job.files = self._workspace.keep_prepared(
                    files, self._workspace.path(job.options['output_dir']))
        except (Invalid, OSError) as e:
            job.state = 'failed'
            job.output += f"\ncannot keep the prepared files: {e}"
        finally:
            if not previewed:
                shutil.rmtree(folder, ignore_errors=True)

    def _prune_previews(self, job: Job) -> None:
        """
        Remove the files of the previews of the output_dir of a preview
        that has just ended, but the newest (_PREVIEWS, with it).
        """
        others = sorted(
            (other for other in self._jobs.values()
             if other is not job and other.preview and other.files is not None
             and other.options['output_dir'] == job.options['output_dir']),
            key=lambda other: other.ended or '', reverse=True)
        for other in others[_PREVIEWS - 1:]:
            shutil.rmtree(self._prep_folder(other), ignore_errors=True)
            other.files = None
            self._publish(other)

    def _prep_folder(self, job: Job) -> Path:
        """
        Return the folder of its own that a job of prep writes into.
        """
        return Path(self._workspace.path(job.options['output_dir'])) \
            / f'.prep-{job.id}'

    async def _watch(self, job: Job) -> None:
        """
        Publish the changes of the run of a running job: of its
        manifest, and the new reports of its progress.
        """
        path = self._workspace.path(job.run)
        updated, offset = None, _progress_size(path)
        while True:
            await asyncio.sleep(_POLL)
            try:
                run = gbkfit.outputs.open(path)
            except ValueError:
                continue
            if run.updated != updated:
                updated = run.updated
                self._events.publish('run', dict(
                    job=job.id, run=job.run, status=run.state,
                    updated=run.updated))
            for product in run.products('progress'):
                offset = self._publish_progress(
                    job, run.filename(product), offset)

    def _publish_progress(self, job: Job, filename: str, offset: int) -> int:
        """
        Publish the reports of progress of a file (JSON lines) after an
        offset; return the offset after the last whole line. A run that
        goes on writes its file anew: a shorter one is read from its
        start.
        """
        if os.path.getsize(filename) < offset:
            offset = 0
        with open(filename, 'rb') as f:
            f.seek(offset)
            text = f.read()
        end = text.rfind(b'\n') + 1
        for line in text[:end].splitlines():
            self._events.publish('progress', dict(
                job=job.id, report=json.loads(line)))
        return offset + end

    def _publish(self, job: Job) -> None:
        """Publish the state of a job."""
        self._events.publish('job', job.info())


def _progress_size(path: str) -> int:
    """
    Return the size of the reports of progress that the run in a folder
    has (bytes): those of before, of a run that goes on; 0 of a new one.
    """
    try:
        run = gbkfit.outputs.open(path)
    except ValueError:
        return 0
    return max((
        os.path.getsize(run.filename(product))
        for product in run.products('progress')), default=0)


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
    if name is None:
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
