"""
The runs that are running in the workspace, whoever started them (a job
of the server, the command line, a script): each says so itself, in the
manifest of its folder (see gbkfit.outputs), which is where they are
followed.
"""

import asyncio
import dataclasses
import math
import os
import time
from typing import Any, Literal

from pydantic import BaseModel

import gbkfit.outputs
import gbkfit.project
from gbkfit_server.background import Repeated
from gbkfit_server.errors import Invalid
from gbkfit_server.events import Events
from gbkfit_server.model import Model, Options
from gbkfit_server.workspace.project_runs import describe_run
from gbkfit_server.workspace.run_folders import run_status, set_paused
from gbkfit_server.workspace.workspace import Workspace

from .jobs import Jobs
from .progress import ReportFile


__all__ = [
    'RunReported',
    'RunStatusChanged',
    'RunWatch',
    'RunningInfo',
    'RunningRun'
]


# How often the runs that are running are read, and how often the
# others are looked at, for those that started since (seconds)
_READ = 0.5
_LOOK = 3.0


class RunningInfo(BaseModel):
    """
    A run that is running: its folder, when it was created, and the last
    report of its progress (of a fit; null before its first).
    """
    run: str
    created: str
    report: dict[str, Any] | None


class RunStatusChanged(Model):
    """The manifest of a run changed."""
    type: Literal['run-status'] = 'run-status'
    run: str
    status: str | None
    """null: it was deleted as it ran."""


class RunReported(Model):
    """A fit that is running reported its progress."""
    type: Literal['report'] = 'report'
    run: str
    report: Options


@dataclasses.dataclass
class RunningRun:
    """
    A run that is running: its folder (relative to the workspace), when
    it was created (ISO 8601, UTC), and the last report of its progress
    (of a fit, see gbkfit.tasks.fit; None before its first).
    """
    run: str
    created: str
    report: dict[str, Any] | None = None


@dataclasses.dataclass
class _Seen:
    """
    A run as it was last read: when its manifest was written (ns),
    whether it was running, and the reports of its progress (None: it
    had none yet).
    """
    written: int | None
    running: bool
    reports: ReportFile | None = None


class RunWatch:
    """
    What follows, in its block, the runs of the projects that are
    watched (see watch), and those of the jobs of the server.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    jobs : Jobs
        The jobs of the server.
    events : Events
        Where the events of the runs go (see RunStatusChanged and
        RunReported).
    """

    def __init__(self, workspace: Workspace, jobs: Jobs, events: Events):
        self._workspace = workspace
        self._jobs = jobs
        self._events = events
        # The projects watched, each with whether its runs were looked
        # at, and when they last were; the runs as last read, by folder;
        # and those running
        self._projects: dict[str, bool] = {}
        self._looked = -math.inf
        self._seen: dict[str, _Seen] = {}
        self._running: dict[str, RunningRun] = {}
        self._following = Repeated(
            self._follow, _READ, "following the runs")

    async def __aenter__(self) -> RunWatch:
        await self._following.__aenter__()
        return self

    async def __aexit__(self, *error: object) -> None:
        # The runs go on
        await self._following.__aexit__(*error)

    def watch(self, project: str) -> None:
        """Follow the runs of a project too, from now on."""
        self._projects.setdefault(self._workspace.path(project), False)

    def running(self) -> list[RunningRun]:
        """Return the runs that are running, the oldest first."""
        return sorted(self._running.values(), key=lambda run: run.created)

    def stop(self, run: str, pause: bool = False) -> None:
        """
        Interrupt a run (its folder, relative to the workspace), as
        Ctrl-C does (e.g. a fit ends with its best so far). With pause,
        it is then paused: it waits for what resumes it, or for the end
        of its pause (see end_pause).

        Raises
        ------
        NotFound
            If the folder is not a run.
        Invalid
            If it is not running, or not on this machine.
        """
        info = describe_run(self._workspace, run)
        run, path = info['path'], self._workspace.path(run)
        if info['status'] != 'running':
            raise Invalid(f"the run '{run}' is not running")
        set_paused(path, pause)
        # Of a job, by what runs it, which knows how (see Executor)
        job = next((
            job for job in self._jobs.all()
            if job.run == run and job.state == 'running'), None)
        try:
            if job is not None:
                self._jobs.stop(job.id)
            else:
                gbkfit.outputs.open(path).interrupt()
        except RuntimeError as e:
            set_paused(path, False)
            raise Invalid(str(e)) from e

    def end_pause(self, run: str) -> None:
        """
        End the pause of a run (its folder, relative to the workspace),
        which is then stopped.

        Raises
        ------
        NotFound
            If the folder is not a run.
        """
        run = describe_run(self._workspace, run)['path']
        set_paused(self._workspace.path(run), False)
        self._events.publish(RunStatusChanged(
            run=run, status=describe_run(self._workspace, run)['status']))

    async def _follow(self) -> None:
        """Read once what changed of the runs, and publish it."""
        runs = {self._workspace.path(run) for run in self._running} | {
            self._workspace.path(job.run) for job in self._jobs.all()
            if job.state == 'running' and job.run is not None}
        if (time.monotonic() - self._looked >= _LOOK
                or not all(self._projects.values())):
            self._looked = time.monotonic()
            runs |= await asyncio.to_thread(self._changed)
        for run in runs:
            for event in await asyncio.to_thread(self._read, run):
                self._events.publish(event)

    def _changed(self) -> set[str]:
        """
        Return the runs of the projects watched whose manifests changed
        since they were read. The runs of a project not looked at yet
        that have ended are taken as read.
        """
        changed = set()
        for project, known in list(self._projects.items()):
            try:
                runs = gbkfit.project.open(project).runs()
            except ValueError:  # Moved or deleted
                del self._projects[project]
                continue
            except OSError:  # Not reached now (e.g. a network disk)
                continue
            for run in runs:
                written = _written(run.path)
                seen = self._seen.get(run.path)
                if written is None or seen and seen.written == written:
                    continue
                if known or _state(run.path) == 'running':
                    changed.add(run.path)
                else:
                    self._seen[run.path] = _Seen(written, False)
            self._projects[project] = True
        return changed

    def _read(self, path: str) -> list[Model]:
        """
        Read the run in a folder, and return the events of what changed.
        """
        name = self._workspace.relative(path)
        written = _written(path)
        try:
            run = gbkfit.outputs.open(path)
        except ValueError:
            # Of a job that has not written it yet, or deleted
            if self._running.pop(name, None) is None:
                return []
            return [RunStatusChanged(run=name, status=None)]
        seen = self._seen.get(path)
        now = _Seen(
            written, run.state == 'running',
            _report_file(run) if seen is None or seen.reports is None
            else seen.reports)
        if now.running and seen is not None and not seen.running:
            # It goes on: its reports until now are of before, and it is
            # no longer paused
            if now.reports is not None:
                now.reports.latest()
            set_paused(path, False)
        self._seen[path] = now
        events: list[Model] = []
        if seen is None or (now.written, now.running) \
                != (seen.written, seen.running):
            events.append(RunStatusChanged(run=name, status=run_status(run)))
        if not now.running:
            self._running.pop(name, None)
            return events
        report = None if now.reports is None else now.reports.latest()
        if report is not None:
            events.append(RunReported(run=name, report=report))
        elif name in self._running:
            report = self._running[name].report
        self._running[name] = RunningRun(name, run.created, report)
        return events


def _written(path: str) -> int | None:
    """
    Return when the manifest of the run in a folder was written (ns);
    None if it has none.
    """
    try:
        return os.stat(
            os.path.join(path, gbkfit.outputs.MANIFEST)).st_mtime_ns
    except OSError:
        return None


def _state(path: str) -> str | None:
    """Return the state of the run in a folder; None if it has none."""
    try:
        return gbkfit.outputs.open(path).state
    except ValueError:
        return None


def _report_file(run: gbkfit.outputs.Run) -> ReportFile | None:
    """
    Return the reports of the progress of a run; None if it has none.
    """
    products = run.products('progress')
    return ReportFile(run.filename(products[0])) if products else None
