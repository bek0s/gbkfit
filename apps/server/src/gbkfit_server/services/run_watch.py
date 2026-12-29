"""
The runs that are running in the workspace, whoever started them (a job
of the server, the command line, a script): each says so itself, in the
manifest of its folder (see gbkfit.outputs), which is where they are
followed.
"""

import asyncio
import contextlib
import dataclasses
import json
import math
import os
import time
from collections.abc import Iterable
from typing import Any

import gbkfit.outputs
import gbkfit.project

from .errors import Invalid
from .events import Event, Events
from .jobs import Jobs
from .runs import run_status, set_paused
from .workspace import Workspace


__all__ = [
    'RunWatch',
    'RunningRun'
]


# How often the runs that are running are read, and how often the
# others are looked at, for those that started since (seconds)
_READ = 0.5
_LOOK = 3.0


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
    whether it was running, and how much of the reports of its progress
    were read (bytes).
    """
    written: int | None
    running: bool
    offset: int = 0


class RunWatch:
    """
    Follow the runs of the projects that are watched (see watch), and
    those of the jobs of the server.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    jobs : Jobs
        The jobs of the server.
    events : Events
        Where the events of the runs go: 'run' (its folder and its
        status, as its manifest changes) and 'progress' (its folder, and
        the last report of the progress of a fit that is running).
    """

    def __init__(self, workspace: Workspace, jobs: Jobs, events: Events):
        self._workspace = workspace
        self._jobs = jobs
        self._events = events
        # The projects watched, each with whether its runs were looked
        # at; the runs as last read, by folder; and those running
        self._projects: dict[str, bool] = {}
        self._seen: dict[str, _Seen] = {}
        self._running: dict[str, RunningRun] = {}
        self._watching: asyncio.Task[None] | None = None

    def start(self) -> None:
        """Start to follow the runs."""
        self._watching = asyncio.create_task(self._watch())

    async def close(self) -> None:
        """Stop following them; they go on."""
        if self._watching is not None:
            self._watching.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._watching

    def watch(self, project: str) -> None:
        """Follow the runs of a project too, from now on."""
        self._projects.setdefault(self._workspace.path(project), False)

    def list(self) -> list[RunningRun]:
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
        info = self._workspace.run(run)
        run, path = info['path'], self._workspace.path(run)
        if info['status'] != 'running':
            raise Invalid(f"the run '{run}' is not running")
        set_paused(path, pause)
        # Of a job, by what runs it, which knows how (see Executor)
        job = next((
            job for job in self._jobs.list()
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
        run = self._workspace.run(run)['path']
        set_paused(self._workspace.path(run), False)
        self._events.publish('run', dict(
            run=run, status=self._workspace.run(run)['status']))

    async def _watch(self) -> None:
        """Follow the runs, until cancelled."""
        looked = -math.inf
        while True:
            runs = {self._workspace.path(run) for run in self._running} | {
                self._workspace.path(job.run) for job in self._jobs.list()
                if job.state == 'running' and job.run is not None}
            if (time.monotonic() - looked >= _LOOK
                    or not all(self._projects.values())):
                looked = time.monotonic()
                runs |= await asyncio.to_thread(self._changed)
            for event in await asyncio.to_thread(self._read, runs):
                self._events.publish(*event)
            await asyncio.sleep(_READ)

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

    def _read(self, runs: Iterable[str]) -> list[Event]:
        """Read some runs, and return the events of what changed."""
        events = []
        running = dict(self._running)
        for path in runs:
            name = self._workspace.relative(path)
            written = _written(path)
            try:
                run = gbkfit.outputs.open(path)
            except ValueError:
                # Of a job that has not written it yet, or deleted
                if running.pop(name, None) is not None:
                    events.append(Event('run', dict(run=name, status=None)))
                continue
            seen = self._seen.get(path)
            now = _Seen(written, run.state == 'running')
            if now.running and seen is not None:
                now.offset = seen.offset
                if not seen.running:
                    # It goes on: its reports until now are of before,
                    # and it is no longer paused
                    now.offset = _size(_progress_file(run))
                    set_paused(path, False)
            if (seen is None or now.written != seen.written
                    or now.running != seen.running):
                events.append(Event(
                    'run', dict(run=name, status=run_status(run))))
            if now.running:
                report, now.offset = _last_report(
                    _progress_file(run), now.offset)
                if report is not None:
                    events.append(Event(
                        'progress', dict(run=name, report=report)))
                elif name in running:
                    report = running[name].report
                running[name] = RunningRun(name, run.created, report)
            else:
                running.pop(name, None)
            self._seen[path] = now
        self._running = running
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


def _progress_file(run: gbkfit.outputs.Run) -> str | None:
    """
    Return the file of the reports of the progress of a run (JSON
    lines); None if it has none.
    """
    products = run.products('progress')
    return run.filename(products[0]) if products else None


def _size(filename: str | None) -> int:
    """Return the size of a file (bytes), 0 of none."""
    try:
        return 0 if filename is None else os.path.getsize(filename)
    except OSError:
        return 0


def _last_report(
        filename: str | None, offset: int
) -> tuple[dict[str, Any] | None, int]:
    """
    Return the last report of a file of reports (JSON lines) after an
    offset (None if there is none yet), and the offset after it. A run
    that goes on writes its file anew: a shorter one is read from its
    start.
    """
    if _size(filename) < offset:
        offset = 0
    try:
        with open(filename or os.devnull, 'rb') as f:
            f.seek(offset)
            text = f.read()
    except OSError:
        return None, offset
    # (the last line can be half written)
    lines = text[:text.rfind(b'\n') + 1].splitlines()
    return (
        json.loads(lines[-1]) if lines else None,
        offset + text.rfind(b'\n') + 1)
