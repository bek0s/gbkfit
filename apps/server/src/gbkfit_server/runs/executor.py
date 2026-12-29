"""
The executors of the runs and the preparations: they start the tasks of
the library (see gbkfit.tasks) in processes of their own, on this
machine (LocalExecutor) or elsewhere (e.g. a cluster, later).
"""

import asyncio
import json
import logging
import os
import signal
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple, Protocol

from gbkfit.config import error_message
from gbkfit_server.processes.module import ModuleProcess


__all__ = [
    'Ended',
    'Execution',
    'Executor',
    'LocalExecutor',
    'LocalProcess',
    'Process'
]


_log = logging.getLogger(__name__)

# What a task writes before a mistake of what it was given
_MISTAKE = 'error: '


class Process(Protocol):
    """The process of a task, which an executor started."""

    async def wait(self) -> int:
        """Wait for it to end; return its exit status."""
        ...

    def interrupt(self) -> None:
        """
        Interrupt it as Ctrl-C does (e.g. a fit ends with its best).
        """

    def output(self) -> str:
        """Return the end of its output (its log)."""
        ...

    def result(self) -> Any:
        """
        Return what the task returned (as JSON, see gbkfit.tasks), once
        it ended; None if it failed.
        """


class Executor(Protocol):
    """What starts the processes of the tasks."""

    @property
    def capacity(self) -> int:
        """The number of tasks it runs at once."""
        ...

    async def start(
            self, task: str, options: Mapping[str, Any], cwd: str
    ) -> Process:
        """Start a task with its options, in a folder."""
        ...


class Ended(NamedTuple):
    """
    How a task ended: why it failed (None: it did not), the last lines
    of what it wrote, and what it returned.
    """
    problem: str | None
    log_end: str
    result: Any


class Execution:
    """
    A task that an executor runs, which can be stopped at any time, also
    before it has a process.

    Parameters
    ----------
    executor : Executor
        What runs it.
    task : str
        The task (see gbkfit.tasks).
    options : Mapping
        Its options.
    cwd : str
        The folder it runs in.

    Attributes
    ----------
    is_stopped : bool
        Whether it was asked to stop.
    """

    def __init__(
            self, executor: Executor, task: str, options: Mapping[str, Any],
            cwd: str):
        self._executor = executor
        self._given = task, options, cwd
        self._process: Process | None = None
        self.is_stopped = False

    def stop(self) -> None:
        """
        Interrupt it as Ctrl-C does, or as soon as it has a process;
        once: at a second Ctrl-C a fit ends without its best so far.
        """
        if self._process is not None and not self.is_stopped:
            self._process.interrupt()
        self.is_stopped = True

    async def run(self) -> Ended:
        """Run it to its end, also if it cannot start."""
        try:
            process = await self._executor.start(*self._given)
        except OSError as e:
            return Ended(str(e), '', None)
        except Exception as e:  # noqa: BLE001
            _log.exception("the task %s could not start", self._given[0])
            return Ended(error_message(e), '', None)
        self._process = process
        if self.is_stopped:
            process.interrupt()
        status = await process.wait()
        output = process.output()
        problem = None if status == 0 \
            else _killed(-status) if status < 0 else _reason_of(output)
        return Ended(problem, output, process.result())


def _reason_of(log: str) -> str:
    """
    Return why a task failed, of the end of its log: what it says of
    each mistake of what it was given (see
    gbkfit.tasks.exit_on_user_errors), or else its last line, which is
    that of a traceback.
    """
    lines = [line for line in log.splitlines() if line.strip()]
    mistakes = [
        line.removeprefix(_MISTAKE) for line in lines
        if line.startswith(_MISTAKE)]
    return '\n'.join(mistakes or lines[-1:]) or "it failed without a word"


def _killed(number: int) -> str:
    """
    Return what is known of a process that a signal of a number ended,
    which itself says nothing.
    """
    name = signal.Signals(number).name
    if name == 'SIGKILL':
        return f"killed by the system ({name}): most often, out of memory"
    return f"ended by the system ({name})"


class LocalProcess:
    """
    The process of a task on this machine (see LocalExecutor), and the
    file it writes what the task returns to (removed as it ends).
    """

    def __init__(self, process: ModuleProcess, result_file: str):
        self._process = process
        self._result_file = result_file
        self._result: Any = None

    async def wait(self) -> int:
        status = await self._process.wait()
        self._result = await asyncio.to_thread(self._take_result)
        return status

    def _take_result(self) -> Any:
        """Read what the task returned, and remove its file."""
        file = Path(self._result_file)
        try:
            text = file.read_text(encoding='utf-8')
        finally:
            file.unlink()
        # Empty if the task failed
        return json.loads(text) if text else None

    def interrupt(self) -> None:
        self._process.interrupt()

    def output(self) -> str:
        return self._process.log()

    def result(self) -> Any:
        return self._result


class LocalExecutor:
    """
    Run tasks on this machine (python -m gbkfit.tasks), a number of them
    at once, each on the devices that its configuration names
    (see devices).

    Parameters
    ----------
    capacity : int
        The number of tasks at once.
    """

    def __init__(self, capacity: int = 1):
        self._capacity = capacity

    @property
    def capacity(self) -> int:
        return self._capacity

    async def start(
            self, task: str, options: Mapping[str, Any], cwd: str
    ) -> LocalProcess:
        # Where the task writes what it returns (see LocalProcess)
        fd, result_file = tempfile.mkstemp(
            prefix='gbkfit-task-', suffix='.json')
        os.close(fd)
        try:
            process = await ModuleProcess.start(
                'gbkfit.tasks', '--result', result_file, task, '-', cwd=cwd)
        except OSError:
            os.remove(result_file)
            raise
        # Closed once the task has read all of it
        process.stdin.write(json.dumps(options).encode())
        process.stdin.close()
        return LocalProcess(process, result_file)
