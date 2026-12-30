"""
The executors, which start the tasks of the library (see gbkfit.tasks)
in processes of their own. LocalExecutor starts them on this machine.
Another executor could start them elsewhere, e.g. on a cluster.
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

# What a task writes before the message of an error of the user
_MISTAKE = 'error: '


class Process(Protocol):
    """The process of a task."""

    async def wait(self) -> int:
        """Wait until the process ends, and return its exit status."""
        ...

    def interrupt(self) -> None:
        """
        Interrupt the process, as Ctrl-C does. A fit, for example, then
        ends with its best solution so far.
        """

    def output(self) -> str:
        """Return the last lines that the process wrote."""
        ...

    def result(self) -> Any:
        """
        Return the result of the task once the process has ended, as
        values of JSON (see gbkfit.tasks). Return None if the task
        failed.
        """


class Executor(Protocol):
    """An object that starts the processes of tasks."""

    @property
    def capacity(self) -> int:
        """How many tasks can run at once."""
        ...

    async def start(
            self, task: str, options: Mapping[str, Any], cwd: str
    ) -> Process:
        """Start a task with its options, in the folder cwd."""
        ...


class Ended(NamedTuple):
    """
    How a task ended.

    Attributes
    ----------
    problem : str or None
        Why the task failed; None if it did not fail.
    log_end : str
        The last lines that the process wrote.
    result
        The result of the task (see Process.result).
    """
    problem: str | None
    log_end: str
    result: Any


class Execution:
    """
    One execution of a task. It can be stopped at any time, also before
    it has a process.

    Parameters
    ----------
    executor : Executor
        The executor that starts the process.
    task : str
        The name of the task (see gbkfit.tasks).
    options : Mapping
        The options of the task.
    cwd : str
        The working directory of the process.

    Attributes
    ----------
    is_stopped : bool
        Whether the execution was asked to stop.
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
        Interrupt the process, as Ctrl-C does, or as soon as there is a
        process. A second call does nothing: a second Ctrl-C would end a
        fit without its best solution.
        """
        if self._process is not None and not self.is_stopped:
            self._process.interrupt()
        self.is_stopped = True

    async def run(self) -> Ended:
        """Run the task to its end, and return how it ended."""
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
    Return why a task failed, from the end of its log: the messages of
    all errors of the user (see gbkfit.tasks.exit_on_user_errors), or
    else the last line, which is the error of a traceback.
    """
    lines = [line for line in log.splitlines() if line.strip()]
    mistakes = [
        line.removeprefix(_MISTAKE) for line in lines
        if line.startswith(_MISTAKE)]
    return '\n'.join(mistakes or lines[-1:]) or "it failed without a word"


def _killed(number: int) -> str:
    """
    Return why a process ended that was killed by a signal, from the
    number of the signal. Such a process writes nothing itself.
    """
    name = signal.Signals(number).name
    if name == 'SIGKILL':
        return f"killed by the system ({name}): most often, out of memory"
    return f"ended by the system ({name})"


class LocalProcess:
    """
    The process of a task on this machine (see LocalExecutor). The task
    writes its result to a file, which is removed when the process ends.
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
        """Read the result of the task, and remove the file."""
        file = Path(self._result_file)
        try:
            text = file.read_text(encoding='utf-8')
        finally:
            file.unlink()
        # The file is empty if the task failed
        return json.loads(text) if text else None

    def interrupt(self) -> None:
        self._process.interrupt()

    def output(self) -> str:
        return self._process.log()

    def result(self) -> Any:
        return self._result


class LocalExecutor:
    """
    An executor that runs tasks on this machine, with
    `python -m gbkfit.tasks`. A task uses the devices that its own
    configuration names.

    Parameters
    ----------
    capacity : int
        How many tasks can run at once.
    """

    def __init__(self, capacity: int = 1):
        self._capacity = capacity

    @property
    def capacity(self) -> int:
        return self._capacity

    async def start(
            self, task: str, options: Mapping[str, Any], cwd: str
    ) -> LocalProcess:
        # The file for the result of the task (see LocalProcess)
        fd, result_file = tempfile.mkstemp(
            prefix='gbkfit-task-', suffix='.json')
        os.close(fd)
        try:
            process = await ModuleProcess.start(
                'gbkfit.tasks', '--result', result_file, task, '-', cwd=cwd)
        except OSError:
            os.remove(result_file)
            raise
        # The end of the input tells the task that it has all options
        process.stdin.write(json.dumps(options).encode())
        process.stdin.close()
        return LocalProcess(process, result_file)
