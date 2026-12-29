"""
The executors of the jobs: they start the tasks of the library
(see gbkfit.tasks) in processes of their own, on this machine
(LocalExecutor) or elsewhere (e.g. a cluster, later).
"""

import asyncio
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from gbkfit_server.processes.module import ModuleProcess


__all__ = [
    'Executor',
    'LocalExecutor',
    'LocalProcess',
    'Process'
]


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
