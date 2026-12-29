"""
The executors of the jobs: they start the tasks of the library
(see gbkfit.tasks) in processes of their own, on this machine
(LocalExecutor) or elsewhere (e.g. a cluster, later).
"""

import asyncio
import collections
import json
import os
import signal
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol


__all__ = [
    'Executor',
    'LocalExecutor',
    'LocalProcess',
    'OutputTail',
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


class OutputTail:
    """
    The last lines of a stream (e.g. the stderr of a process), read
    while it lasts (see read).
    """

    def __init__(self, nlines: int = 200):
        self._lines: collections.deque[str] = collections.deque(
            maxlen=nlines)

    async def read(self, stream: asyncio.StreamReader) -> None:
        """Read a stream to its end."""
        async for line in stream:
            self._lines.append(line.decode(errors='replace'))

    def text(self) -> str:
        """Return the lines read."""
        return ''.join(self._lines)


class LocalProcess:
    """
    The process of a task on this machine (see LocalExecutor), and the
    file it writes what the task returns to (removed as it ends).
    """

    def __init__(
            self, process: asyncio.subprocess.Process, result_file: str):
        # The executor starts it with pipes for its stdin and stderr
        assert process.stderr is not None
        self._process = process
        self._result_file = result_file
        self._result: Any = None
        self._output = OutputTail()
        self._reading = asyncio.create_task(
            self._output.read(process.stderr))

    async def wait(self) -> int:
        status = await self._process.wait()
        await self._reading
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
        if self._process.returncode is None:
            self._process.send_signal(signal.SIGINT)

    def output(self) -> str:
        return self._output.text()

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
        # In a session of its own: the Ctrl-C of the server's terminal
        # is not the task's
        try:
            process = await asyncio.create_subprocess_exec(
                sys.executable, '-m', 'gbkfit.tasks', '--result',
                result_file, task, '-', cwd=cwd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE, start_new_session=True)
        except OSError:
            os.remove(result_file)
            raise
        assert process.stdin is not None
        # Closed once the task has read all of it
        process.stdin.write(json.dumps(options).encode())
        process.stdin.close()
        return LocalProcess(process, result_file)
