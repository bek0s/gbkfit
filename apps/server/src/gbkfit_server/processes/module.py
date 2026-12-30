"""Python modules that run in processes of their own (python -m)."""

import asyncio
import os
import signal
import sys
import tempfile
from typing import IO


__all__ = [
    'ModuleProcess'
]


# How many lines of the end of a log are returned, and how much of the
# end of the log is read to find them (bytes)
_LINES = 200
_LOG_END = 1 << 16


class ModuleProcess:
    """
    A Python module that runs in a process of its own (see start).

    Parameters
    ----------
    process : asyncio.subprocess.Process
        The process, which has a pipe as stdin.
    log : file
        The file that the stderr of the process is written to.

    Attributes
    ----------
    stdin : asyncio.StreamWriter
    stdout : asyncio.StreamReader or None
        None if the stdout is not read.
    """

    def __init__(self, process: asyncio.subprocess.Process, log: IO[bytes]):
        assert process.stdin is not None
        self.stdin = process.stdin
        self.stdout = process.stdout
        self._process = process
        self._log = log
        self._log_end = ''

    @classmethod
    async def start(
            cls, module: str, *args: str, cwd: str,
            stdout: int = asyncio.subprocess.DEVNULL
    ) -> ModuleProcess:
        """
        Start a module with its arguments, in the folder cwd.

        The process does not depend on the server. It has a session of
        its own, so that a Ctrl-C in the terminal of the server does not
        reach it. Its log goes to a file without a name, which the
        process can still write to after the server has ended.
        """
        log = tempfile.TemporaryFile()  # noqa: SIM115
        try:
            process = await asyncio.create_subprocess_exec(
                sys.executable, '-m', module, *args, cwd=cwd,
                stdin=asyncio.subprocess.PIPE, stdout=stdout, stderr=log,
                start_new_session=True)
        except BaseException:
            log.close()
            raise
        return cls(process, log)

    @property
    def pid(self) -> int:
        """The number of the process."""
        return self._process.pid

    @property
    def has_ended(self) -> bool:
        """Whether the process has ended."""
        return self._process.returncode is not None

    def log(self) -> str:
        """Return the last lines of the log."""
        if not self._log.closed:
            # The file is not read as usual, because that would move the
            # position at which the process writes
            log = self._log.fileno()
            start = max(0, os.fstat(log).st_size - _LOG_END)
            end = os.pread(log, _LOG_END, start).decode(errors='replace')
            self._log_end = ''.join(end.splitlines(keepends=True)[-_LINES:])
        return self._log_end

    def interrupt(self) -> None:
        """Interrupt the process, as Ctrl-C does."""
        if not self.has_ended:
            self._process.send_signal(signal.SIGINT)

    def kill(self) -> None:
        """End the process at once."""
        if not self.has_ended:
            self._process.kill()

    async def wait(self) -> int:
        """Wait until the process ends, and return its exit status."""
        status = await self._process.wait()
        self.log()
        self._log.close()
        return status
