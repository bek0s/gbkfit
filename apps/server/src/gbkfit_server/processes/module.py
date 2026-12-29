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


# The last lines of its log that are read, for its errors, and the most
# of its end that they are looked for in (bytes)
_LINES = 200
_LOG_END = 1 << 16


class ModuleProcess:
    """
    A Python module that runs in a process of its own (see start).

    Parameters
    ----------
    process : asyncio.subprocess.Process
        The process, with a pipe for its stdin.
    log : file
        What its stderr (its log) is written to.

    Attributes
    ----------
    stdin : asyncio.StreamWriter
    stdout : asyncio.StreamReader or None
        None if it is not read.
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
        Start a module with its arguments, in a folder. It does not
        depend on the server: it is in a session of its own, as the
        Ctrl-C of the terminal of the server is not for it, and it can
        write its log, to a file without a name, after the server is
        gone.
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
        """The id of the process."""
        return self._process.pid

    @property
    def has_ended(self) -> bool:
        """Whether it has ended."""
        return self._process.returncode is not None

    def log(self) -> str:
        """Return the last lines of its log."""
        if not self._log.closed:
            # Not by reading the file: the process writes where it is at
            log = self._log.fileno()
            start = max(0, os.fstat(log).st_size - _LOG_END)
            end = os.pread(log, _LOG_END, start).decode(errors='replace')
            self._log_end = ''.join(end.splitlines(keepends=True)[-_LINES:])
        return self._log_end

    def interrupt(self) -> None:
        """Interrupt it, as Ctrl-C does, unless it has ended."""
        if not self.has_ended:
            self._process.send_signal(signal.SIGINT)

    def kill(self) -> None:
        """End it at once, unless it has ended."""
        if not self.has_ended:
            self._process.kill()

    async def wait(self) -> int:
        """Wait for its end; return its status."""
        status = await self._process.wait()
        self.log()
        self._log.close()
        return status
