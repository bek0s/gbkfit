"""Python modules that run in processes of their own (python -m)."""

import asyncio
import collections
import signal
import sys


__all__ = [
    'ModuleProcess'
]


# The last lines of its log that are kept, for its errors
_LINES = 200


class ModuleProcess:
    """
    A Python module that runs in a process of its own (see start).

    Parameters
    ----------
    process : asyncio.subprocess.Process
        The process, with pipes for its stdin and its stderr (its log).

    Attributes
    ----------
    stdin : asyncio.StreamWriter
    stdout : asyncio.StreamReader or None
        None if it is not read.
    """

    def __init__(self, process: asyncio.subprocess.Process):
        assert process.stdin is not None and process.stderr is not None
        self.stdin = process.stdin
        self.stdout = process.stdout
        self._process = process
        self._log: collections.deque[str] = collections.deque(maxlen=_LINES)
        self._logging = asyncio.create_task(self._read_log(process.stderr))

    @classmethod
    async def start(
            cls, module: str, *args: str, cwd: str,
            stdout: int = asyncio.subprocess.DEVNULL
    ) -> ModuleProcess:
        """
        Start a module with its arguments, in a folder. It is in a
        session of its own: the Ctrl-C of the terminal of the server is
        not for it.
        """
        return cls(await asyncio.create_subprocess_exec(
            sys.executable, '-m', module, *args, cwd=cwd,
            stdin=asyncio.subprocess.PIPE, stdout=stdout,
            stderr=asyncio.subprocess.PIPE, start_new_session=True))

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
        return ''.join(self._log)

    def interrupt(self) -> None:
        """Interrupt it, as Ctrl-C does, unless it has ended."""
        if not self.has_ended:
            self._process.send_signal(signal.SIGINT)

    def kill(self) -> None:
        """End it at once, unless it has ended."""
        if not self.has_ended:
            self._process.kill()

    async def wait(self) -> int:
        """Wait for its end, and that of its log; return its status."""
        status = await self._process.wait()
        await self._logging
        return status

    async def _read_log(self, stream: asyncio.StreamReader) -> None:
        """Read its log to its end."""
        async for line in stream:
            self._log.append(line.decode(errors='replace'))
