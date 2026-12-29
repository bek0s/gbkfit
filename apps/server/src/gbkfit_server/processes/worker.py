"""
Workers: Python processes that answer the requests of the server, one at
a time, and tell the stages that they reach meanwhile. Both ends are
here: WorkerProcess, of the server, and WorkerChannel, of the module
that runs in the process:

    channel = WorkerChannel()
    ...                             (its imports)
    for request in channel.requests():
        channel.answer(lambda: work(request))
"""

import asyncio
import dataclasses
import logging
import os
import sys
import traceback
from collections.abc import Callable, Iterator
from typing import Any

from gbkfit.config import error_message
from gbkfit_server.errors import (
    Failed,
    InUse,
    Invalid,
    NotFound,
    OtherFormat,
    ServiceError,
    Unavailable,
)

from . import messages
from .module import ModuleProcess


__all__ = [
    'WorkerChannel',
    'WorkerEnded',
    'WorkerProcess'
]


_log = logging.getLogger(__name__)

# The errors of a request that a worker answers with: of the classes
# that the server knows, not of its own (e.g. of a galaxy without light)
_REFUSALS = (Invalid, InUse, NotFound, OtherFormat, Unavailable)


@dataclasses.dataclass(frozen=True)
class _Ready:
    """A worker takes requests from now on."""


@dataclasses.dataclass(frozen=True)
class _Stage:
    """The answer of a request reached a stage."""
    name: str


@dataclasses.dataclass(frozen=True)
class _Answer:
    """The answer of a request."""
    value: Any


@dataclasses.dataclass(frozen=True)
class _Error:
    """
    A request that has no answer: why, and where, if it is a mistake of
    the code.
    """
    error: ServiceError
    traceback: str = ''


class WorkerEnded(Exception):
    """The process of a worker ended; the message is its log."""


class WorkerProcess:
    """
    A worker, for the server (see start).

    Parameters
    ----------
    process : ModuleProcess
        Its process, whose stdout is read.
    """

    def __init__(self, process: ModuleProcess):
        assert process.stdout is not None
        self._process = process
        self._stdout = process.stdout

    @classmethod
    async def start(cls, module: str, *args: str, cwd: str) -> WorkerProcess:
        """
        Start a module as a worker, with its arguments and in a folder,
        and return it once it takes requests.

        Raises
        ------
        WorkerEnded
            If it ends before.
        """
        worker = cls(await ModuleProcess.start(
            module, *args, cwd=cwd, stdout=asyncio.subprocess.PIPE))
        try:
            await worker._receive()
        except BaseException:
            await worker.end()
            raise
        return worker

    @property
    def pid(self) -> int:
        """The id of its process."""
        return self._process.pid

    @property
    def has_ended(self) -> bool:
        """Whether its process has ended."""
        return self._process.has_ended

    async def ask(self, request: Any, tell: Callable[[str], None]) -> Any:
        """
        Return the answer of a request, telling the stages it reaches.
        Not to be cancelled: the worker answers to the end, unless it is
        killed.

        Raises
        ------
        ServiceError
            If the request is refused (see _REFUSALS).
        Failed
            If answering it fails, which is logged with its traceback.
        WorkerEnded
            If the process ends before (e.g. it is killed).
        """
        try:
            self._process.stdin.writelines(messages.encode(request))
            await self._process.stdin.drain()
        except ConnectionError:
            raise await self._ended() from None
        while True:
            message = await self._receive()
            if isinstance(message, _Stage):
                tell(message.name)
            elif isinstance(message, _Error):
                if message.traceback:
                    _log.error("a worker failed\n%s", message.traceback)
                raise message.error
            else:
                return message.value

    def kill(self) -> None:
        """
        End its process at once: native code cannot be interrupted.
        """
        self._process.kill()

    async def end(self) -> None:
        """End its process, and wait until it has."""
        self.kill()
        await self._process.wait()

    async def _receive(self) -> Any:
        """
        Return its next message.

        Raises
        ------
        WorkerEnded
            If it ends before.
        """
        try:
            return await messages.read_async(self._stdout)
        except (EOFError, ConnectionError):
            raise await self._ended() from None

    async def _ended(self) -> WorkerEnded:
        """Return the error of its end, once its log has ended."""
        await self._process.wait()
        return WorkerEnded(self._process.log())


class WorkerChannel:
    """
    The other end of a worker, in its process. It is made before the
    imports of the module: from then on stdout carries the messages
    alone, and what else is written to it goes to stderr.
    """

    def __init__(self) -> None:
        self._out = os.fdopen(os.dup(1), 'wb')
        os.dup2(2, 1)

    def requests(self) -> Iterator[Any]:
        """Yield the requests, as they come, until there are no more."""
        self._send(messages.encode(_Ready()))
        while True:
            try:
                yield messages.read(sys.stdin.buffer)
            except EOFError:
                return

    def tell(self, stage: str) -> None:
        """Tell a stage that the answer of a request reached."""
        self._send(messages.encode(_Stage(stage)))

    def answer(self, work: Callable[[], Any]) -> None:
        """
        Answer a request with what a function returns, or its error.
        """
        try:
            message = messages.encode(_Answer(work()))
        except _REFUSALS as e:
            message = messages.encode(_Error(_known(e)))
        # A mistake of the code, or of the library: the worker goes on
        except Exception as e:  # noqa: BLE001
            message = messages.encode(_Error(
                Failed(error_message(e)), traceback.format_exc()))
        self._send(message)

    def _send(self, message: list[bytes | memoryview]) -> None:
        """Write a message."""
        for part in message:
            self._out.write(part)
        self._out.flush()


def _known(refusal: ServiceError) -> ServiceError:
    """Return a refusal as one of the classes that the server knows."""
    if isinstance(refusal, Invalid):
        return Invalid(str(refusal), refusal.problems)
    kind = next(each for each in _REFUSALS if isinstance(refusal, each))
    return kind(str(refusal))
