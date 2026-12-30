"""
Workers: Python processes that answer requests of the server, one at a
time. While a worker works, it tells the server which stage it reaches.

This module has both ends of the connection. The server uses
WorkerProcess. The module that runs in the process uses WorkerChannel:

    channel = WorkerChannel()
    ...  # the imports of the module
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
from gbkfit_server.errors import Failed, Invalid, ServiceError

from . import messages
from .module import ModuleProcess


__all__ = [
    'WorkerChannel',
    'WorkerEnded',
    'WorkerProcess'
]


_log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class _Ready:
    """The message that a worker is ready for requests."""


@dataclasses.dataclass(frozen=True)
class _Stage:
    """The message that the work on a request reached a stage."""
    name: str


@dataclasses.dataclass(frozen=True)
class _Answer:
    """The message with the answer of a request."""
    value: Any


@dataclasses.dataclass(frozen=True)
class _Error:
    """
    The message that a request has no answer, with the error. If the
    error is a mistake of the code, the message has the traceback.
    """
    error: ServiceError
    traceback: str = ''


class WorkerEnded(Exception):
    """The process of a worker ended. The message is the log."""


class WorkerProcess:
    """
    A worker, as the server sees it (see start).

    Parameters
    ----------
    process : ModuleProcess
        The process of the worker, which has a pipe as stdout.
    """

    def __init__(self, process: ModuleProcess):
        assert process.stdout is not None
        self._process = process
        self._stdout = process.stdout

    @classmethod
    async def start(cls, module: str, *args: str, cwd: str) -> WorkerProcess:
        """
        Start a module as a worker, with its arguments, in the folder
        cwd. Return the worker when it is ready for requests.

        Raises
        ------
        WorkerEnded
            If the process ends before it is ready.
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
        """The number of the process."""
        return self._process.pid

    @property
    def has_ended(self) -> bool:
        """Whether the process has ended."""
        return self._process.has_ended

    async def ask(self, request: Any, tell: Callable[[str], None]) -> Any:
        """
        Send a request to the worker, and return the answer.

        Do not cancel this call: the worker would still answer, and the
        next request would get the wrong answer. Use kill to end the
        work.

        Parameters
        ----------
        request
            The request, any object that can be pickled.
        tell : Callable
            A function that is called with the name of each stage that
            the work reaches.

        Raises
        ------
        ServiceError
            If the worker refuses the request.
        Failed
            If the code of the worker fails. The traceback is logged.
        WorkerEnded
            If the process ends before it answers, e.g. because it was
            killed.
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
        End the process at once. A softer way does not exist, because
        native code cannot be interrupted.
        """
        self._process.kill()

    async def end(self) -> None:
        """End the process, and wait until it has ended."""
        self.kill()
        await self._process.wait()

    async def _receive(self) -> Any:
        """
        Return the next message of the worker.

        Raises
        ------
        WorkerEnded
            If the process ends before it sends one.
        """
        try:
            return await messages.read_async(self._stdout)
        except (EOFError, ConnectionError):
            raise await self._ended() from None

    async def _ended(self) -> WorkerEnded:
        """Wait until the process has ended, and return the error."""
        await self._process.wait()
        return WorkerEnded(self._process.log())


class WorkerChannel:
    """
    The connection to the server, in the process of a worker.

    A module must make the channel before its other imports. From then
    on, stdout carries only the messages. Anything else that is printed
    goes to stderr.
    """

    def __init__(self) -> None:
        self._out = os.fdopen(os.dup(1), 'wb')
        os.dup2(2, 1)

    def requests(self) -> Iterator[Any]:
        """Yield the requests until the server closes the connection."""
        self._send(messages.encode(_Ready()))
        while True:
            try:
                yield messages.read(sys.stdin.buffer)
            except EOFError:
                return

    def tell(self, stage: str) -> None:
        """Tell the server which stage the work has reached."""
        self._send(messages.encode(_Stage(stage)))

    def answer(self, work: Callable[[], Any]) -> None:
        """Do the work of a request, and send its result or error."""
        try:
            message = messages.encode(_Answer(work()))
        except ServiceError as e:
            message = messages.encode(_Error(_known(e)))
        # A mistake of the code or of the library must not end the
        # worker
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
    """
    Return a refusal as an error of the module gbkfit_server.errors. The
    server cannot unpickle other classes, which only modules of the
    worker define (e.g. the error for a galaxy without light).
    """
    if isinstance(refusal, Invalid):
        return Invalid(str(refusal), refusal.problems)
    kind = next(
        each for each in type(refusal).__mro__
        if each.__module__ == ServiceError.__module__)
    return kind(str(refusal))
