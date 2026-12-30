"""
Work that is done once although several clients ask for it at the same
time (see SharedWork).
"""

import asyncio
import dataclasses
from collections.abc import Awaitable, Callable, Hashable
from typing import Protocol

from gbkfit_server.errors import Cancelled


__all__ = [
    'Gone',
    'MadeOfFiles',
    'SharedWork'
]


# A function that waits until a client goes away
type Gone = Callable[[], Awaitable[None]]


class _Files(Protocol):
    def are_current(self) -> bool:
        """Return whether no file has changed since it was read."""
        ...


class MadeOfFiles(Protocol):
    """A result that was made from files."""

    @property
    def files(self) -> _Files:
        """The files, as they were when they were read."""
        ...


@dataclasses.dataclass(eq=False)
class _Work[Result]:
    """
    A work that is going on.

    Attributes
    ----------
    task : Task
        The asyncio task that does the work.
    left : Event
        The event that is set when no client waits for the work any
        more.
    waiting : int
        The number of clients that wait for the work.
    """
    task: asyncio.Task[Result]
    left: asyncio.Event
    waiting: int = 0


class SharedWork[Result: MadeOfFiles]:
    """
    The works that are going on, by their keys. If a client asks for a
    work that is going on already, the client joins it. The work can be
    given up only when all its clients have gone away.

    A client never gets a result of files that are older than its
    request. If a file changed after the work read it, the work is done
    again for the clients that joined it.
    """

    def __init__(self) -> None:
        self._works: dict[Hashable, _Work[Result]] = {}

    async def result(
            self, key: Hashable, start: Callable[[Gone], Awaitable[Result]],
            gone: Gone
    ) -> Result:
        """
        Return the result of a work. The work is started if it is not
        going on already.

        Parameters
        ----------
        key : Hashable
            The key of the work. Equal keys stand for the same work.
        start : Callable
            A function that does the work. Its argument is a function
            that waits until no client is left.
        gone : Gone
            A function that waits until the client of this call goes
            away.

        Raises
        ------
        Cancelled
            If the client of this call goes away.
        """
        while True:
            is_joined = key in self._works
            result = await self._result(key, start, gone)
            if not is_joined or result.files.are_current():
                return result

    async def _result(
            self, key: Hashable, start: Callable[[Gone], Awaitable[Result]],
            gone: Gone
    ) -> Result:
        """
        Return the result of a work (see result), also if its files have
        changed.
        """
        work = self._works.get(key)
        if work is None:
            work = self._works[key] = self._started(key, start)
        work.waiting += 1
        leaving = asyncio.ensure_future(gone())
        try:
            await asyncio.wait(
                {work.task, leaving}, return_when=asyncio.FIRST_COMPLETED)
            if not work.task.done():
                raise Cancelled("its client went away")
            return work.task.result()
        finally:
            leaving.cancel()
            work.waiting -= 1
            if work.waiting == 0:
                work.left.set()
                if self._works.get(key) is work:
                    del self._works[key]

    def _started(
            self, key: Hashable, start: Callable[[Gone], Awaitable[Result]]
    ) -> _Work[Result]:
        """Start a work, and return it."""
        left = asyncio.Event()

        async def gone() -> None:
            await left.wait()

        async def work() -> Result:
            return await start(gone)

        def end(task: asyncio.Task[Result]) -> None:
            if (ended := self._works.get(key)) and ended.task is task:
                del self._works[key]
            if not task.cancelled():
                # The error is read here, because asyncio logs an error
                # that nobody reads, e.g. if no client is left
                task.exception()

        task = asyncio.create_task(work())
        task.add_done_callback(end)
        return _Work(task, left)
