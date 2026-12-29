"""
Work that several clients ask for at once, and that is done once
(see SharedWork).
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


# What waits until a client goes away
type Gone = Callable[[], Awaitable[None]]


class _Files(Protocol):
    def are_current(self) -> bool:
        """Check whether every file is as it was read."""
        ...


class MadeOfFiles(Protocol):
    """What was made of files, which can have changed since."""

    @property
    def files(self) -> _Files:
        """These files (see FileStates)."""
        ...


@dataclasses.dataclass(eq=False)
class _Work[Result]:
    """
    Something being done, how many wait for it, and what tells that none
    does any more.
    """
    task: asyncio.Task[Result]
    left: asyncio.Event
    waiting: int = 0


class SharedWork[Result: MadeOfFiles]:
    """
    Works by what they are of: one that is asked for again while it is
    done is done once, for all that wait for it, and is told that its
    client is gone once the last of them is. Each client gets a result
    of the files as they are once it asks: the work is done again for
    those that joined it, if a file changed since it was read.
    """

    def __init__(self) -> None:
        self._works: dict[Hashable, _Work[Result]] = {}

    async def result(
            self, key: Hashable, start: Callable[[Gone], Awaitable[Result]],
            gone: Gone
    ) -> Result:
        """
        Return the result of a work, started unless it is being done.

        Parameters
        ----------
        key : Hashable
            What it is of.
        start : Callable
            What does it, given what waits until no client is left.
        gone : Gone
            What waits until the client of this call goes away.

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
        Return the result of a work, whatever became of its files
        (see result).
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
        """Start a work."""
        left = asyncio.Event()

        async def gone() -> None:
            await left.wait()

        async def work() -> Result:
            return await start(gone)

        def end(task: asyncio.Task[Result]) -> None:
            if (ended := self._works.get(key)) and ended.task is task:
                del self._works[key]
            if not task.cancelled():
                # Read, so that one that no client is left to hear of is
                # not told as lost
                task.exception()

        task = asyncio.create_task(work())
        task.add_done_callback(end)
        return _Work(task, left)
