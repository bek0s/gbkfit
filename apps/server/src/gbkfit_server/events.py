"""
The events of the server, which its clients follow; and the one count of
what changes in it. Each event is a shape of the contract, beside what
it tells of: server.ServerEvent names them all.
"""

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Generator
from typing import Protocol

from gbkfit_server.model import Model


__all__ = [
    'Events',
    'Publisher'
]


class Publisher[Event](Protocol):
    """
    The events of the server, for what publishes some of them: of the
    types that it names, each of which the server has to have (see
    server.ServerEvent).
    """

    @property
    def order(self) -> int:
        """The last of the count of the changes."""
        ...

    def count(self) -> int:
        """Count one change more, and return its order."""
        ...

    def publish(self, event: Event) -> None:
        """Send an event to every subscriber."""
        ...


class Events[Event: Model]:
    """
    The events of the server, to each of its subscribers.

    Attributes
    ----------
    order : int
        The last of the count of the changes (see count), which starts
        at the time (ms): a server started anew goes on above all that
        the one before it told.
    """

    def __init__(self) -> None:
        self.order = time.time_ns() // 1_000_000
        self._queues: set[asyncio.Queue[Event]] = set()

    def count(self) -> int:
        """
        Count one change more, and return its order: of two of a thing,
        the higher is of the newer.
        """
        self.order += 1
        return self.order

    def publish(self, event: Event) -> None:
        """Send an event to every subscriber."""
        for queue in self._queues:
            queue.put_nowait(event)

    @contextlib.contextmanager
    def subscribed(self) -> Generator[AsyncIterator[Event]]:
        """
        Lend the events published in the block, as they come, until they
        end (see close).
        """
        queue: asyncio.Queue[Event] = asyncio.Queue()
        self._queues.add(queue)
        try:
            yield _taken(queue)
        finally:
            self._queues.discard(queue)

    def close(self) -> None:
        """End the events of every subscriber, once it has had them."""
        for queue in self._queues:
            queue.shutdown()
        self._queues.clear()


async def _taken[Event](
        queue: asyncio.Queue[Event]) -> AsyncIterator[Event]:
    """Yield what a queue gives, until it is shut down."""
    with contextlib.suppress(asyncio.QueueShutDown):
        while True:
            yield await queue.get()
