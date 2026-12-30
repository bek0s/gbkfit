"""
The events that the server sends to its clients (see Events). An event
is a shape of the contract, and is defined in the module that publishes
it. The type server.ServerEvent has all of them.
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
    The events of the server, as a module sees them that publishes
    events of some types. All these types must be in server.ServerEvent.
    """

    @property
    def order(self) -> int:
        """The order of the last change (see Events)."""
        ...

    def count(self) -> int:
        """Count a change, and return its order."""
        ...

    def publish(self, event: Event) -> None:
        """Send an event to all subscribers."""
        ...


class Events[Event: Model]:
    """
    The events of the server, and the count of all changes in it.

    Attributes
    ----------
    order : int
        The order of the last change (see count). The count starts at
        the present time in ms, so that the orders of a server are
        higher than those of the server that ran before it.
    """

    def __init__(self) -> None:
        self.order = time.time_ns() // 1_000_000
        self._queues: set[asyncio.Queue[Event]] = set()

    def count(self) -> int:
        """
        Count a change, and return its order. If a client has two states
        of the same thing, the one with the higher order is newer.
        """
        self.order += 1
        return self.order

    def publish(self, event: Event) -> None:
        """Send an event to all subscribers."""
        for queue in self._queues:
            queue.put_nowait(event)

    @contextlib.contextmanager
    def subscribed(self) -> Generator[AsyncIterator[Event]]:
        """
        Give the events that are published while the block of this
        context manager runs. The events end when they are closed (see
        close).
        """
        queue: asyncio.Queue[Event] = asyncio.Queue()
        self._queues.add(queue)
        try:
            yield _taken(queue)
        finally:
            self._queues.discard(queue)

    def close(self) -> None:
        """
        End the events. The subscribers still get the events that were
        published before.
        """
        for queue in self._queues:
            queue.shutdown()
        self._queues.clear()


async def _taken[Event](
        queue: asyncio.Queue[Event]) -> AsyncIterator[Event]:
    """Yield the events of a queue until it is shut down."""
    with contextlib.suppress(asyncio.QueueShutDown):
        while True:
            yield await queue.get()
