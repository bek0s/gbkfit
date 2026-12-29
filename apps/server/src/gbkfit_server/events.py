"""
The events of the server, which its clients follow; and the one count of
what changes in it. Each event is a shape of the contract, beside what
it tells of: server.ServerEvent names them all.
"""

import asyncio
import contextlib
from collections.abc import AsyncIterator, Generator
from typing import Any

from gbkfit_server.model import Model


__all__ = [
    'Events'
]


class Events:
    """
    The events of the server, to each of its subscribers.

    Attributes
    ----------
    order : int
        The last of the count of the changes (see count).
    """

    def __init__(self) -> None:
        self.order = 0
        self._queues: set[asyncio.Queue[Model]] = set()

    def count(self) -> int:
        """
        Count one change more, and return its order: of two of a thing,
        the higher is of the newer.
        """
        self.order += 1
        return self.order

    def publish(self, event: Model) -> None:
        """Send an event to every subscriber."""
        for queue in self._queues:
            queue.put_nowait(event)

    @contextlib.contextmanager
    def subscribed(self) -> Generator[AsyncIterator[Any]]:
        """
        Lend the events published in the block, as they come, until they
        end (see close).
        """
        queue: asyncio.Queue[Model] = asyncio.Queue()
        self._queues.add(queue)
        try:
            yield _taken(queue)
        finally:
            self._queues.discard(queue)

    def close(self) -> None:
        """End the events of every subscriber, once it has had them."""
        for queue in self._queues:
            queue.shutdown()


async def _taken(queue: asyncio.Queue[Any]) -> AsyncIterator[Any]:
    """Yield what a queue gives, until it is shut down."""
    with contextlib.suppress(asyncio.QueueShutDown):
        while True:
            yield await queue.get()
