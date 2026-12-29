"""
What clients asked the server to run, by the ids of their requests: one
that is sent twice (e.g. as its answer was lost) is run once.
"""

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any, Protocol

from gbkfit_server.errors import Invalid


__all__ = [
    'KnownRequests'
]


class _Request(Protocol):
    """What a client asks for."""

    @property
    def request_id(self) -> str: ...


class KnownRequests[Request: _Request, Work]:
    """
    The requests since the server started, each with its work: what is
    made of it.

    Parameters
    ----------
    make : Callable
        What makes the work of a request.
    """

    def __init__(self, make: Callable[[Request], Coroutine[Any, Any, Work]]):
        self._make = make
        self._known: dict[str, tuple[Request, asyncio.Task[Work]]] = {}

    async def work_of(self, request: Request) -> Work:
        """
        Return the work of a request, made now unless it was sent
        before. It is made also if the client goes away. If it cannot
        be made, whatever the reason, the request can be sent again.

        Raises
        ------
        Invalid
            If its id is that of another request.
        """
        id_ = request.request_id
        if id_ not in self._known:
            task = asyncio.create_task(self._make(request))
            task.add_done_callback(lambda task: self._forget(id_, task))
            self._known[id_] = request, task
        before, task = self._known[id_]
        if request != before:
            raise Invalid(f"another request had the request_id '{id_}'")
        return await asyncio.shield(task)

    def _forget(self, id_: str, task: asyncio.Task[Work]) -> None:
        """Forget a request whose work could not be made."""
        if task.cancelled() or task.exception() is not None:
            del self._known[id_]
