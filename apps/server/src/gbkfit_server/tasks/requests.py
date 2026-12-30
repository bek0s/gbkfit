"""
The requests of clients to run something, by their ids. If a request
arrives twice, e.g. because its answer was lost, it is run once.
"""

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any, Protocol

from gbkfit_server.errors import Invalid


__all__ = [
    'KnownRequests'
]


class _Request(Protocol):
    """A request that has an id of the client."""

    @property
    def request_id(self) -> str: ...


class KnownRequests[Request: _Request, Work]:
    """
    The requests since the server started, each with the work that was
    made for it (e.g. a run).

    Parameters
    ----------
    make : Callable
        The function that makes the work of a request.
    """

    def __init__(self, make: Callable[[Request], Coroutine[Any, Any, Work]]):
        self._make = make
        self._known: dict[str, tuple[Request, asyncio.Task[Work]]] = {}

    async def work_of(self, request: Request) -> Work:
        """
        Return the work of a request. If the same request arrived
        before, return the work that was made then.

        The work is made even if the client disconnects meanwhile. If
        making it fails, the request is forgotten, so that the client
        can send it again.

        Raises
        ------
        Invalid
            If a different request had the same id.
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
        """Forget a request if making its work failed."""
        if task.cancelled() or task.exception() is not None:
            del self._known[id_]
