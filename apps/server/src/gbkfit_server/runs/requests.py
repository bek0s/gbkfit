"""
What clients asked the server to run, by the ids of their requests: one
that is sent twice (e.g. as its answer was lost) is run once.
"""

from typing import Protocol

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
    The requests since the server started, each with its work: what was
    made of it.
    """

    def __init__(self) -> None:
        self._known: dict[str, tuple[Request, Work]] = {}

    def work_of(self, request: Request) -> Work | None:
        """
        Return the work of a request that was sent before; None if it
        was not.

        Raises
        ------
        Invalid
            If its id is that of another request.
        """
        if (known := self._known.get(request.request_id)) is None:
            return None
        before, work = known
        if request != before:
            raise Invalid(
                f"another request had the request_id '{request.request_id}'")
        return work

    def add(self, request: Request, work: Work) -> None:
        """Keep a request with its work."""
        self._known[request.request_id] = request, work

    def forget(self, request: Request) -> None:
        """Forget a request (e.g. that failed), which can come again."""
        self._known.pop(request.request_id, None)
