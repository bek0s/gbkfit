"""The route of the events."""

from collections.abc import AsyncIterator

from fastapi import APIRouter
from fastapi.sse import EventSourceResponse

from gbkfit_server.api.dependencies import PagesDep, ServerDep
from gbkfit_server.server import ServerEvent


__all__ = [
    'router'
]


router = APIRouter()


@router.get('/events', response_class=EventSourceResponse)
async def follow_events(
        server: ServerDep, pages: PagesDep) -> AsyncIterator[ServerEvent]:
    """
    Follow the events of the server: a snapshot of all that they change
    first, then each change. Those of the runs are of the runs that this
    server started, and of the projects whose runs were asked for.
    """
    with server.events.subscribed() as events:
        # Nothing is awaited before the snapshot: it misses no event,
        # and has none twice
        yield server.snapshot(pages)
        async for event in events:
            yield event
