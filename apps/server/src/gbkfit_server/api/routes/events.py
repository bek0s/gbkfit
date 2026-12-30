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
    Follow the changes of the server, as server-sent events. The `data`
    of each event is a `ServerEvent` as JSON. Its `type` names the kind
    of event.

    The first event is a snapshot of everything that later events
    change. The events of runs are about the runs that this server
    started. Once a client has listed the runs of a project
    (`GET /runs`), they are about all runs of this project too.

    A client that connects again has missed the events between the two
    connections. After each snapshot it must read again what it shows:
    the projects, the runs (`GET /runs`), and their progress and logs.

    Each event has an `order`, or has an object with one, e.g. its
    `run`. Of two answers or events about the same thing, the one with
    the higher `order` is newer. This is also true after a restart of
    the server.
    """
    with server.events.subscribed() as events:
        # There is no await between the subscription and the snapshot.
        # So no event is lost, and none is told twice.
        yield server.snapshot(pages)
        async for event in events:
            yield event
