"""The route of the events."""

from collections.abc import AsyncIterator

from fastapi import APIRouter
from fastapi.sse import EventSourceResponse, ServerSentEvent

from gbkfit_server.api.dependencies import ServerDep


__all__ = [
    'router'
]


router = APIRouter()


@router.get('/events', response_class=EventSourceResponse)
async def events(server: ServerDep) -> AsyncIterator[ServerSentEvent]:
    """
    Follow the events of the server: 'job' (a job whose state changed),
    'run' (a run whose manifest changed, of a job or of a project asked
    for: its folder and its status, null of one deleted as it ran),
    'progress' (the last report of the progress of a fit that is
    running, and its folder) and 'preferences' (the preferences of the
    user changed; see PreferencesChanged).
    """
    # A comment first, which clients pass over: the response starts
    # with it, so that they know they are connected before any event
    yield ServerSentEvent(comment='connected')
    async for event in server.events.subscribe():
        yield ServerSentEvent(event=event.kind, data=event.data)
