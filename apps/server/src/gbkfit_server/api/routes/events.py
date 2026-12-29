"""The routes of the preferences and the events."""

from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Body
from fastapi.sse import EventSourceResponse, ServerSentEvent

from gbkfit_server.api.dependencies import ServerDep
from gbkfit_server.preferences import PreferencesInfo


__all__ = [
    'router'
]


router = APIRouter()


@router.get('/preferences')
def preferences(server: ServerDep) -> PreferencesInfo:
    """
    Return the preferences of the user (of the pages, e.g. the theme of
    the Studio), and their file, in the folder of the user (~/.gbkfit),
    the same for every folder served.
    """
    return PreferencesInfo(
        file=str(server.preferences.file), values=server.preferences.read())


@router.patch('/preferences')
async def update_preferences(
        server: ServerDep, changes: Annotated[dict[str, Any], Body()]
) -> PreferencesInfo:
    """
    Set preferences of the user (a value of null removes one), keeping
    the others; the clients are told (the event 'preferences').
    """
    # In the event loop, so that the changes and their events are in
    # the order they came; the file is small
    values = server.preferences.update(changes)
    server.events.publish('preferences', dict(values=values))
    return PreferencesInfo(file=str(server.preferences.file), values=values)


@router.get('/events', response_class=EventSourceResponse)
async def events(server: ServerDep) -> AsyncIterator[ServerSentEvent]:
    """
    Follow the events of the server: 'job' (a job whose state changed),
    'run' (a run whose manifest changed, of a job or of a project asked
    for: its folder and its status, null of one deleted as it ran),
    'progress' (the last report of the progress of a fit that is
    running, and its folder) and 'preferences' (the preferences of the
    user, all of them, as they changed).
    """
    # A comment first, which clients pass over: the response starts
    # with it, so that they know they are connected before any event
    yield ServerSentEvent(comment='connected')
    async for event in server.events.subscribe():
        yield ServerSentEvent(event=event.kind, data=event.data)
