"""
The routes of the server itself, of its machine, and of its user.
"""

from typing import Annotated

from fastapi import APIRouter, Body

from gbkfit_server.api.dependencies import PagesDep, ServerDep
from gbkfit_server.describe.devices import Device, find_devices
from gbkfit_server.model import Options
from gbkfit_server.preferences import Preferences, PreferencesChanged
from gbkfit_server.server import ServerIdentity


__all__ = [
    'router'
]


router = APIRouter()


@router.get('/server')
def server_identity(server: ServerDep, pages: PagesDep) -> ServerIdentity:
    """Return which server this is, and the folder that it serves."""
    return server.identity(pages)


@router.get('/devices')
def devices() -> tuple[Device, ...]:
    """
    Return the devices of the machine that evaluate models: its
    processor, then the graphics cards that can be used.
    """
    return find_devices()


@router.get('/preferences')
def preferences(server: ServerDep) -> Preferences:
    """Return the preferences of the user of the pages."""
    return server.preferences.read()


@router.patch('/preferences')
async def update_preferences(
        server: ServerDep, changes: Annotated[Options, Body()]
) -> Preferences:
    """
    Set preferences, and keep the others: each value replaces that of
    its name, and null removes it. The clients are told (the event
    'preferences').
    """
    # In the event loop, so that the changes and their events are in
    # the order they came; the file is small
    preferences = server.preferences.update(changes)
    event = PreferencesChanged(preferences=preferences)
    server.events.publish(event.type, event.model_dump(mode='json'))
    return preferences
