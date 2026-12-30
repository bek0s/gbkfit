"""The routes of the server itself, its machine and its user."""

from fastapi import APIRouter

from gbkfit_server.api.dependencies import PagesDep, ServerDep
from gbkfit_server.describe.devices import Device, find_devices
from gbkfit_server.preferences import Preferences, PreferenceValues
from gbkfit_server.server import ServerIdentity


__all__ = [
    'router'
]


router = APIRouter()


@router.get('/server')
def read_server(server: ServerDep, pages: PagesDep) -> ServerIdentity:
    """
    Return the name and the version of the server, and the workspace
    that it serves.
    """
    return server.identity(pages)


@router.get('/devices')
def list_devices() -> tuple[Device, ...]:
    """
    Return the devices of the machine that can evaluate models: first
    the processor, then the graphics cards.
    """
    return find_devices()


@router.get('/preferences')
def read_preferences(server: ServerDep) -> Preferences:
    """Return the preferences of the user of the pages."""
    return server.preferences.read()


@router.patch('/preferences')
async def update_preferences(
        server: ServerDep, changes: PreferenceValues) -> Preferences:
    """
    Change some preferences, and keep the others. null removes a
    preference. All clients get the event `preferences`.
    """
    return await server.preferences.update(changes)
