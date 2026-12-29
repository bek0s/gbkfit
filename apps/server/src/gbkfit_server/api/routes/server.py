"""The routes of the server itself and of its machine."""

from fastapi import APIRouter

from gbkfit_server.api.dependencies import PagesDep, ServerDep
from gbkfit_server.describe.devices import Device, find_devices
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
