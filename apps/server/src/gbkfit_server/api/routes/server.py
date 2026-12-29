"""The routes of the server itself."""

from fastapi import APIRouter

from gbkfit_server.api.dependencies import PagesDep, ServerDep
from gbkfit_server.server import ServerIdentity


__all__ = [
    'router'
]


router = APIRouter()


@router.get('/server')
def server_identity(server: ServerDep, pages: PagesDep) -> ServerIdentity:
    """Return which server this is, and the folder that it serves."""
    return server.identity(pages)
