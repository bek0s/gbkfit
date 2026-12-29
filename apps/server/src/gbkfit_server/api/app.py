"""
The app of the server: its API, under /api/v1 (see routes), behind a
token (see security), with the responses to its errors; and its pages
(see pages).
"""

import contextlib
import functools
from collections.abc import AsyncGenerator, Callable, Mapping
from importlib.metadata import version
from typing import Any

from fastapi import Depends, FastAPI, Request, status
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from gbkfit.config import error_message
from gbkfit_server.errors import (
    Cancelled,
    Failed,
    Gone,
    Invalid,
    NotFound,
)
from gbkfit_server.server import Server

from .contract import contract_of
from .pages import installed_pages
from .routes import router
from .security import authorize


__all__ = [
    'API',
    'ServerInfo',
    'create_app',
    'openapi'
]


# The path of the API, of its version (that of its contract)
API = '/api/v1'

# The responses to the errors of the requests (see errors)
_ERRORS = {
    NotFound: status.HTTP_404_NOT_FOUND,
    Gone: status.HTTP_410_GONE,
    Invalid: status.HTTP_400_BAD_REQUEST,
    Failed: status.HTTP_500_INTERNAL_SERVER_ERROR,
    Cancelled: status.HTTP_409_CONFLICT}


class ServerInfo(BaseModel):
    """
    The server: its name and version, the path of its API, and the names
    of the pages it serves (at /<name>/).
    """
    name: str
    version: str
    api: str
    pages: list[str]


def create_app(
        server: Server | None,
        token: str,
        pages: Mapping[str, str] | None = None
) -> FastAPI:
    """
    Return the app of a server, whose API needs a token: in the header
    Authorization ('Bearer <token>' or 'token <token>'), or in the query
    (?token=..., e.g. of a link or of an EventSource).

    It serves the pages at /<name>/, and / leads to the first of them
    (with the query, e.g. the token), or else to the information of the
    server (/api).

    Parameters
    ----------
    server : Server or None
        The server (None for an app that only gives its schema;
        see openapi).
    token : str
        The token.
    pages : Mapping of str to str, optional
        The folders of the built pages, by name; by default those
        installed (see installed_pages).

    Returns
    -------
    FastAPI
        The app, which runs the server (see Server.running) as long as
        it is served.
    """
    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
        async with contextlib.nullcontext() if server is None \
                else server.running():
            yield

    app = FastAPI(
        title="GBKFIT server", version='1', lifespan=lifespan,
        generate_unique_id_function=lambda route: route.name)
    app.openapi = functools.partial(contract_of, app)
    app.state.server = server
    app.include_router(
        router, prefix=API, dependencies=[Depends(authorize(token))])

    pages = installed_pages() if pages is None else dict(pages)

    @app.get('/api')
    def info() -> ServerInfo:
        """
        Return the name and version of the server, its API, and the
        pages it serves.
        """
        return ServerInfo(
            name='gbkfit-server', version=version('gbkfit-server'), api=API,
            pages=list(pages))

    @app.get('/', include_in_schema=False)
    def home(request: Request) -> RedirectResponse:
        target = f'/{next(iter(pages))}/' if pages else '/api'
        query = request.url.query
        return RedirectResponse(f'{target}?{query}' if query else target)

    for name, folder in pages.items():
        app.mount(f'/{name}', StaticFiles(directory=folder, html=True), name)

    for error, code in _ERRORS.items():
        app.add_exception_handler(error, _responder(code, str))
    # Any other is a mistake of the code: once it is answered, the web
    # server logs it with its traceback
    app.add_exception_handler(Exception, _responder(
        status.HTTP_500_INTERNAL_SERVER_ERROR, error_message))
    return app


def openapi() -> dict[str, Any]:
    """Return the contract of the API (openapi.json)."""
    return create_app(None, '', {}).openapi()


def _responder(
        code: int, message: Callable[[Exception], str]
) -> Callable[[Request, Exception], JSONResponse]:
    """
    Return what answers an error, with a code and its message.
    """
    def respond(_: Request, error: Exception) -> JSONResponse:
        return JSONResponse(dict(detail=message(error)), status_code=code)
    return respond
