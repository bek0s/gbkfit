"""
The app of the server: its API, under /api/v1 (see routes), behind a
token (see security), with the responses to its errors; and its pages
(see pages).
"""

import contextlib
import functools
from collections.abc import AsyncGenerator, Mapping
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from gbkfit_server.server import Server

from .contract import contract_of
from .dependencies import check_query
from .errors import ERRORS, answer_errors
from .pages import installed_pages
from .routes import router
from .security import authorize


__all__ = [
    'API',
    'create_app',
    'openapi'
]


# The path of the API, of its version (that of its contract)
API = '/api/v1'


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
    (with the query, e.g. the token), or else to what the server says of
    itself (its route /server).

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

    pages = installed_pages() if pages is None else pages
    app = FastAPI(
        title="GBKFIT server", version='1', lifespan=lifespan,
        generate_unique_id_function=lambda route: route.name)
    app.openapi = functools.partial(contract_of, app, API)
    app.state.server = server
    app.state.pages = tuple(pages)
    app.include_router(
        router, prefix=API,
        dependencies=[Depends(authorize(token)), Depends(check_query)],
        responses=ERRORS)
    answer_errors(app)

    @app.get('/', include_in_schema=False)
    def home(request: Request) -> RedirectResponse:
        target = f'/{next(iter(pages))}/' if pages else f'{API}/server'
        query = request.url.query
        return RedirectResponse(f'{target}?{query}' if query else target)

    for name, folder in pages.items():
        app.mount(f'/{name}', StaticFiles(directory=folder, html=True), name)

    return app


def openapi() -> dict[str, Any]:
    """Return the contract of the API (openapi.json)."""
    return create_app(None, '', {}).openapi()
