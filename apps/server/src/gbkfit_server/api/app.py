"""
The web app of the server: the API, under /api/v1 (see routes), which
needs a token (see security), and the installed pages (see pages).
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


# The path of the API, with the version of the contract
API = '/api/v1'


def create_app(
        server: Server | None,
        token: str,
        pages: Mapping[str, str] | None = None
) -> FastAPI:
    """
    Return the web app of a server.

    The API of the app needs a token. A client sends the token in the
    header Authorization, as 'Bearer <token>' or 'token <token>', or in
    the query, as ?token=<token>. The query is for clients that cannot
    set headers, e.g. links and EventSource.

    The app serves each page at /<name>/. The path / redirects to the
    first page, with the same query. If there are no pages, it redirects
    to the route /server.

    Parameters
    ----------
    server : Server or None
        The server. None makes an app that only gives its contract (see
        openapi).
    token : str
        The token that the clients send.
    pages : Mapping of str to str, optional
        The folders of the built pages, by the names of the pages. The
        default is the installed pages (see installed_pages).

    Returns
    -------
    FastAPI
        The app. The server runs as long as the app is served (see
        Server.running).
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
