"""
What the routes share: the server and the names of the pages served with
it, the end of the client of a request, the revision that a change is
based on, and the block in which nothing works in a folder.
"""

import contextlib
from collections.abc import Awaitable, Callable, Generator
from typing import Annotated

from fastapi import Depends, Header, Request
from pydantic import AfterValidator

from gbkfit_server.errors import InUse
from gbkfit_server.server import Server


__all__ = [
    'GoneDep',
    'IfMatch',
    'PagesDep',
    'ServerDep',
    'check_idle',
    'idle'
]


def _server(request: Request) -> Server:
    """Return the server of the app (see create_app)."""
    return request.app.state.server


ServerDep = Annotated[Server, Depends(_server)]


def _pages(request: Request) -> tuple[str, ...]:
    """Return the names of the pages of the app (see create_app)."""
    return request.app.state.pages


PagesDep = Annotated[tuple[str, ...], Depends(_pages)]


def _gone(connection: Request) -> Callable[[], Awaitable[None]]:
    """
    Return what waits until the client of a request, whose body has been
    read, goes away.
    """
    async def gone() -> None:
        while (await connection.receive())['type'] != 'http.disconnect':
            pass
    return gone


GoneDep = Annotated[Callable[[], Awaitable[None]], Depends(_gone)]


def _revision(if_match: str) -> str:
    """
    Return the revision in the header If-Match, which has it in quotes
    (after 'W/', if a proxy pressed the answer), or '*'.
    """
    return if_match.removeprefix('W/').strip('"')


# What a change is based on: the revision that the client read, or '*'
IfMatch = Annotated[str, Header(), AfterValidator(_revision)]


def check_idle(server: Server, path: str) -> None:
    """
    Check that no run and no preparation of a folder, or of a file,
    waits or is running.

    Raises
    ------
    InUse
        If one does; it says how many.
    """
    counts = dict(
        run=server.runs.busy(path),
        preparation=server.preparations.busy(path))
    if any(counts.values()):
        busy = ' and '.join(
            f"a {what}" if count == 1 else f"{count} {what}s"
            for what, count in counts.items() if count)
        them = 'it' if sum(counts.values()) == 1 else 'them'
        raise InUse(
            f"'{path}' has {busy} waiting or running: stop {them} first")


@contextlib.contextmanager
def idle(server: Server, path: str) -> Generator[None]:
    """
    In the block, change a project, or a setup and its runs, by its path
    in the workspace, of which nothing waits or is running (see
    check_idle), nor starts meanwhile.
    """
    with server.workspace.locked(server.workspace.path(path)):
        check_idle(server, path)
        yield
