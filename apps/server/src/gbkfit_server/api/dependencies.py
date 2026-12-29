"""
What the routes share: the server and the names of the pages served with
it, the end of the client of a request, the reading of a cube of a
query, the revision that a change is based on, and the block in which
nothing works in a folder.
"""

import contextlib
from collections.abc import Awaitable, Callable, Generator
from typing import Annotated

from fastapi import Depends, Header, Query, Request
from pydantic import AfterValidator

from gbkfit.grid import DopplerConvention, Medium, SpectralKind
from gbkfit.io import SpectralReading
from gbkfit_server.errors import InUse
from gbkfit_server.server import Server
from gbkfit_server.views.cube import Reading


__all__ = [
    'GoneDep',
    'IfMatch',
    'PagesDep',
    'ReadingDep',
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


def _reading(
        spectral_rest: str | None = None,
        spectral_convention: DopplerConvention | None = None,
        spectral_kind: SpectralKind | None = None,
        spectral_unit: str | None = None,
        spectral_medium: Medium | None = None,
        unit: str | None = None,
        plane: Annotated[int | None, Query(ge=0)] = None
) -> Reading:
    """
    Return how a cube of a file is read, as a dataset of it reads it
    (see Reading), of the query: spectral_*, the option spectral of the
    dataset (see SpectralReading; the library says which values it
    takes), e.g. spectral_rest='6562.8 Angstrom' or
    spectral_kind='air_wavelength'; unit, the unit of the values, which
    replaces that of the header (e.g. 'Jy/beam' for a BUNIT 'JY/BEAM',
    which is not a unit); and plane, the image read of an array of
    several (from 0; see DataArray.planes).
    """
    return Reading(SpectralReading(
        rest=spectral_rest, convention=spectral_convention,
        kind=spectral_kind, unit=spectral_unit, medium=spectral_medium),
        unit, plane)


ReadingDep = Annotated[Reading, Depends(_reading)]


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
