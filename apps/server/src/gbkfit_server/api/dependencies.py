"""
What the routes share: the server, the end of the client of a request,
the reading of a cube of a query, the responses of frames, and the check
that nothing works in a folder.
"""

from collections.abc import Awaitable, Callable
from typing import Annotated, Any

from fastapi import Depends, Query, Request

from gbkfit.grid import DopplerConvention, Medium, SpectralKind
from gbkfit.io import SpectralReading
from gbkfit_server.errors import Invalid
from gbkfit_server.server import Server
from gbkfit_server.views.cube import Reading


__all__ = [
    'FRAME_RESPONSES',
    'GoneDep',
    'ReadingDep',
    'ServerDep',
    'check_idle'
]


def _server(request: Request) -> Server:
    """Return the server of the app (see create_app)."""
    return request.app.state.server


ServerDep = Annotated[Server, Depends(_server)]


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
    several (from 0; see ArrayInfo.planes).
    """
    return Reading(SpectralReading(
        rest=spectral_rest, convention=spectral_convention,
        kind=spectral_kind, unit=spectral_unit, medium=spectral_medium),
        unit, plane)


ReadingDep = Annotated[Reading, Depends(_reading)]

# The responses of frames of arrays
FRAME_RESPONSES: dict[int | str, dict[str, Any]] = {
    200: {'content': {'application/octet-stream': {}}}}


def check_idle(server: Server, path: str) -> None:
    """Raise Invalid if jobs of a folder are queued or running."""
    if busy := server.jobs.busy(path):
        raise Invalid(
            f"'{path}' has {len(busy)} job(s) queued or running; stop them "
            f"first")
