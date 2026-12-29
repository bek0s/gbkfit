"""The routes of what the library and the machine offer."""

import functools
import hashlib
from typing import Annotated

from fastapi import APIRouter, Header, Query, Response, status

from gbkfit.grid import Medium
from gbkfit_server.describe import catalogue
from gbkfit_server.describe.catalogue import Library, LineRest
from gbkfit_server.describe.devices import DeviceInfo
from gbkfit_server.describe.devices import devices as list_devices


__all__ = [
    'router'
]


router = APIRouter()


@router.get('/library', response_model=Library, responses={
    status.HTTP_304_NOT_MODIFIED: dict(
        description="The client has it already (If-None-Match)")})
def library(
        response: Response,
        if_none_match: Annotated[str, Header()] = ''
) -> Library | Response:
    """
    Return what the library has to choose from. It is large and seldom
    changes: a client that sends back its ETag is told if it did not.
    """
    headers = {'ETag': _library_tag(), 'Cache-Control': 'no-cache'}
    if headers['ETag'] in if_none_match:
        return Response(
            status_code=status.HTTP_304_NOT_MODIFIED, headers=headers)
    response.headers.update(headers)
    return catalogue.library()


@functools.cache
def _library_tag() -> str:
    """Return the ETag of the library: of what is answered of it."""
    answer = catalogue.library().model_dump_json()
    return f'"{hashlib.sha256(answer.encode()).hexdigest()}"'


@router.get('/devices')
def devices() -> list[DeviceInfo]:
    """
    Return the devices of the machine that evaluate models: its
    processor, then its graphics cards that can be used, with their free
    memory now.
    """
    return [
        DeviceInfo.model_validate(device, from_attributes=True)
        for device in list_devices()]


@router.get('/lines')
def lines(
        units: Annotated[tuple[str, ...], Query()] = (),
        medium: Medium | None = None, near: str | None = None
) -> tuple[LineRest, ...]:
    """
    Return the emission lines of the catalogue, with their rests in some
    units and their velocities from a rest, if asked for: near, e.g.
    '6562.8 Angstrom', in the medium of the wavelengths, vacuum by
    default.
    """
    return catalogue.emission_lines(units, medium, near)
