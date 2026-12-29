"""The routes of what the library and the machine offer."""

import functools
import hashlib
from typing import Annotated

from fastapi import APIRouter, Header, Response, status

from gbkfit.grid import Medium
from gbkfit_server.describe import catalogue
from gbkfit_server.describe.catalogue import CatalogueLine, Library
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
def catalogue_lines(
        unit: str | None = None, medium: Medium | None = None,
        near: str | None = None
) -> list[CatalogueLine]:
    """
    Return the emission lines of the catalogue of GBKFIT, which
    emissions name and a spectral axis of wavelengths or frequencies
    takes the rest of; if given, with their rests in the unit of such an
    axis and the medium of its wavelengths (vacuum by default), and
    their velocities from a rest of it (near, e.g. '6562.8 Angstrom',
    in that medium; see CatalogueLine).

    Raises
    ------
    Invalid
        If the unit is not one of wavelengths or frequencies, or near is
        not a rest of them (see gbkfit's make_rest).
    """
    return catalogue.emission_lines(unit, medium, near)
