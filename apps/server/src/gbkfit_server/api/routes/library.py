"""The routes of what the library offers."""

import functools
import hashlib
from typing import Annotated

from fastapi import APIRouter, Header, Query, Response, status

from gbkfit.grid import Medium
from gbkfit_server.describe import catalogue
from gbkfit_server.describe.catalogue import Library, LineRest


__all__ = [
    'router'
]


router = APIRouter()


@router.get('/library', response_model=Library, responses={
    status.HTTP_304_NOT_MODIFIED: dict(
        description="The library of the client is current")})
def read_library(
        response: Response,
        if_none_match: Annotated[str, Header()] = ''
) -> Library | Response:
    """
    Return what the library offers: the schemas of its options, its
    types of components and datasets, and its fitters. The answer is
    large and seldom changes. Send its `ETag` back in `If-None-Match`:
    if nothing changed, the answer is an empty 304.
    """
    headers = {'ETag': _library_tag(), 'Cache-Control': 'no-cache'}
    if headers['ETag'] in if_none_match:
        return Response(
            status_code=status.HTTP_304_NOT_MODIFIED, headers=headers)
    response.headers.update(headers)
    return catalogue.library()


@functools.cache
def _library_tag() -> str:
    """Return the ETag of the library, a hash of its answer."""
    answer = catalogue.library().model_dump_json()
    return f'"{hashlib.sha256(answer.encode()).hexdigest()}"'


@router.get('/lines')
def list_lines(
        units: Annotated[tuple[str, ...], Query()] = (),
        medium: Medium | None = None, near: str | None = None
) -> tuple[LineRest, ...]:
    """
    Return the emission lines in the catalogue of the library. `units`
    asks for the rest of each line in more units. `near` asks for the
    velocity of each line from a rest, e.g. `6562.8 Angstrom`. `medium`
    is the medium of the wavelengths, by default vacuum.
    """
    return catalogue.emission_lines(units, medium, near)
