"""
The dependencies that the routes share: the server, the names of the
pages, the end of the connection, the revision that a change is based
on, and the check of the query. The function that sets the ETag of a
response is here too.
"""

from typing import Annotated, Any, Protocol

from fastapi import Depends, Header, Request, Response
from pydantic import AfterValidator

from gbkfit_server.errors import Invalid
from gbkfit_server.model import Problem
from gbkfit_server.server import Server
from gbkfit_server.shared_work import Gone


__all__ = [
    'TAGGED',
    'GoneDep',
    'IfMatch',
    'PagesDep',
    'ServerDep',
    'check_query',
    'tagged'
]


def _server(request: Request) -> Server:
    """Return the server of the app (see create_app)."""
    return request.app.state.server


ServerDep = Annotated[Server, Depends(_server)]


def _pages(request: Request) -> tuple[str, ...]:
    """Return the names of the pages of the app (see create_app)."""
    return request.app.state.pages


PagesDep = Annotated[tuple[str, ...], Depends(_pages)]


def _gone(connection: Request) -> Gone:
    """
    Return a function that waits until the client closes the connection.
    The body of the request must have been read before the call.
    """
    async def gone() -> None:
        while (await connection.receive())['type'] != 'http.disconnect':
            pass
    return gone


GoneDep = Annotated[Gone, Depends(_gone)]


def _revision(if_match: str) -> str:
    """
    Return the revision that the client sent in the header If-Match, or
    '*'. The revision can be in quotes. A proxy that compresses the
    answers adds 'W/' before the quotes.
    """
    return if_match.removeprefix('W/').strip('"')


# The revision that the client read before it made the change, or '*'
IfMatch = Annotated[str, Header(), AfterValidator(_revision)]


# The entry `responses` of a route whose response has an ETag
TAGGED: dict[str, Any] = dict(headers=dict(ETag=dict(
    description="The revision, in quotes", schema=dict(type='string'))))


class _Revised(Protocol):
    """A shape that has a revision."""

    @property
    def revision(self) -> str: ...


def tagged[Answer: _Revised](answer: Answer, response: Response) -> Answer:
    """
    Return an answer unchanged, and set the ETag of the response to the
    revision of the answer.
    """
    response.headers['ETag'] = f'"{answer.revision}"'
    return answer


def check_query(request: Request) -> None:
    """
    Check that the route of a request knows each parameter in the query.
    Otherwise a misspelt parameter would be ignored.

    Raises
    ------
    Invalid
        If the route does not know a parameter.
    """
    known = {'token'} | {
        param.alias for param in request.scope['route'].dependant.query_params}
    problems = tuple(
        Problem(severity='error', path=(name,),
                message=f"no query parameter '{name}' here")
        for name in request.query_params if name not in known)
    if problems:
        raise Invalid('; '.join(each.message for each in problems), problems)
