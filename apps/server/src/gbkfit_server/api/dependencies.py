"""
What the routes share: the server and the names of the pages served with
it, the end of the client of a request, the revision that a change is
based on and that an answer has, and the check of a query.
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
    Return what waits until the client of a request, whose body has been
    read, goes away.
    """
    async def gone() -> None:
        while (await connection.receive())['type'] != 'http.disconnect':
            pass
    return gone


GoneDep = Annotated[Gone, Depends(_gone)]


def _revision(if_match: str) -> str:
    """
    Return the revision in the header If-Match, which has it in quotes
    (after 'W/', if a proxy pressed the answer), or '*'.
    """
    return if_match.removeprefix('W/').strip('"')


# What a change is based on: the revision that the client read, or '*'
IfMatch = Annotated[str, Header(), AfterValidator(_revision)]


# What a route declares of an answer that has its revision as its tag
TAGGED: dict[str, Any] = dict(headers=dict(ETag=dict(
    description="Its revision, in quotes", schema=dict(type='string'))))


class _Revised(Protocol):
    """What has a revision."""

    @property
    def revision(self) -> str: ...


def tagged[Answer: _Revised](answer: Answer, response: Response) -> Answer:
    """Return an answer, whose revision its response has as its tag."""
    response.headers['ETag'] = f'"{answer.revision}"'
    return answer


def check_query(request: Request) -> None:
    """
    Check that a request has no query parameter that its route does not
    have (e.g. one misspelt, which would do nothing).

    Raises
    ------
    Invalid
        If it has.
    """
    known = {'token'} | {
        param.alias for param in request.scope['route'].dependant.query_params}
    problems = tuple(
        Problem(severity='error', path=(name,),
                message=f"no query parameter '{name}' here")
        for name in request.query_params if name not in known)
    if problems:
        raise Invalid('; '.join(each.message for each in problems), problems)
