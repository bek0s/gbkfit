"""
The responses to requests that fail. Each response is a problem of RFC
9457: it has a type for programs and a message for people.
"""

from collections.abc import Mapping
from http import HTTPMethod, HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from starlette.routing import Match

from gbkfit.config import error_message
from gbkfit_server.errors import (
    ErrorType,
    Invalid,
    ServiceError,
    is_unavailable,
)
from gbkfit_server.model import Model, OptionPath, Problem


__all__ = [
    'ERRORS',
    'ERROR_TYPES',
    'IF_MATCH',
    'PROBLEM_JSON',
    'ErrorInfo',
    'answer_errors'
]


PROBLEM_JSON = 'application/problem+json'

# The place that FastAPI gives in its error if the header If-Match is
# missing
IF_MATCH = ('header', 'if-match')

# The HTTP status of each type of error, and when the server answers
# with the error. The contract lists them (see introduction).
ERROR_TYPES: dict[ErrorType, tuple[HTTPStatus, str]] = {
    'invalid': (
        HTTPStatus.UNPROCESSABLE_ENTITY,
        "The request has a mistake, or a file that it names has one."),
    'unauthorized': (
        HTTPStatus.UNAUTHORIZED, "The request has no valid token."),
    'not-found': (
        HTTPStatus.NOT_FOUND,
        "The project, piece, run or file of the request does not exist."),
    'method-not-allowed': (
        HTTPStatus.METHOD_NOT_ALLOWED,
        "The path does not support the method. The header `Allow` lists "
        "the methods that it supports."),
    'exists': (
        HTTPStatus.CONFLICT, "The new name is already taken."),
    'in-use': (
        HTTPStatus.CONFLICT,
        "A run or a preparation is working on it, or a piece names it."),
    'wrong-state': (
        HTTPStatus.CONFLICT,
        "The state does not allow the request, e.g. to resume a run that "
        "is complete."),
    'other-format': (
        HTTPStatus.CONFLICT,
        "An older or a newer GBKFIT made the project. Migrate an older "
        "project first (`POST /migrations`)."),
    'changed': (
        HTTPStatus.PRECONDITION_FAILED,
        "The piece or the notes changed since the client read them."),
    'revision-needed': (
        HTTPStatus.PRECONDITION_REQUIRED,
        "The request makes a change, but has no header `If-Match`."),
    'cancelled': (
        HTTPStatus.CONFLICT, "The work was stopped before it was done."),
    'unavailable': (
        HTTPStatus.SERVICE_UNAVAILABLE,
        "The machine cannot do the work now, e.g. its disk is full."),
    'failed': (
        HTTPStatus.INTERNAL_SERVER_ERROR,
        "The server failed. Its log has the details.")}

# The types of the errors that FastAPI raises itself, by HTTP status
_FRAMEWORK_TYPES: dict[int, ErrorType] = {
    HTTPStatus.NOT_FOUND: 'not-found',
    HTTPStatus.METHOD_NOT_ALLOWED: 'method-not-allowed'}


class ErrorInfo(Model):
    """Why a request failed."""
    type: ErrorType
    title: str
    """The type of the error, in words."""
    status: int
    """The HTTP status of the response."""
    detail: str
    """What went wrong, for people."""
    problems: tuple[Problem, ...] = ()
    """
    The mistakes in the options, each with the path of the option. The
    options are those in the request, or those of the piece or the setup
    that the request names.
    """


# The entry `responses` that every route has for its errors
ERRORS: dict[int | str, dict[str, Any]] = {
    'default': dict(model=ErrorInfo, description="The request failed")}


def answer_errors(app: FastAPI) -> None:
    """
    Make an app answer each request that fails with an ErrorInfo.

    The error can come from a package of the server, or from FastAPI
    (e.g. a request of the wrong form, or a path without a route). It
    can also be any other exception, e.g. of a bug. The web server then
    writes the traceback in its log.
    """
    for error in (
            ServiceError, RequestValidationError, HTTPException, Exception):
        app.add_exception_handler(error, _respond)


def _respond(request: Request, error: Exception) -> JSONResponse:
    """Return the response to an error."""
    info = _info_of(error)
    headers = {}
    if info.status == HTTPStatus.UNAUTHORIZED:
        headers['WWW-Authenticate'] = 'Bearer'
    elif info.status == HTTPStatus.METHOD_NOT_ALLOWED:
        headers['Allow'] = ', '.join(_methods_of(request))
    return JSONResponse(
        info.model_dump(mode='json'), info.status, headers, PROBLEM_JSON)


def _methods_of(request: Request) -> list[str]:
    """
    Return the methods that the path of a request supports. FastAPI
    names only the methods of the first route that has the path.
    """
    return [
        method for method in HTTPMethod
        if any(route.matches({**request.scope, 'method': method})[0]
               == Match.FULL for route in request.app.routes)]


def _info_of(error: Exception) -> ErrorInfo:
    """Return the ErrorInfo of an error."""
    match error:
        case Invalid():
            return _info(error.type, str(error), problems=error.problems)
        case ServiceError():
            return _info(error.type, str(error))
        case RequestValidationError():
            # The place of an error starts with a part of the request,
            # e.g. 'body', which the path of the problem leaves out
            problems = tuple(
                Problem(
                    severity='error', path=_path_of(each, error.body),
                    message=each['msg'])
                for each in error.errors())
            if any(each['type'] == 'missing' and each['loc'] == IF_MATCH
                   for each in error.errors()):
                return _info(
                    'revision-needed',
                    "a change says what it is based on: If-Match has the "
                    "revision that was read, or * for whatever it is now",
                    problems=problems)
            return _info(
                'invalid', '; '.join(each.message for each in problems),
                problems=problems)
        case HTTPException():
            return _info(
                _FRAMEWORK_TYPES.get(error.status_code, 'invalid'),
                error.detail)
    return _info(
        'unavailable' if is_unavailable(error) else 'failed',
        error_message(error))


def _path_of(error: Mapping[str, Any], body: Any) -> OptionPath:
    """
    Return the path of an error of FastAPI, within the part of the
    request that has the error.

    FastAPI puts more keys in the place of an error than those of the
    request: the names of the shapes that it tried, and, for a body that
    is not JSON, the position in the text. The path leaves these out.
    """
    part, *keys = error['loc']
    if part != 'body':
        return tuple(keys)
    path, value = [], body
    for i, key in enumerate(keys):
        is_there = key in value if isinstance(value, Mapping) \
            else isinstance(value, list) and isinstance(key, int)
        if is_there:
            value = value[key]
        if is_there or error['type'] == 'missing' and i == len(keys) - 1:
            path.append(key)
    return tuple(path)


def _info(
        type_: ErrorType, detail: str, problems: tuple[Problem, ...] = ()
) -> ErrorInfo:
    """Return the ErrorInfo of a type of error."""
    return ErrorInfo(
        type=type_, title=type_.replace('-', ' ').capitalize(),
        status=ERROR_TYPES[type_][0], detail=detail, problems=problems)
