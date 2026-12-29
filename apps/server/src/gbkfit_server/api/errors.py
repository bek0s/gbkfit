"""
The responses to the errors of the requests: each a problem of RFC 9457,
of a type that programs can tell and with a message for people.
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

# The header that a change needs, where the framework says it is missing
IF_MATCH = ('header', 'if-match')

# The status of each type of errors, and when it is answered
ERROR_TYPES: dict[ErrorType, tuple[HTTPStatus, str]] = {
    'invalid': (
        HTTPStatus.UNPROCESSABLE_ENTITY,
        "It has a mistake, or a file that it is about has."),
    'unauthorized': (
        HTTPStatus.UNAUTHORIZED, "It has no valid token."),
    'not-found': (
        HTTPStatus.NOT_FOUND, "What it is about is not there."),
    'method-not-allowed': (
        HTTPStatus.METHOD_NOT_ALLOWED,
        "Its path has no such method; `Allow` names those that it has."),
    'exists': (
        HTTPStatus.CONFLICT, "The name that it gives is taken."),
    'in-use': (
        HTTPStatus.CONFLICT,
        "What it is about waits or runs, or something names it."),
    'wrong-state': (
        HTTPStatus.CONFLICT,
        "What it is about is in no state for it, e.g. to go on with a run "
        "that is complete."),
    'other-format': (
        HTTPStatus.CONFLICT,
        "Its project is of an older GBKFIT, and is migrated first "
        "(`POST /migrations`), or of a newer one."),
    'changed': (
        HTTPStatus.PRECONDITION_FAILED,
        "What it changes is of another revision by now."),
    'revision-needed': (
        HTTPStatus.PRECONDITION_REQUIRED,
        "It is a change, and does not say of which revision."),
    'cancelled': (
        HTTPStatus.CONFLICT, "It was stopped before it was done."),
    'unavailable': (
        HTTPStatus.SERVICE_UNAVAILABLE,
        "The machine cannot do it now, e.g. its disk is full."),
    'failed': (
        HTTPStatus.INTERNAL_SERVER_ERROR,
        "The server failed at it; its log says more.")}

# The types of the errors that the framework tells by their status
_FRAMEWORK_TYPES: dict[int, ErrorType] = {
    HTTPStatus.NOT_FOUND: 'not-found',
    HTTPStatus.METHOD_NOT_ALLOWED: 'method-not-allowed'}


class ErrorInfo(Model):
    """Why a request was not done."""
    type: ErrorType
    title: str
    """The type, in words."""
    status: int
    """That of HTTP."""
    detail: str
    """What happened, for people."""
    problems: tuple[Problem, ...] = ()
    """
    What is wrong with the options, each with its path in them: in what
    was sent, or in the piece or the setup that the request is about.
    """


# What the routes declare of their errors
ERRORS: dict[int | str, dict[str, Any]] = {
    'default': dict(model=ErrorInfo, description="Why it was not done")}


def answer_errors(app: FastAPI) -> None:
    """
    Make an app answer the errors of its requests as problems
    (see ErrorInfo): those of the services, those of the framework (a
    request of the wrong form, or of no route), and any other (e.g. a
    mistake of the code), which the web server then logs with its
    traceback.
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
    Return the methods that the path of a request has: the framework
    names those of the first of its routes alone.
    """
    return [
        method for method in HTTPMethod
        if any(route.matches({**request.scope, 'method': method})[0]
               == Match.FULL for route in request.app.routes)]


def _info_of(error: Exception) -> ErrorInfo:
    """Return what the response to an error says."""
    match error:
        case Invalid():
            return _info(error.type, str(error), problems=error.problems)
        case ServiceError():
            return _info(error.type, str(error))
        case RequestValidationError():
            # Each with its place in the request, after its part of it
            # (e.g. 'body')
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
    Return the path of an error of the framework in the part of the
    request that it is of: without the kinds of the shapes that were
    tried there, which the framework names among its keys, and without
    the place in the text of a body that is not JSON.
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
    """Return an error of a type."""
    return ErrorInfo(
        type=type_, title=type_.replace('-', ' ').capitalize(),
        status=ERROR_TYPES[type_][0], detail=detail, problems=problems)
