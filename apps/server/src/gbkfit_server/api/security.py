"""The check of the token that the clients of the API send."""

import secrets
from collections.abc import Callable

from fastapi import Request

from gbkfit_server.errors import Unauthorized


__all__ = [
    'authorize'
]


def authorize(token: str) -> Callable[[Request], None]:
    """Return a dependency that checks the token of a request."""
    def check(request: Request) -> None:
        given = request.query_params.get('token')
        scheme, _, value = request.headers.get('authorization', '') \
            .partition(' ')
        if scheme.lower() in ('bearer', 'token'):
            given = value
        if given is None \
                or not secrets.compare_digest(given.encode(), token.encode()):
            raise Unauthorized("a valid token is needed")
    return check
