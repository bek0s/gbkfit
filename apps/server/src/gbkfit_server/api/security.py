"""The token that the clients of the API need."""

import secrets
from collections.abc import Callable

from fastapi import HTTPException, Request, status


__all__ = [
    'authorize'
]


def authorize(token: str) -> Callable[[Request], None]:
    """Return the dependency that checks the token of a request."""
    def check(request: Request) -> None:
        given = request.query_params.get('token')
        scheme, _, value = request.headers.get('authorization', '') \
            .partition(' ')
        if scheme.lower() in ('bearer', 'token'):
            given = value
        if given is None \
                or not secrets.compare_digest(given.encode(), token.encode()):
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED, "a valid token is needed",
                headers={'WWW-Authenticate': 'Bearer'})
    return check
