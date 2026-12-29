"""
The contract of the API (openapi.json), from which clients are written:
its operations have the names of the functions of their routes.
"""

from typing import Any

from fastapi import FastAPI

from .errors import PROBLEM_JSON


__all__ = [
    'contract_of'
]


def contract_of(app: FastAPI) -> dict[str, Any]:
    """
    Return the schema of the API of an app, in the order of its paths,
    whatever that of the routes, its errors as the problems that they
    are answered as.
    """
    contract = FastAPI.openapi(app)
    for path in contract['paths'].values():
        for operation in path.values():
            # The framework gives errors the type of the answer of the
            # route
            if (error := operation['responses'].get('default')) is not None:
                [content] = error['content'].values()
                error['content'] = {PROBLEM_JSON: content}
    return contract | dict(paths=dict(sorted(contract['paths'].items())))
