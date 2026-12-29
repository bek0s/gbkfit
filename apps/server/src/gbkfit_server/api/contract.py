"""
The contract of the API (openapi.json), from which clients are written:
its operations have the names of the functions of their routes.
"""

from typing import Any

from fastapi import FastAPI


__all__ = [
    'contract_of'
]


def contract_of(app: FastAPI) -> dict[str, Any]:
    """
    Return the schema of the API of an app, in the order of its paths,
    whatever that of the routes.
    """
    contract = FastAPI.openapi(app)
    return contract | dict(paths=dict(sorted(contract['paths'].items())))
