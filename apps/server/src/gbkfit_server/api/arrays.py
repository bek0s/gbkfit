"""The answers of arrays (see gbkfit_server.arrays) of the routes."""

from typing import Any

from fastapi import Response

from gbkfit_server.arrays import Arrays, DoubleArrays


__all__ = [
    'ArraysResponse',
    'arrays_of'
]


class ArraysResponse(Response):
    """An answer of arrays, of their bytes."""
    media_type = 'application/vnd.gbkfit.arrays'


def arrays_of(
        header: type[Arrays | DoubleArrays]
) -> dict[int | str, dict[str, Any]]:
    """Return what a route declares of its answer: its header."""
    return {200: dict(
        model=header,
        description="The header, and then its arrays (see Arrays, above)")}
