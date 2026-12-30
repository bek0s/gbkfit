"""Responses that carry arrays (see gbkfit_server.arrays)."""

from typing import Any

from fastapi import Response

from gbkfit_server.arrays import Arrays, ByteArrays, DoubleArrays


__all__ = [
    'ArraysResponse',
    'arrays_of'
]


class ArraysResponse(Response):
    """A response whose body is a header and arrays, as bytes."""
    media_type = 'application/vnd.gbkfit.arrays'


def arrays_of(
        header: type[Arrays | DoubleArrays | ByteArrays]
) -> dict[int | str, dict[str, Any]]:
    """
    Return the entry `responses` of a route that answers with arrays.
    The contract then names the shape of the header.
    """
    return {200: dict(
        model=header,
        description="The header, then the arrays (see Arrays, above)")}
