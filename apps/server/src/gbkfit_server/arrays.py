"""
Answers with arrays, as bytes. The bytes of an answer are:

- the length of the header (4 bytes, little-endian)
- the header, in JSON (see Arrays)
- the values of the arrays, one array after the other

The header ends with spaces, so that the arrays start at a multiple of 8
bytes. A client can then use the arrays without copying them.
"""

import struct
from collections.abc import Mapping
from typing import Literal

import numpy as np

from gbkfit_server.model import Model


__all__ = [
    'ArrayEntry',
    'Arrays',
    'ByteArrays',
    'DoubleArrays',
    'encode_arrays'
]


_LENGTH = struct.Struct('<I')
_ALIGNED = 8


class ArrayEntry(Model):
    """The entry of an array in the header of an answer."""
    name: str
    shape: tuple[int, ...]
    """The shape in numpy, e.g. (ny, nx) for a map."""
    offset: int
    """
    The position of the first value, in bytes from the end of the
    header.
    """


class Arrays(Model):
    """
    The header of an answer with arrays. An answer can have more fields.
    """
    dtype: Literal['<f4'] = '<f4'
    """The type of the values of all arrays, with its name in numpy."""
    arrays: tuple[ArrayEntry, ...] = ()


class DoubleArrays(Model):
    """
    The header of an answer with arrays in double precision, for numbers
    that people read.
    """
    dtype: Literal['<f8'] = '<f8'
    arrays: tuple[ArrayEntry, ...] = ()


class ByteArrays(Model):
    """The header of an answer with arrays of numbers from 0 to 255."""
    dtype: Literal['|u1'] = '|u1'
    arrays: tuple[ArrayEntry, ...] = ()


def encode_arrays(
        header: Arrays | DoubleArrays | ByteArrays,
        arrays: Mapping[str, np.ndarray]
) -> bytes:
    """
    Return the bytes of an answer with arrays.

    Parameters
    ----------
    header : Arrays, DoubleArrays or ByteArrays
        The header. The entries of the arrays are added here.
    arrays : dict of ndarray
        The arrays, by name.
    """
    entries, values, offset = [], [], 0
    for name, array in arrays.items():
        array = np.ascontiguousarray(array, header.dtype)
        entries.append(ArrayEntry(name=name, shape=array.shape, offset=offset))
        values.append(array)
        offset += array.nbytes
    text = header.model_copy(update=dict(arrays=tuple(entries))) \
        .model_dump_json().encode()
    text += b' ' * (-(_LENGTH.size + len(text)) % _ALIGNED)
    return b''.join([_LENGTH.pack(len(text)), text, *values])
