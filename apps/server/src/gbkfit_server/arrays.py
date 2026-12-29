"""
Answers of arrays, as bytes: what is said of them (JSON), then their
values, one array after the other. The first 4 bytes are the length of
the JSON (little-endian), which spaces fill so that the arrays start at
a multiple of 8 bytes: a client reads them where they are.
"""

import struct
from collections.abc import Mapping
from typing import Literal

import numpy as np

from gbkfit_server.model import Model


__all__ = [
    'ArrayEntry',
    'Arrays',
    'DoubleArrays',
    'encode_arrays'
]


_LENGTH = struct.Struct('<I')
_ALIGNED = 8


class ArrayEntry(Model):
    """An array of an answer."""
    name: str
    shape: tuple[int, ...]
    """As numpy has it: the axis of the rows last, e.g. (ny, nx)."""
    offset: int
    """Where its values start (bytes, from the end of the header)."""


class Arrays(Model):
    """The header of an answer of arrays, which each adds to."""
    dtype: Literal['<f4'] = '<f4'
    """The type of all their values, as numpy names it."""
    arrays: tuple[ArrayEntry, ...] = ()


class DoubleArrays(Model):
    """The same, of numbers that are read and not only drawn."""
    dtype: Literal['<f8'] = '<f8'
    arrays: tuple[ArrayEntry, ...] = ()


def encode_arrays(
        header: Arrays | DoubleArrays, arrays: Mapping[str, np.ndarray]
) -> bytes:
    """
    Return the bytes of an answer: of its header, with an entry of each
    of the arrays, by its name, and of these.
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
