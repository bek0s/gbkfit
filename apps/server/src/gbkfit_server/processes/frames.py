"""
Frames: messages of a header (JSON) and binary data (e.g. arrays), which
the clients of the server get. A frame is the length of its header
(4 bytes, big-endian), its header (UTF-8), and its data: as many bytes
as its header says ('nbytes').
"""

import json
import math
import struct
from collections.abc import Sequence
from typing import Any

import numpy as np


__all__ = [
    'array_frame',
    'arrays',
    'decode',
    'encode'
]


_LENGTH = struct.Struct('>I')

# The type of the arrays: little-endian float32
_DTYPE = '<f4'


def encode(header: dict[str, Any], data: bytes = b'') -> bytes:
    """Return a frame of a header and its data."""
    text = json.dumps(header | dict(nbytes=len(data))).encode()
    return _LENGTH.pack(len(text)) + text + data


def array_frame(
        header: dict[str, Any],
        arrays: Sequence[tuple[dict[str, Any], np.ndarray]]
) -> bytes:
    """
    Return a frame of arrays (little-endian float32, C order), each with
    its own header (e.g. its name): the header of the frame lists them
    ('arrays'), with their shapes and the offsets of their bytes in the
    data.
    """
    entries, chunks, offset = [], [], 0
    for info, array in arrays:
        array = np.ascontiguousarray(array, dtype=_DTYPE)
        entries.append(info | dict(
            shape=list(array.shape), dtype=_DTYPE, offset=offset,
            nbytes=array.nbytes))
        chunks.append(array.tobytes())
        offset += array.nbytes
    return encode(header | dict(arrays=entries), b''.join(chunks))


def decode(frame: bytes) -> tuple[dict[str, Any], bytes]:
    """Return the header and the data of a frame."""
    length = _LENGTH.unpack_from(frame)[0]
    header = json.loads(frame[_LENGTH.size:_LENGTH.size + length])
    return header, frame[_LENGTH.size + length:]


def arrays(header: dict[str, Any], data: bytes) -> list[np.ndarray]:
    """Return the arrays of a frame of arrays (see array_frame)."""
    return [
        np.frombuffer(
            data, _DTYPE, math.prod(info['shape']), info['offset'])
        .reshape(info['shape'])
        for info in header['arrays']]
