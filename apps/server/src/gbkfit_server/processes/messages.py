"""
The messages between the server and its workers (see worker). A message
is any object, pickled with protocol 5. The bytes of its arrays are
beside the pickle, not in it, so that they are not copied.

The bytes of a message are:

- the number of parts (4 bytes, big-endian)
- the length of each part (8 bytes, big-endian)
- the parts: first the pickle, then the bytes of each array

An array is read-only after it was read.
"""

import asyncio
import pickle
import struct
from typing import Any, BinaryIO


__all__ = [
    'encode',
    'read',
    'read_async'
]


_COUNT = struct.Struct('>I')


def encode(message: Any) -> list[bytes | memoryview]:
    """Return the bytes of a message, in pieces to write in order."""
    arrays: list[pickle.PickleBuffer] = []
    pickled = pickle.dumps(
        message, protocol=5, buffer_callback=arrays.append)
    parts = [pickled, *(array.raw() for array in arrays)]
    lengths = struct.pack(f'>{len(parts)}Q', *map(len, parts))
    return [_COUNT.pack(len(parts)) + lengths, *parts]


def read(stream: BinaryIO) -> Any:
    """
    Read a message from a stream.

    Raises
    ------
    EOFError
        If the stream ends first.
    """
    def take(size: int) -> bytes:
        data = stream.read(size)
        if len(data) < size:
            raise EOFError
        return data

    count, = _COUNT.unpack(take(_COUNT.size))
    pickled, *arrays = [
        take(length) for length in _lengths(take(8 * count))]
    return pickle.loads(pickled, buffers=arrays)


async def read_async(stream: asyncio.StreamReader) -> Any:
    """
    Read a message from a stream.

    Raises
    ------
    EOFError
        If the stream ends first.
    """
    count, = _COUNT.unpack(await stream.readexactly(_COUNT.size))
    pickled, *arrays = [
        await stream.readexactly(length)
        for length in _lengths(await stream.readexactly(8 * count))]
    return pickle.loads(pickled, buffers=arrays)


def _lengths(data: bytes) -> tuple[int, ...]:
    """Return the lengths of the parts from their bytes."""
    return struct.unpack(f'>{len(data) // 8}Q', data)
