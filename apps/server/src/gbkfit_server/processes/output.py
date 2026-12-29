"""The tail of the output of a process, kept for its errors."""

import asyncio
import collections


__all__ = [
    'OutputTail'
]


class OutputTail:
    """
    The last lines of a stream (e.g. the stderr of a process), read
    while it lasts (see read).
    """

    def __init__(self, nlines: int = 200):
        self._lines: collections.deque[str] = collections.deque(
            maxlen=nlines)

    async def read(self, stream: asyncio.StreamReader) -> None:
        """Read a stream to its end."""
        async for line in stream:
            self._lines.append(line.decode(errors='replace'))

    def text(self) -> str:
        """Return the lines read."""
        return ''.join(self._lines)
