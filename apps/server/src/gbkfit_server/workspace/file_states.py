"""
Files as they were when something was made of them, which is then known
to be old once they change (see FileStates).
"""

import dataclasses
import os
from collections.abc import Iterable
from typing import Self


__all__ = [
    'NO_FILES',
    'FileStates'
]


# When a file changed last (ns) and its size (bytes); None if it is not
# there
type _State = tuple[int, int] | None

# That of a file that changed as it was read, which no file is in
_UNKNOWN = -1, -1

# How far the times of files can be behind the clock (ns)
_BEHIND = 10_000_000


@dataclasses.dataclass(frozen=True)
class FileStates:
    """
    The states of the files that something was made of.

    Attributes
    ----------
    states : tuple
        The path of each file, and its state: when it changed last, and
        its size.
    """
    states: tuple[tuple[str, _State], ...]

    @classmethod
    def of(cls, paths: Iterable[str], since: int) -> Self:
        """
        Return the states of files as they were read.

        Parameters
        ----------
        paths : Iterable of str
            The files.
        since : int
            A time before they were read (time.time_ns): one that
            changed after it can have been read before, and is then not
            current.
        """
        def read(path: str) -> _State:
            state = _state(path)
            changed = state is not None and state[0] > since - _BEHIND
            return _UNKNOWN if changed else state

        return cls(tuple((path, read(path)) for path in sorted(set(paths))))

    def __add__(self, other: Self) -> Self:
        """Return these files and others."""
        return type(self)(self.states + other.states)

    def are_current(self) -> bool:
        """Check whether every file is as it was read."""
        return all(_state(path) == state for path, state in self.states)


# Those of something made of no file, which stays current
NO_FILES = FileStates(())


def _state(path: str) -> _State:
    """Return the state of a file, as it is now."""
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size
