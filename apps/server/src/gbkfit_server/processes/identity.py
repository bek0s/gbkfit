"""The identity of a process, and whether the process still runs."""

import os
import platform
from typing import NamedTuple


__all__ = [
    'ProcessIdentity'
]


class ProcessIdentity(NamedTuple):
    """The name of the machine of a process, and its number there."""
    machine: str
    number: int

    @classmethod
    def own(cls) -> ProcessIdentity:
        """Return the identity of this process."""
        return cls(platform.node(), os.getpid())

    @property
    def is_gone(self) -> bool:
        """
        Whether the process has ended. False also if this cannot be
        known: for a process of another machine, and on Windows, where
        os.kill would end the process.
        """
        if self.machine != platform.node() or os.name != 'posix':
            return False
        try:
            os.kill(self.number, 0)
        except ProcessLookupError:
            return True
        except PermissionError:  # The process of another user
            return False
        return False
