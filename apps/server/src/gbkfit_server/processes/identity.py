"""Which process something is of, and whether that is gone."""

import os
import platform
from typing import NamedTuple


__all__ = [
    'ProcessIdentity'
]


class ProcessIdentity(NamedTuple):
    """A process, by its machine and its number there."""
    machine: str
    number: int

    @classmethod
    def own(cls) -> ProcessIdentity:
        """Return that of this process."""
        return cls(platform.node(), os.getpid())

    @property
    def is_gone(self) -> bool:
        """
        Whether it was of this machine, and is no longer there. Of
        another machine it is not known, nor on Windows, where os.kill
        ends the process.
        """
        if self.machine != platform.node() or os.name != 'posix':
            return False
        try:
            os.kill(self.number, 0)
        except ProcessLookupError:
            return True
        except PermissionError:  # Of another user
            return False
        return False
