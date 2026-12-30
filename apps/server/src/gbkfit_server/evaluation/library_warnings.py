"""The warnings that the library logs during a render."""

import dataclasses
import logging
import threading
from collections.abc import Callable

from gbkfit_server.errors import plain_message


__all__ = [
    'Made',
    'NotedWarnings'
]


class NotedWarnings(logging.Handler):
    """
    A context manager that collects the warnings of the library. It
    takes only the warnings of its own thread.

    Parameters
    ----------
    notes : list of str
        The list that the warnings are added to.
    """

    def __init__(self, notes: list[str]):
        super().__init__(logging.WARNING)
        self._notes = notes
        self._thread = threading.get_ident()

    def emit(self, record: logging.LogRecord) -> None:
        """Add a warning to the notes, if it is of this thread."""
        if record.thread == self._thread:
            self._notes.append(plain_message(record.getMessage()))

    def __enter__(self) -> None:
        logging.getLogger('gbkfit').addHandler(self)

    def __exit__(self, *_: object) -> None:
        logging.getLogger('gbkfit').removeHandler(self)


@dataclasses.dataclass(frozen=True)
class Made[T]:
    """
    The result of a function, with the warnings of the library.

    Attributes
    ----------
    value
        The result.
    notes : list of str
        The warnings that the library logged during the call.
    """
    value: T
    notes: list[str]

    @classmethod
    def by(cls, make: Callable[[], T]) -> Made[T]:
        """Call a function, and return its result with the warnings."""
        notes: list[str] = []
        with NotedWarnings(notes):
            return cls(make(), notes)
