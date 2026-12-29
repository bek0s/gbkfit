"""
The errors of the requests to the services, which the API answers with
their responses (e.g. not found); and which errors of the library are
mistakes of what it was given (see input_errors), rather than of the
code.
"""

import contextlib
from collections.abc import Callable, Generator

from gbkfit.config import ConfigError, error_message


__all__ = [
    'MISTAKES',
    'Cancelled',
    'Failed',
    'Gone',
    'Invalid',
    'NotFound',
    'ServiceError',
    'input_errors'
]


# What the library raises for options, values and files that are not
# valid (ConfigError, ValueError), do not go together or cannot be
# evaluated (RuntimeError, OverflowError), or cannot be read (OSError).
# Any other error, e.g. a TypeError, is a mistake of the code.
MISTAKES = (ConfigError, ValueError, RuntimeError, OverflowError, OSError)


class ServiceError(Exception):
    """An error of a request to a service."""


class NotFound(ServiceError):
    """What a request names does not exist."""


class Gone(ServiceError):
    """What a request names was made here, and is no longer kept."""


class Invalid(ServiceError):
    """A request is invalid (e.g. a path out of the workspace)."""


class Failed(ServiceError):
    """A service failed (e.g. the worker of a session ended)."""


class Cancelled(ServiceError):
    """What a request asked for was cancelled (e.g. a render)."""


@contextlib.contextmanager
def input_errors(
        message: Callable[[Exception], str] = error_message
) -> Generator[None]:
    """
    In the block, raise the mistakes of what the library is given
    (see MISTAKES) as Invalid. Any other error passes as it is: it is
    logged with its traceback, and answered as a failure.

    Parameters
    ----------
    message : Callable, optional
        What says what is wrong, given the error; by default, its path
        in the configuration and its message (see error_message).

    Raises
    ------
    Invalid
        If the library refuses what it is given.
    """
    try:
        yield
    except Exception as e:
        if not _is_mistake(e):
            raise
        raise Invalid(message(e)) from e


def _is_mistake(error: Exception) -> bool:
    """
    Return whether an error is a mistake of what the library was given;
    of several together, whether all are.
    """
    if isinstance(error, ExceptionGroup):
        return all(map(_is_mistake, error.exceptions))
    return isinstance(error, MISTAKES)
