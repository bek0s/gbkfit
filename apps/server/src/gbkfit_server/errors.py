"""
The errors of the requests, each of a type that programs can tell, which
the API answers with their responses (see api/errors.py); and which
errors of the library are mistakes of what it was given (see
input_errors), rather than of the code.
"""

import contextlib
import errno
from collections.abc import Callable, Generator
from typing import ClassVar, Literal

from gbkfit.config import ConfigError, error_message


__all__ = [
    'MISTAKES',
    'Cancelled',
    'ErrorType',
    'Exists',
    'Failed',
    'Gone',
    'InUse',
    'Invalid',
    'NotFound',
    'OtherFormat',
    'ServiceError',
    'Unauthorized',
    'Unavailable',
    'input_errors',
    'is_unavailable',
    'refusal'
]


# What the library raises for options, values and files that are not
# valid (ConfigError, ValueError), do not go together or cannot be
# evaluated (RuntimeError, OverflowError), or cannot be read (OSError).
# Any other error, e.g. a TypeError, is a mistake of the code.
MISTAKES = (ConfigError, ValueError, RuntimeError, OverflowError, OSError)

# What the machine cannot do now: its disk is full, or a folder cannot
# be written
_UNAVAILABLE = (
    errno.ENOSPC, errno.EDQUOT, errno.EROFS, errno.EACCES, errno.EPERM)

type ErrorType = Literal[
    'invalid', 'unauthorized', 'not-found', 'gone', 'exists', 'in-use',
    'other-format', 'cancelled', 'unavailable', 'failed']


class ServiceError(Exception):
    """An error of a request to a service, of one of the types below."""
    type: ClassVar[ErrorType]


class Invalid(ServiceError):
    """A request is invalid (e.g. a path out of the workspace)."""
    type = 'invalid'


class Unauthorized(ServiceError):
    """A request has no valid token."""
    type = 'unauthorized'


class NotFound(ServiceError):
    """What a request names does not exist."""
    type = 'not-found'


class Gone(ServiceError):
    """What a request names was made here, and is no longer kept."""
    type = 'gone'


class Exists(ServiceError):
    """The name that a request gives is taken."""
    type = 'exists'


class InUse(ServiceError):
    """What a request changes is in use (e.g. a run of it is going)."""
    type = 'in-use'


class OtherFormat(ServiceError):
    """A project is of an older version of its format, or of a newer."""
    type = 'other-format'


class Cancelled(ServiceError):
    """What a request asked for was cancelled (e.g. a render)."""
    type = 'cancelled'


class Unavailable(ServiceError):
    """The machine cannot do it now (e.g. its disk is full)."""
    type = 'unavailable'


class Failed(ServiceError):
    """A service failed (e.g. the worker of a render ended)."""
    type = 'failed'


def is_unavailable(error: BaseException) -> bool:
    """
    Return whether an error says that the machine cannot do it now: it
    has no memory left (also that of a graphics card), or see
    _UNAVAILABLE.
    """
    return isinstance(error, MemoryError) \
        or isinstance(error, OSError) and error.errno in _UNAVAILABLE


def refusal(error: Exception, message: str) -> ServiceError:
    """
    Return the error of a request, with its message, of one of the
    library or of a file: Unavailable (see is_unavailable), Exists of a
    file or a folder that does, or else Invalid.
    """
    if is_unavailable(error):
        return Unavailable(message)
    if isinstance(error, FileExistsError):
        return Exists(message)
    return Invalid(message)


@contextlib.contextmanager
def input_errors(
        message: Callable[[Exception], str] = error_message
) -> Generator[None]:
    """
    In the block, raise the mistakes of what the library is given
    (see MISTAKES), and what the machine cannot do now, as errors of the
    request (see refusal). Any other error passes as it is: it is logged
    with its traceback, and answered as a failure.

    Parameters
    ----------
    message : Callable, optional
        What says what is wrong, given the error; by default, its path
        in the configuration and its message (see error_message).

    Raises
    ------
    Invalid
        If the library refuses what it is given.
    Unavailable
        If the machine cannot do it now.
    """
    try:
        yield
    except Exception as e:
        if not _is_mistake(e) and not is_unavailable(e):
            raise
        raise refusal(e, message(e)) from e


def _is_mistake(error: Exception) -> bool:
    """
    Return whether an error is a mistake of what the library was given;
    of several together, whether all are.
    """
    if isinstance(error, ExceptionGroup):
        return all(map(_is_mistake, error.exceptions))
    return isinstance(error, MISTAKES)
