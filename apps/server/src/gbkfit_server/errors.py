"""
The errors of the requests, each of a type that programs can tell, which
the API answers with their responses (see api/errors.py); and which
errors of the library are mistakes of what it was given (see
input_errors), rather than of the code.
"""

import contextlib
import errno
import re
from collections.abc import Callable, Generator
from typing import ClassVar, Literal

from gbkfit.config import ConfigError, error_message, user_problems

from .model import Problem


__all__ = [
    'MISTAKES',
    'Cancelled',
    'Changed',
    'ErrorType',
    'Exists',
    'Failed',
    'InUse',
    'Invalid',
    'NotFound',
    'OtherFormat',
    'ServiceError',
    'Unauthorized',
    'Unavailable',
    'WrongState',
    'input_errors',
    'is_unavailable',
    'message_of',
    'plain_message',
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

# What the library puts before a message, for its command: the type of
# the part of the configuration (e.g. '[disk] '), or the section of the
# parameters; and in it, the class of an error of Python
_FOR_THE_COMMAND = re.compile(
    r'^\[[^\]]*\] |^params\.properties\.|\b[A-Za-z]+Error: ')

type ErrorType = Literal[
    'invalid', 'unauthorized', 'not-found', 'method-not-allowed', 'exists',
    'in-use', 'wrong-state', 'other-format', 'changed', 'revision-needed',
    'cancelled', 'unavailable', 'failed']


class ServiceError(Exception):
    """An error of a request to a service, of one of the types below."""
    type: ClassVar[ErrorType]


class Invalid(ServiceError):
    """
    A request is invalid (e.g. a path out of the workspace).

    Parameters
    ----------
    message : str
        What is wrong.
    problems : tuple of Problem, optional
        The same of each option that is, with its path: in the request,
        or in the piece or the setup that it is about.
    """
    type = 'invalid'

    def __init__(self, message: str, problems: tuple[Problem, ...] = ()):
        super().__init__(message)
        self.problems = problems


class Unauthorized(ServiceError):
    """A request has no valid token."""
    type = 'unauthorized'


class NotFound(ServiceError):
    """What a request names does not exist."""
    type = 'not-found'


class Exists(ServiceError):
    """The name that a request gives is taken."""
    type = 'exists'


class InUse(ServiceError):
    """What a request changes is in use (e.g. a run of it is going)."""
    type = 'in-use'


class WrongState(ServiceError):
    """
    What a request is about is in no state for it (e.g. to go on with a
    run that is complete).
    """
    type = 'wrong-state'


class OtherFormat(ServiceError):
    """A project is of an older version of its format, or of a newer."""
    type = 'other-format'


class Changed(ServiceError):
    """What a request changes is not as the client read it."""
    type = 'changed'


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
    return Invalid(message, tuple(
        Problem(severity='error', path=tuple(problem.path),
                message=plain_message(problem.message))
        for problem in user_problems(error) or () if problem.path))


def plain_message(message: str) -> str:
    """
    Return a message of the library for people who see where it is of,
    without what it has for the command (see _FOR_THE_COMMAND).
    """
    return _FOR_THE_COMMAND.sub('', message)


def message_of(error: Exception) -> str:
    """
    Return the message of an error of the library, plain, after its path
    in the configuration, if any (see error_message).
    """
    return plain_message(error_message(error))


@contextlib.contextmanager
def input_errors(
        message: Callable[[Exception], str] = message_of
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
        in the configuration and its message (see message_of).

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
