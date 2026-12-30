"""
The errors of requests (see ServiceError). Each error has a type for
programs, and the API turns it into a response (see api/errors.py).

The library raises errors both for wrong input and for mistakes of the
code. Only errors for wrong input become errors of a request (see
input_errors).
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


# The errors that the library raises for wrong input: options, values
# and files that are not valid (ConfigError, ValueError), that do not go
# together or cannot be evaluated (RuntimeError, OverflowError), or that
# cannot be read (OSError). Any other error, e.g. a TypeError, is a
# mistake of the code.
MISTAKES = (ConfigError, ValueError, RuntimeError, OverflowError, OSError)

# The errors of files that come from the machine and not from the
# request: the disk is full, or a folder cannot be written
_UNAVAILABLE = (
    errno.ENOSPC, errno.EDQUOT, errno.EROFS, errno.EACCES, errno.EPERM)

# The words in a message of the library that are only useful for its
# command: the type of a part at the start (e.g. '[disk] '), the section
# of the parameters at the start, and the class of an error of Python
_FOR_THE_COMMAND = re.compile(
    r'^\[[^\]]*\] |^params\.properties\.|\b[A-Za-z]+Error: ')

type ErrorType = Literal[
    'invalid', 'unauthorized', 'not-found', 'method-not-allowed', 'exists',
    'in-use', 'wrong-state', 'other-format', 'changed', 'revision-needed',
    'cancelled', 'unavailable', 'failed']


class ServiceError(Exception):
    """The base class of the errors of requests."""
    type: ClassVar[ErrorType]


class Invalid(ServiceError):
    """
    A request is not valid, e.g. because a path is outside the
    workspace.

    Parameters
    ----------
    message : str
        A message that says what is wrong.
    problems : tuple of Problem, optional
        A problem for each option that is wrong. The path of the option
        is in the request, or in the piece or the setup that the request
        is about.
    """
    type = 'invalid'

    def __init__(self, message: str, problems: tuple[Problem, ...] = ()):
        super().__init__(message)
        self.problems = problems


class Unauthorized(ServiceError):
    """A request has no valid token."""
    type = 'unauthorized'


class NotFound(ServiceError):
    """A request names something that does not exist."""
    type = 'not-found'


class Exists(ServiceError):
    """A request gives a new name that exists already."""
    type = 'exists'


class InUse(ServiceError):
    """A request changes something that is in use, e.g. by a run."""
    type = 'in-use'


class WrongState(ServiceError):
    """
    A request is not possible in the present state, e.g. to resume a run
    that is complete.
    """
    type = 'wrong-state'


class OtherFormat(ServiceError):
    """A project is of an older or newer version of the format."""
    type = 'other-format'


class Changed(ServiceError):
    """A request changes something that changed after it was read."""
    type = 'changed'


class Cancelled(ServiceError):
    """The work for a request was cancelled, e.g. a render."""
    type = 'cancelled'


class Unavailable(ServiceError):
    """The machine cannot do it now, e.g. because the disk is full."""
    type = 'unavailable'


class Failed(ServiceError):
    """The server failed, e.g. because a worker ended."""
    type = 'failed'


def is_unavailable(error: BaseException) -> bool:
    """
    Return whether an error comes from the state of the machine: there
    is not enough memory, also on a graphics card, or a file cannot be
    written (see _UNAVAILABLE).
    """
    return isinstance(error, MemoryError) \
        or isinstance(error, OSError) and error.errno in _UNAVAILABLE


def refusal(error: Exception, message: str) -> ServiceError:
    """
    Return the error of a request for an error of the library or of a
    file. It is Unavailable (see is_unavailable), Exists if a file or a
    folder exists already, or else Invalid.

    Parameters
    ----------
    error : Exception
        The error of the library or of a file.
    message : str
        The message of the returned error.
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
    Return a message of the library without the words that are only
    useful for its command (see _FOR_THE_COMMAND). A client shows the
    message at the option itself.
    """
    return _FOR_THE_COMMAND.sub('', message)


def message_of(error: Exception) -> str:
    """
    Return the plain message of an error of the library (see
    plain_message). If the error has a path in the configuration, the
    message starts with it (see error_message).
    """
    return plain_message(error_message(error))


@contextlib.contextmanager
def input_errors(
        message: Callable[[Exception], str] = message_of
) -> Generator[None]:
    """
    A context manager that turns errors in its block into errors of the
    request (see refusal). It does so for errors that wrong input causes
    (see MISTAKES), and for errors that come from the state of the
    machine (see is_unavailable). Any other error is a mistake of the
    code, and is not changed. It is later logged with its traceback, and
    the request fails.

    Parameters
    ----------
    message : Callable, optional
        A function that returns the message for an error. The default is
        message_of.

    Raises
    ------
    Invalid
        If the input is wrong.
    Exists
        If a file or a folder exists already.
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
    Return whether wrong input caused an error (see MISTAKES). Wrong
    input must have caused all errors of a group.
    """
    if isinstance(error, ExceptionGroup):
        return all(map(_is_mistake, error.exceptions))
    return isinstance(error, MISTAKES)
