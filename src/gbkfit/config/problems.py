"""
The problems of configurations: their errors that a user fixes and the
warnings logged about them, collected with their paths
(see collect_problems and ConfigProblem), and their unknown options,
errors in strict mode and warnings in lenient mode (see strict_mode).
"""

import contextlib
import contextvars
import difflib
import logging
from collections.abc import Generator, Iterable
from typing import Literal, NamedTuple

from .errors import (
    USER_ERRORS, ConfigError, UnknownNamesError, error_location, error_text,
    flat_errors, format_location, locate)


__all__ = [
    'ConfigProblem',
    'collect_problems',
    'describe_unknown',
    'is_strict',
    'report_unknown',
    'strict_mode',
    'user_problems',
    'warn'
]


_log = logging.getLogger(__name__)


# Whether unknown options are errors (strict, the default) or warnings
# (lenient)
_strict: contextvars.ContextVar[bool] = contextvars.ContextVar(
    'strict', default=True)


@contextlib.contextmanager
def strict_mode(strict: bool = True) -> Generator[None]:
    """
    Make unknown options errors (strict, the default) or warnings
    (lenient), in the block.

    This also applies to unknown sections and parameters. Lenient mode
    leaves them out with a warning, e.g. to load a configuration with an
    option of a newer version of GBKFIT.

    Parameters
    ----------
    strict : bool, optional
        Whether unknown options are errors.
    """
    token = _strict.set(strict)
    try:
        yield
    finally:
        _strict.reset(token)


def is_strict() -> bool:
    """
    Check whether unknown options are errors (see strict_mode).

    Returns
    -------
    bool
        Whether unknown options are errors.
    """
    return _strict.get()


def describe_unknown(unknown: Iterable, known: Iterable[str]) -> str:
    """
    Describe unknown names, each with the most similar known name.

    Parameters
    ----------
    unknown : Iterable
        The unknown names.
    known : Iterable of str
        The known names.

    Returns
    -------
    str
        The unknown names, each with the most similar known name, if any
        (e.g. "'rnode' (did you mean 'rnodes'?), 'zzz'").
    """
    known = list(known)
    parts = []
    for name in sorted(map(str, unknown)):
        similar = difflib.get_close_matches(name, known, n=1)
        parts.append(
            f"'{name}' (did you mean '{similar[0]}'?)" if similar
            else f"'{name}'")
    return ', '.join(parts)


def report_unknown(
        message: str,
        unknown: Iterable,
        known: Iterable[str]
) -> None:
    """
    Report unknown names: an error, or in lenient mode a warning that
    they are ignored (see strict_mode).

    Parameters
    ----------
    message : str
        What the names are (e.g. 'unknown options').
    unknown : Iterable
        The unknown names.
    known : Iterable of str
        The known names, to suggest similar ones.

    Raises
    ------
    UnknownNamesError
        In strict mode (the default).
    """
    error = UnknownNamesError(
        f"{message}: {describe_unknown(unknown, known)}")
    if is_strict():
        raise error
    _log_problem(error, "they are ignored (lenient mode)")


def warn(message: str) -> None:
    """
    Log a warning about the part of the configuration being loaded.

    The warning starts with the path to that part, as errors do
    (see config_path), and is collected with it (see collect_problems).

    Parameters
    ----------
    message : str
        The warning.
    """
    _log_problem(ConfigError(message))


class ConfigProblem(NamedTuple):
    """
    A problem of a configuration: an error or a warning, at its path.

    Attributes
    ----------
    severity : {'error', 'warning'}
        Whether it is an error or a warning.
    path : list of (str or int)
        Its path in the configuration: option names and list indices
        (e.g. ['galaxies', 0]).
    message : str
        Its message, after the type of the part, if known.
    """
    severity: Literal['error', 'warning']
    path: list[str | int]
    message: str

    def __str__(self) -> str:
        """Return its message, after its path, if any."""
        where = format_location(self.path)
        return f"{where}: {self.message}" if where else self.message


def user_problems(error: BaseException) -> list[ConfigProblem] | None:
    """
    Return the problems of an error that a user fixes, each an error at
    its path (see config_path) with its message alone: of the error, if
    it is of a configuration (ConfigError), of what it is given
    (InputError) or of files and folders (OSError); or of each of a
    group of them (see raise_all), after the path of the group. None if
    it is another (e.g. a bug, which keeps its traceback).

    Parameters
    ----------
    error : BaseException
        The error.

    Returns
    -------
    list of ConfigProblem or None
        The problems, or None if the error is not one that a user
        fixes.
    """
    errors = list(flat_errors(error))
    if not all(isinstance(inner, USER_ERRORS) for *_, inner in errors):
        return None
    return [_problem('error', *found) for found in errors]


# The problems collected in this context (thread or task), if any
# (see collect_problems): per context, as strict mode, so that
# configurations loaded at once in two threads do not collect those of
# each other
_problems: contextvars.ContextVar[list[ConfigProblem] | None] = (
    contextvars.ContextVar('problems', default=None))


@contextlib.contextmanager
def collect_problems() -> Generator[list[ConfigProblem]]:
    """
    Collect the problems of the configuration loaded in the block: the
    warnings logged about it (see warn), its unknown names, as errors
    (see report_unknown, in lenient mode), and the error that ends the
    block, if any, which it stops; each with its full path (that of the
    blocks of config_path around too), in order.

    The error that ends the block is of any type: a ConfigError, or one
    of what the configuration is used for (e.g. a ValueError of a
    constructor, or a bug), whose message starts with its type and whose
    traceback is logged. Each error of a group is a problem of its own
    (see raise_all).

    Yields
    ------
    list of ConfigProblem
        The problems, as they come.
    """
    problems: list[ConfigProblem] = []
    token = _problems.set(problems)
    try:
        yield problems
    # Of any type, so that a program that shows the problems shows every
    # error at its path, not only ConfigErrors
    except Exception as e:
        locate(e)
        for path, context, inner in flat_errors(e):
            if not isinstance(inner, USER_ERRORS):
                _log.error(
                    "the configuration could not be loaded", exc_info=inner)
            problems.append(_problem('error', path, context, inner))
    finally:
        _problems.reset(token)


def _problem(
        severity: Literal['error', 'warning'],
        path: list[str | int],
        context: str | None,
        error: BaseException
) -> ConfigProblem:
    """
    Return the problem of an error (or of a warning) at a path, in a
    part of a type (see error_text).
    """
    message = error_text(error)
    if context is not None:
        message = f"[{context}] {message}"
    return ConfigProblem(severity, path, message)


def _log_problem(error: ConfigError, note: str | None = None) -> None:
    """
    Log a problem of the part of the configuration being loaded as a
    warning (see warn), with a note after it in the log only, and
    collect it (see collect_problems).
    """
    locate(error)
    text = str(error) if note is None else f"{error}; {note}"
    _log.warning(text)
    if (problems := _problems.get()) is not None:
        severity = (
            'error' if isinstance(error, UnknownNamesError) else 'warning')
        problems.append(_problem(severity, *error_location(error), error))
