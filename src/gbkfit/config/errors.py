"""
The errors of configurations, at the paths of the parts they are in
(see config_path): those of configurations themselves (ConfigError) and
those of what users give valid configurations (InputError), alone or
several together (see raise_all), and the words of their messages.
"""

import contextlib
import contextvars
from collections.abc import Generator, Iterable, Iterator, Sequence
from typing import Any, TypeAlias


__all__ = [
    'ConfigError',
    'ConfigErrors',
    'InputError',
    'InputErrors',
    'UnknownNamesError',
    'config_path',
    'error_location',
    'error_message',
    'errors_at',
    'format_location',
    'quoted_names',
    'raise_all',
    'raise_missing_options',
    'shape_text',
    'value_text'
]


# The most characters of a value that messages show (see value_text)
_VALUE_LENGTH = 200


class _AtPath(Exception):
    """
    An error at a path of a configuration (see ConfigError and
    InputError): its message, the path (option names and list indices)
    and the type of the part at it, if any.
    """

    def __init__(
            self,
            message: str,
            path: Sequence[str | int] = (),
            context: str | None = None
    ):
        super().__init__(message)
        self.message = message
        self.config_path = list(path)
        self.config_context = context

    def __str__(self) -> str:
        where = format_location(self.config_path, self.config_context)
        return f'{where}: {self.message}' if where else self.message


class ConfigError(_AtPath):
    """
    An error in a configuration, as its parsing finds it: an unknown or
    missing option, an option of the wrong form, type or range, an
    unknown type, or an invalid name. Its message is all that a user
    needs to fix it (e.g. the CLI shows it without a traceback): that it
    is a mistake of the configuration, and nothing else, is why it is a
    type of its own, and why only the parsing raises it.

    The errors of what a valid configuration is used for are not
    ConfigErrors: of the objects it makes (e.g. a ValueError of a
    constructor, for options that are invalid together), of its files
    and of runs. They pass as they are, with the path in the
    configuration that they happen in (see config_path).

    Parameters
    ----------
    message : str
        The description of the error.
    path : Sequence of str or int, optional
        The path to the part of the configuration with the error: option
        names and list indices (e.g. models[0].components[1]).
    context : str, optional
        The type of that part (e.g. 'disk'), if any.
    """


class UnknownNamesError(ConfigError):
    """
    An error of unknown names in a configuration: options, sections or
    parameters (see report_unknown).
    """


class InputError(_AtPath, ValueError):
    """
    An error of what a user gives a valid configuration: a file of data
    that cannot be read as it is (e.g. a header without the convention
    of its velocities, or with a unit that is not one), or an option of
    its reading that does not fit it. Like a ConfigError, its message is
    all that a user needs to fix it, at the path of the option that
    fixes it, if any (e.g. ['spectral', 'convention']; see config_path,
    which adds the path of the part of the configuration it is read in).

    Parameters
    ----------
    message : str
        The description of the error.
    path : Sequence of str or int, optional
        The path of the option that fixes it, if any.
    """

    def __init__(self, message: str, path: Sequence[str | int] = ()):
        super().__init__(message, path)


class _Several:
    """
    Several errors of one type together (see raise_all), an error of
    that type itself, so that the code that catches the one catches
    them: at the path of the part they are in (see config_path), each at
    its own path in it.
    """

    def __new__(cls, message: str, errors: Sequence[Exception]):
        return super().__new__(cls, message, list(errors))

    def __init__(self, message: str, errors: Sequence[Exception]):
        # The message is that of the group
        self.config_path = []
        self.config_context = None

    def derive(self, errors: Sequence[Exception]) -> _Several:
        """Return a group of the same type and path of other errors."""
        group = type(self)(self.message, errors)
        group.config_path = list(self.config_path)
        group.config_context = self.config_context
        return group

    def __str__(self) -> str:
        return error_message(self)


class ConfigErrors(_Several, ExceptionGroup, ConfigError):
    """Several ConfigErrors together (see raise_all), a ConfigError."""


class InputErrors(_Several, ExceptionGroup, InputError):
    """Several InputErrors together (see raise_all), an InputError."""


# The errors that a user fixes, whose messages need no type: of a
# configuration, of what it is given, and of files and folders
USER_ERRORS = (ConfigError, InputError, OSError)


def raise_all(errors: Sequence[Exception], message: str) -> None:
    """
    Raise the errors, if any: the one alone, or several together, each
    with its own path (see user_problems). Several are an error of their
    type, if they are all ConfigErrors (ConfigErrors) or all InputErrors
    (InputErrors), so that the code that catches one catches them; else
    an ExceptionGroup.

    Parameters
    ----------
    errors : Sequence of Exception
        The errors.
    message : str
        The message of several together (e.g. the file of them).

    Raises
    ------
    Exception
        The error, if one.
    ConfigErrors, InputErrors or ExceptionGroup
        The errors, if several.
    """
    if len(errors) == 1:
        raise errors[0]
    if not errors:
        return
    if all(isinstance(e, ConfigError) for e in errors):
        raise ConfigErrors(message, errors)
    if all(isinstance(e, InputError) for e in errors):
        raise InputErrors(message, errors)
    raise ExceptionGroup(message, list(errors))


def raise_missing_options(names: Iterable[str]) -> None:
    """
    Raise the errors of required options that are missing (or null), if
    any: each at its own path (see raise_all).

    Parameters
    ----------
    names : Iterable of str
        The names of the missing options.

    Raises
    ------
    ConfigError
        The error of each missing option; of several, together
        (ConfigErrors).
    """
    raise_all(
        [ConfigError("required; give it", [name]) for name in sorted(names)],
        "missing required options")


def format_location(
        path: Sequence[str | int], context: str | None = None
) -> str:
    """
    Format a path in a configuration, and the type of its part.

    Parameters
    ----------
    path : Sequence of str or int
        The option names and list indices.
    context : str, optional
        The type of the part (e.g. 'disk').

    Returns
    -------
    str
        The path and the type (e.g. 'models[0].components[1] [disk]'),
        the type alone if there is no path, or an empty string.
    """
    text = ''.join(
        f'[{segment}]' if isinstance(segment, int) else f'.{segment}'
        for segment in path).lstrip('.')
    if context:
        text = f'{text} [{context}]' if text else context
    return text


def error_location(
        error: BaseException
) -> tuple[list[str | int], str | None]:
    """
    Return the path in a configuration of an error raised while it was
    loaded, and the type of its part (see config_path).

    Parameters
    ----------
    error : BaseException
        The error: a ConfigError, or any other.

    Returns
    -------
    tuple of list and (str or None)
        The path (option names and list indices; empty if none) and the
        type of its part, if known.
    """
    return (
        list(getattr(error, 'config_path', [])),
        getattr(error, 'config_context', None))


def error_message(error: BaseException) -> str:
    """
    Return the message of an error raised while a configuration was
    loaded, with its path in the configuration, if any
    (see config_path): of each of a group, joined by semicolons.

    Parameters
    ----------
    error : BaseException
        The error: a ConfigError, or any other.

    Returns
    -------
    str
        The message: that of an error that a user fixes, or that of
        another after its type
        (e.g. "galaxies[0]: ValueError: rnodes must start at 0").
    """
    parts = []
    for path, context, inner in flat_errors(error):
        where = format_location(path, context)
        text = error_text(inner)
        parts.append(f"{where}: {text}" if where else text)
    return '; '.join(parts)


# The parts of a configuration being loaded (see config_path): the
# segments and the context of each, from the outermost in
_Parts: TypeAlias = tuple[tuple[Sequence[str | int], str | None], ...]
_location: contextvars.ContextVar[_Parts] = contextvars.ContextVar(
    'location', default=())


# The start of the note of the path of an error that is not a
# ConfigError (see config_path)
_NOTE = "in the configuration at "


@contextlib.contextmanager
def config_path(
        *segments: str | int,
        context: str | None = None
) -> Generator[None]:
    """
    Add to the path in the configuration of the errors raised in the
    block, and of the warnings of warn.

    A ConfigError or an InputError has the path in its message. Any
    other error passes as it is, of its own type, with the path
    (see error_location) and a note of it in its traceback
    (e.g. "in the configuration at galaxies[0]").

    Parameters
    ----------
    *segments : str or int
        The option names and list indices to add.
    context : str, optional
        The type of the part of the configuration loaded in the block
        (e.g. 'disk'), for the errors in that part itself (not in its
        options).
    """
    token = _location.set(_location.get() + ((segments, context),))
    try:
        yield
    # Errors keep their type: as ConfigErrors, bugs, failed runs and
    # failures of devices would read as mistakes of the configuration,
    # and code that catches RuntimeError (e.g. a bootstrap) would miss
    # them
    except Exception as e:
        _add_location(e, segments, context)
        raise
    finally:
        _location.reset(token)


@contextlib.contextmanager
def errors_at(*segments: str | int) -> Generator[None]:
    """
    Put the InputErrors raised in the block (each of a group) at a path
    in place of their own: e.g. those of reading a file whose reader
    has none of the options they name (e.g. rpix), at its file option.

    Parameters
    ----------
    *segments : str or int
        The option names and list indices of the path.
    """
    try:
        yield
    except InputError as e:
        several = isinstance(e, InputErrors)
        # A group is at the path of the block, each of its errors at the
        # path given
        if several:
            e.config_path, e.config_context = [], None
        for error in e.exceptions if several else [e]:
            error.config_path = list(segments)
            error.config_context = None
        raise


def quoted_names(names: Iterable) -> str:
    """
    Join names, sorted, each in quotes.

    Parameters
    ----------
    names : Iterable
        The names.

    Returns
    -------
    str
        The names (e.g. "'a', 'b'").
    """
    return ', '.join(f"'{name}'" for name in sorted(names))


def value_text(value: Any) -> str:
    """
    Return a value as messages show it: a long one (e.g. an array) cut.

    Parameters
    ----------
    value : Any
        The value.

    Returns
    -------
    str
        Its representation, or the start of it.
    """
    text = repr(value)
    if len(text) <= _VALUE_LENGTH:
        return text
    return f'{text[:_VALUE_LENGTH]}...'


def shape_text(shape: Sequence[int]) -> str:
    """
    Return the shape of an array (numpy order) as messages say it.

    Parameters
    ----------
    shape : Sequence of int
        The shape.

    Returns
    -------
    str
        Its sizes from the fastest axis (e.g. 'nx×ny×nz').
    """
    return '×'.join(str(size) for size in reversed(shape))


def flat_errors(
        error: BaseException
) -> Iterator[tuple[list[str | int], str | None, BaseException]]:
    """
    Yield the errors of an error, each with its full path and the type
    of its part (see error_location): the error itself, or each of a
    group (and of the groups in it), after the path of the group.
    """
    path, context = error_location(error)
    if not isinstance(error, BaseExceptionGroup):
        yield path, context, error
        return
    for inner in error.exceptions:
        for inner_path, inner_context, found in flat_errors(inner):
            # One at the part of the group is of the type of the part
            if not inner_path and inner_context is None:
                inner_context = context
            yield path + inner_path, inner_context, found


def error_text(error: BaseException) -> str:
    """
    Return the message of an error without its path: that of an error
    that a user fixes alone (see USER_ERRORS; of a file, its name and
    what is wrong, e.g. "a.fits: no such file or directory"), that of
    another after its type (e.g. 'ValueError: ...').
    """
    if isinstance(error, _AtPath):
        return error.message
    if isinstance(error, OSError) and error.filename and error.strerror:
        what = error.strerror
        return f"{error.filename}: {what[:1].lower()}{what[1:]}"
    if isinstance(error, USER_ERRORS):
        return str(error)
    return f"{type(error).__name__}: {error}"


def locate(error: BaseException) -> None:
    """
    Add to an error the path of the parts being loaded, as the blocks of
    config_path around would on its way out of them.
    """
    for segments, context in reversed(_location.get()):
        _add_location(error, segments, context)


def _add_location(
        error: BaseException,
        segments: Sequence[str | int],
        context: str | None
) -> None:
    """Add the segments and the context of a part to an error."""
    path = getattr(error, 'config_path', None)
    if path is None:
        path = error.config_path = []
        error.config_context = None
    if error.config_context is None and not path:
        error.config_context = context
    path[:0] = segments
    if not isinstance(error, _AtPath) and path:
        notes = [
            note for note in getattr(error, '__notes__', [])
            if not note.startswith(_NOTE)]
        error.__notes__ = notes + [
            _NOTE + format_location(path, error.config_context)]
