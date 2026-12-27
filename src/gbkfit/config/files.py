"""
The files of configurations: their relative paths, which are relative
to the directory of the configuration (see paths_relative_to), and the
files of data, FITS or ASDF, with where the data are in them
(see DataFile).
"""

import contextlib
import contextvars
import dataclasses
import os
from collections.abc import Generator, Mapping
from typing import Annotated, Any, Literal

import annotated_types

from .annotations import DataFile
from .errors import ConfigError
from .options import parse_options
from .validation import type_problem


__all__ = [
    'DATA_FORMATS',
    'DataFormat',
    'data_format',
    'dump_data_file',
    'dumped_file',
    'parse_data_file',
    'paths_relative_to',
    'resolve_path',
    'split_data_file'
]


# The directory that relative paths in configurations are relative to,
# while they are loaded (see paths_relative_to)
_base_dir: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    'base_dir', default=None)


# The types of the options of a file of data given as a dict (null is
# not given)
_DATA_FILE_TYPES = dict(
    file=str, hdu=int | str | None, path=str | None,
    plane=Annotated[int, annotated_types.Ge(0)] | None)


@dataclasses.dataclass(frozen=True)
class DataFormat:
    """
    A format of files of data (see DATA_FORMATS).

    Attributes
    ----------
    name : str
        Its name (e.g. 'FITS').
    endings : tuple of str
        The endings of the names of its files, in lower case
        (e.g. '.fits').
    option : {'hdu', 'path'}
        The option that gives an array of one of its files
        (see DataFile): the HDU of a FITS file (its index or its name),
        or the path of the array in the tree of an ASDF file.
    """
    name: str
    endings: tuple[str, ...]
    option: Literal['hdu', 'path']


# The formats of files of data that GBKFIT reads; the first is that of
# a file of none of the endings of the others
DATA_FORMATS = (
    DataFormat('FITS', ('.fits', '.fit', '.fts', '.fits.gz'), 'hdu'),
    DataFormat('ASDF', ('.asdf',), 'path'))


@contextlib.contextmanager
def paths_relative_to(directory: str) -> Generator[None]:
    """
    Resolve the relative paths of configurations (see resolve_path)
    against a directory, e.g. that of the configuration file, while
    loading them.

    Parameters
    ----------
    directory : str
        The directory.
    """
    token = _base_dir.set(os.path.abspath(directory))
    try:
        yield
    finally:
        _base_dir.reset(token)


def resolve_path(path: str) -> str:
    """
    Return a path of a configuration: a relative path is relative to the
    directory of paths_relative_to, if any (and to the current directory
    otherwise); one that starts with ~ is in the home directory.

    Parameters
    ----------
    path : str
        The path, as the configuration gives it.

    Returns
    -------
    str
        The path, absolute or relative to the current directory.
    """
    path = os.path.expanduser(path)
    base = _base_dir.get()
    if base is None or os.path.isabs(path):
        return path
    return os.path.join(base, path)


def data_format(filename: str) -> DataFormat:
    """
    Return the format of a file of data, by the ending of its name: of
    the endings of a format (see DATA_FORMATS), and FITS for a file of
    none of the others'.

    Parameters
    ----------
    filename : str
        The filename.

    Returns
    -------
    DataFormat
        Its format.
    """
    name = filename.lower()
    return next(
        (format_ for format_ in DATA_FORMATS[1:]
         if name.endswith(format_.endings)),
        DATA_FORMATS[0])


def split_data_file(
        file: DataFile
) -> tuple[str, int | str | None, int | None]:
    """
    Return the filename of a file of data (see DataFile), where the data
    are in it, None if not given (the first of the format), and which
    image of an array of several, None if not given.

    Parameters
    ----------
    file : DataFile
        The file.

    Returns
    -------
    str
        The filename.
    int or str or None
        Where the data are: the HDU of a FITS file or the path of an
        ASDF file; None if not given.
    int or None
        The image of an array of several; None if not given.
    """
    if isinstance(file, str):
        return file, None, None
    return file[0], file[1], file[2] if len(file) == 3 else None


def parse_data_file(value: str | Mapping[str, Any]) -> DataFile:
    """
    Parse the configuration of a file of data (see DataFile): a
    filename, or a dict with the filename (file), the HDU of a FITS file
    (hdu) or the path of the array in the tree of an ASDF file (path),
    and the image of an array of several (plane). Relative filenames are
    resolved (see resolve_path).

    Parameters
    ----------
    value : str or Mapping
        The configuration.

    Returns
    -------
    DataFile
        The file.

    Raises
    ------
    ConfigError
        If the dict has no filename, an option of the wrong type, or the
        key of the array is not that of the kind of the file.
    """
    if isinstance(value, str):
        return resolve_path(value)
    options = parse_options(
        dict(value), required={'file'}, optional={'hdu', 'path', 'plane'})
    for name, type_ in _DATA_FILE_TYPES.items():
        if name in options and (
                problem := type_problem(options[name], type_)):
            raise ConfigError(problem, [name])
    file = resolve_path(options['file'])
    format_ = data_format(file)
    for wrong in {data.option for data in DATA_FORMATS} - {format_.option}:
        if options.get(wrong) is not None:
            raise ConfigError(
                f"{format_.name} files give the array by its {format_.option}, "
                f"not by its {wrong}", [wrong])
    at, plane = options.get(format_.option), options.get('plane')
    if plane is not None:
        return file, at, plane
    return file if at is None else (file, at)


def dump_data_file(file: DataFile) -> str | dict[str, Any]:
    """
    Return the configuration of a file of data (see DataFile), as
    parse_data_file reads it: its filename, or a dict with the filename
    and the HDU of a FITS file or the path of the array in the tree of
    an ASDF file, and the image of an array of several.

    Parameters
    ----------
    file : DataFile
        The file.

    Returns
    -------
    str or dict
        Its configuration.
    """
    filename, key, plane = split_data_file(file)
    config = {'file': filename}
    if key is not None:
        config[data_format(filename).option] = key
    if plane is not None:
        config['plane'] = plane
    return filename if len(config) == 1 else config


def dumped_file(filename: str, dump_path: bool) -> str:
    """
    Return a file written by a dump as its configuration names it: its
    path, or its name alone (e.g. of a configuration written beside
    it).

    Parameters
    ----------
    filename : str
        The path of the file.
    dump_path : bool
        Whether the configuration has the path, or only the name.

    Returns
    -------
    str
        The path or the name.
    """
    return filename if dump_path else os.path.basename(filename)
