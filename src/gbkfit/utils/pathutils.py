"""
Helpers for paths of files and directories.
"""

import os
import pathlib
import uuid
from collections.abc import Callable


__all__ = [
    'unique_path',
    'write_atomic'
]


def unique_path(path: str | os.PathLike) -> pathlib.Path:
    """
    Return a path that does not exist yet: the path itself, or else it
    with '_1', '_2', etc. added to its name (before the extension).

    The path is not created, so another process may take it first; a
    caller that creates it should try again then.

    Parameters
    ----------
    path : str or PathLike
        The path of a file or a directory.

    Returns
    -------
    pathlib.Path
        The first of the paths that does not exist.
    """
    path = pathlib.Path(path)
    if not path.exists():
        return path
    base, ext = path.stem, path.suffix
    i = 1
    while (new_path := path.with_name(f"{base}_{i}{ext}")).exists():
        i += 1
    return new_path


def write_atomic(filename: str, write: Callable[[str], None]) -> None:
    """
    Write a file atomically: write it to a temporary file next to it,
    then rename that over it, so that readers see the old file or the
    new one, never a part (and a write that fails leaves the old one).

    Parameters
    ----------
    filename : str
        The file.
    write : Callable
        What writes the file, given the name to write it to.
    """
    directory, name = os.path.split(os.path.abspath(filename))
    os.makedirs(directory, exist_ok=True)
    # A unique name, rather than a tempfile, whose files only their
    # owner can read
    temporary = os.path.join(directory, f'.{name}.{uuid.uuid4().hex}.tmp')
    try:
        write(temporary)
        os.replace(temporary, filename)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise
