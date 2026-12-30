"""
Revisions of the content of a project. A revision is a short text that
changes whenever the content changes. A client can say which revision it
has edited, and can tell whether what it has read is still current.
"""

import contextlib
import hashlib
import itertools
import json
import os
from collections.abc import Iterable, Iterator
from typing import Any

import gbkfit.project
from gbkfit_server.errors import Changed

from .folders import PIECE_FOLDERS


__all__ = [
    'ANY',
    'NOTES',
    'check_revision',
    'data_revision',
    'project_revision',
    'revision_of'
]


# The file of the notes of a project
NOTES = 'README.md'

# The folder of the data files of a project
_DATA = 'data'

# The revision of a request that applies to any revision
ANY = '*'


def revision_of(value: Any) -> str:
    """
    Return the revision of a JSON value, e.g. of the options of a piece.
    The order of the options does not matter, nor does the type of a
    number, e.g. 2 and 2.0.
    """
    numbers = json.loads(json.dumps(value, default=str), parse_int=float)
    return _digest(json.dumps(numbers, sort_keys=True))


def check_revision(what: str, revision: str, based_on: str) -> None:
    """
    Check that a client has read the current revision.

    Parameters
    ----------
    what : str
        The words for the thing in the message, e.g. 'the notes'.
    revision : str
        The current revision.
    based_on : str
        The revision that the client has read, or ANY.

    Raises
    ------
    Changed
        If the revisions differ.
    """
    if based_on not in (ANY, revision):
        raise Changed(f"{what} changed since it was read")


def project_revision(project: str) -> str | None:
    """
    Return the revision of a project, or None if the folder is not a
    project. The revision covers the pieces, the notes and the data
    files, by the names, times and sizes of the files. The files are not
    read.
    """
    if not os.path.isfile(os.path.join(project, gbkfit.project.MARKER)):
        return None
    return _files_revision(itertools.chain(
        (os.path.join(project, name)
         for name in (gbkfit.project.MARKER, NOTES)),
        *(_files_in(project, folder) for folder in (*PIECE_FOLDERS, _DATA))))


def data_revision(project: str) -> str:
    """Return the revision of the data files of a project."""
    return _files_revision(_files_in(project, _DATA))


def _files_revision(files: Iterable[str]) -> str:
    """Return the revision of files. Missing files are left out."""
    states = []
    for file in files:
        with contextlib.suppress(FileNotFoundError):
            stat = os.stat(file)
            states.append((file, stat.st_mtime_ns, stat.st_size))
    return _digest(repr(sorted(states)))


def _files_in(project: str, inside: str) -> Iterator[str]:
    """
    Yield the files in a folder of a project, except hidden ones, e.g.
    files that are being written.
    """
    for folder, folders, names in os.walk(os.path.join(project, inside)):
        folders[:] = [name for name in folders if name[0] != '.']
        yield from (
            os.path.join(folder, name) for name in names if name[0] != '.')


def _digest(text: str) -> str:
    """Return a short text that is different for every other text."""
    return hashlib.blake2b(text.encode(), digest_size=10).hexdigest()
