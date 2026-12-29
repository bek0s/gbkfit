"""
The revisions of what a project has: each a word that changes with it,
so that a client can say on which it based a change, and tell whether
what it read is still so.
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

# The folder of its data
_DATA = 'data'

# What a change is based on that is for whatever is there now
ANY = '*'


def revision_of(value: Any) -> str:
    """
    Return the revision of a value of JSON (e.g. the options of a
    piece): that of the same values, numbers whatever their type (2 and
    2.0), and options in any order.
    """
    numbers = json.loads(json.dumps(value, default=str), parse_int=float)
    return _digest(json.dumps(numbers, sort_keys=True))


def check_revision(what: str, revision: str, based_on: str) -> None:
    """
    Check that what a client changes is as it read it.

    Parameters
    ----------
    what : str
        What it is, for the message.
    revision : str
        Its revision now.
    based_on : str
        That which the client read, or ANY.

    Raises
    ------
    Changed
        If it is another.
    """
    if based_on not in (ANY, revision):
        raise Changed(f"{what} changed since it was read")


def project_revision(project: str) -> str | None:
    """
    Return the revision of a project (its folder): of its pieces, its
    notes and its data, by the names of their files, their times and
    their sizes, not by what they have. None if it is not there.
    """
    if not os.path.isfile(os.path.join(project, gbkfit.project.MARKER)):
        return None
    return _files_revision(itertools.chain(
        (os.path.join(project, name)
         for name in (gbkfit.project.MARKER, NOTES)),
        *(_files_in(project, folder) for folder in (*PIECE_FOLDERS, _DATA))))


def data_revision(project: str) -> str:
    """Return that of the data of a project alone (its folder)."""
    return _files_revision(_files_in(project, _DATA))


def _files_revision(files: Iterable[str]) -> str:
    """Return the revision of files, those that are there."""
    states = []
    for file in files:
        with contextlib.suppress(FileNotFoundError):
            stat = os.stat(file)
            states.append((file, stat.st_mtime_ns, stat.st_size))
    return _digest(repr(sorted(states)))


def _files_in(project: str, inside: str) -> Iterator[str]:
    """
    Yield the files in a folder of a project, but the hidden ones (e.g.
    those being written).
    """
    for folder, folders, names in os.walk(os.path.join(project, inside)):
        folders[:] = [name for name in folders if name[0] != '.']
        yield from (
            os.path.join(folder, name) for name in names if name[0] != '.')


def _digest(text: str) -> str:
    """Return a short word that changes with a text."""
    return hashlib.blake2b(text.encode(), digest_size=10).hexdigest()
