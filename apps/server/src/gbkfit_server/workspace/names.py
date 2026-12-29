"""
The names that files and folders can have: those that clients give, and
those for copies and for files being written.
"""

import itertools
import uuid
from collections.abc import Iterator
from pathlib import Path


__all__ = [
    'alternatives',
    'check_name',
    'temporary_beside'
]


def check_name(name: str) -> None:
    """
    Check a name for a piece or a project: a path in its folder, each of
    whose parts is a name.

    Raises
    ------
    ValueError
        If a part is empty, '.' or '..'.
    """
    if any(part in ('', '.', '..') for part in name.split('/')):
        raise ValueError(
            f"'{name}' is no name: a part of it is empty, '.' or '..'")


def alternatives(name: str) -> Iterator[str]:
    """
    Yield a name, then numbered (e.g. disk_copy, disk_copy_2, ...).
    """
    yield name
    for number in itertools.count(2):
        yield f'{name}_{number}'


def temporary_beside(path: Path) -> Path:
    """
    Return a temporary file beside a file, which is written first and
    then replaces it, so that readers see the old file or the whole new
    one.
    """
    return path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
