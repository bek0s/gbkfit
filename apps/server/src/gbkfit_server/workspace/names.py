"""
The names of files and folders: which clients can give, those for copies
and for files being written; and what people call a run.
"""

import itertools
import re
import uuid
from collections.abc import Iterator
from pathlib import Path


__all__ = [
    'alternatives',
    'check_name',
    'check_project_name',
    'is_searched',
    'run_name',
    'run_name_of',
    'temporary_beside'
]


# The folders of programs, where nobody puts a project
_PROGRAMS = ('node_modules', '__pycache__')


def is_searched(folder: str) -> bool:
    """
    Check whether the projects in a folder of this name are looked for:
    not if it is hidden, or one of a program.
    """
    return not folder.startswith('.') and folder not in _PROGRAMS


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


def check_project_name(name: str) -> None:
    """
    Check a name for a project (see check_name).

    Raises
    ------
    ValueError
        If it is no name, or the project would not be found there (see
        is_searched).
    """
    check_name(name)
    for part in name.split('/'):
        if not is_searched(part):
            raise ValueError(
                f"'{name}' is no name of a project: those in '{part}' are "
                f"not looked for")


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


def run_name(setup: str, number: int) -> str:
    """Return what people call a run, e.g. 'disk, run 2'."""
    return f"{setup}, run {number}"


def run_name_of(folder: str) -> str:
    """
    Return what people call the run of a folder: by its setup and its
    number (see run_name), or by the folder, if it is not among the runs
    of a project.
    """
    run = re.fullmatch(r'(?:.*/)?runs/(.+)/(\d+)', folder)
    return folder if run is None else run_name(run[1], int(run[2]))
