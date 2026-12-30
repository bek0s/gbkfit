"""
The names that a project can have, the folders that are searched for
projects, and what people call a run.
"""

import re

from gbkfit_server.files.names import check_name


__all__ = [
    'check_project_name',
    'is_searched',
    'run_name',
    'run_name_of'
]


# The folders of programs, where nobody puts a project
_PROGRAMS = ('node_modules', '__pycache__')


def is_searched(folder: str) -> bool:
    """
    Check whether the projects in a folder of this name are looked for:
    not if it is hidden, or one of a program.
    """
    return not folder.startswith('.') and folder not in _PROGRAMS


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
