"""
The names that a project can have, the folders that are searched for
projects, and the names of runs for people.
"""

import re

from gbkfit_server.files.names import check_name


__all__ = [
    'check_project_name',
    'is_searched',
    'run_name',
    'run_name_of'
]


# Folders of programs, which never contain projects
_PROGRAMS = ('node_modules', '__pycache__')


def is_searched(folder: str) -> bool:
    """
    Check whether folders of this name are searched for projects. Hidden
    folders and folders of programs are not.
    """
    return not folder.startswith('.') and folder not in _PROGRAMS


def check_project_name(name: str) -> None:
    """
    Check a name for a new project (see check_name).

    Raises
    ------
    ValueError
        If the name is not valid, or if the project would be in a folder
        that is not searched for projects (see is_searched).
    """
    check_name(name)
    for part in name.split('/'):
        if not is_searched(part):
            raise ValueError(
                f"'{name}' is no name of a project: those in '{part}' are "
                f"not looked for")


def run_name(setup: str, number: int) -> str:
    """Return the name of a run for people, e.g. 'disk, run 2'."""
    return f"{setup}, run {number}"


def run_name_of(folder: str) -> str:
    """
    Return the name for people of the run in a folder (see run_name). If
    the folder is not one of the runs of a project, return the folder.
    """
    run = re.fullmatch(r'(?:.*/)?runs/(.+)/(\d+)', folder)
    return folder if run is None else run_name(run[1], int(run[2]))
