"""
The project tasks: create a project (see gbkfit.project).
"""

import logging

import gbkfit.project


__all__ = [
    'project_create'
]


_log = logging.getLogger(__name__)


def project_create(path: str) -> None:
    """
    Create a project: its folder, if needed, its marker, and the folders
    of its pieces, setups, data and runs (see gbkfit.project.create).

    Parameters
    ----------
    path : str
        The folder of the project; a folder of files becomes a project
        with them.

    Raises
    ------
    FileExistsError
        If the folder is a project already.
    """
    project = gbkfit.project.create(path)
    _log.info(f"created the project {project.path}")
