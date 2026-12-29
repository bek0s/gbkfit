"""
The files of the pieces of a project, by their folders and names: those
that the library knows (see gbkfit.project), and those of the Studio.
"""

import os
from collections.abc import Iterator
from pathlib import Path

from pydantic import BaseModel

import gbkfit.project
from gbkfit_server.errors import NotFound, input_errors


__all__ = [
    'STUDIO_PIECES',
    'PieceReference',
    'piece_names',
    'piece_path',
    'setup_file',
    'studio_file',
    'studio_pieces_of'
]


# The folders of the pieces of the Studio, which the library does not
# know and the workspace writes itself: comparisons, of the results of
# fits side by side (their options a dictionary: 'runs', the runs whose
# best fits they compare, by their folders relative to the project,
# e.g. 'runs/disk/2')
STUDIO_PIECES = ('comparisons',)


class PieceReference(BaseModel):
    """A piece (or a setup) of a project: its folder and name."""
    folder: str
    name: str


def studio_file(project: str, folder: str, name: str) -> Path:
    """
    Return the file of a piece of the Studio of a project (absolute) by
    its folder and name.

    Raises
    ------
    ValueError
        If the name is not a path in the folder.
    """
    base = Path(project, folder)
    path = Path(os.path.normpath(base / f'{name}.yaml'))
    if os.path.isabs(name) or not path.is_relative_to(base):
        raise ValueError(
            f"the name of a piece must be a path in {folder}/; it is "
            f"'{name}'")
    return path


def studio_pieces_of(
        project: str, folder: str
) -> Iterator[tuple[str, Path]]:
    """
    Yield the pieces of the Studio of a project of a folder: their names
    and files, in the order of the names.
    """
    base = Path(project, folder)
    for path in sorted(base.rglob('*.yaml')):
        yield path.relative_to(base).with_suffix('').as_posix(), path


def piece_names(project: gbkfit.project.Project, folder: str) -> list[str]:
    """
    Return the names of the pieces (or the setups) of a project of a
    folder, or of the pieces of its Studio.
    """
    if folder in STUDIO_PIECES:
        return [name for name, _ in studio_pieces_of(project.path, folder)]
    return project.names(folder)


def piece_path(
        project: gbkfit.project.Project, folder: str, name: str
) -> Path | None:
    """
    Return the file of a piece (or a setup) of a project, or of a piece
    of its Studio, by its folder and name; None if the folder is not one
    of pieces, or the piece has two files.
    """
    if folder in STUDIO_PIECES:
        try:
            return studio_file(project.path, folder, name)
        except ValueError:
            return None
    try:
        return Path(project.piece_file(folder, name))
    except ValueError:
        return None


def setup_file(project: gbkfit.project.Project, name: str) -> str:
    """
    Return the file of a setup of a project (absolute).

    Raises
    ------
    NotFound
        If the project has no such setup.
    Invalid
        If the setup has two files.
    """
    if name not in project.names('setups'):
        raise NotFound(f"no setup '{name}'")
    with input_errors():
        return project.piece_file('setups', name)
