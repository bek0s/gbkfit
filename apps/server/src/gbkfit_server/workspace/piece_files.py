"""
The files of the pieces of a project. The library handles the files of
its own folders (see gbkfit.project). The functions here do the same for
the folders of the Studio (see STUDIO_PIECES).
"""

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import gbkfit.project
from gbkfit.config import config_text
from gbkfit_server.errors import NotFound, input_errors
from gbkfit_server.files.names import check_name
from gbkfit_server.files.text import write_text
from gbkfit_server.model import Model

from .folders import STUDIO_PIECES, PieceFolder


__all__ = [
    'PieceRef',
    'create_file',
    'delete_file',
    'piece_file',
    'piece_names',
    'rename_file',
    'setup_file',
    'studio_pieces_of',
    'update_file'
]


class PieceRef(Model):
    """A piece of a project, by its folder and its name."""
    folder: PieceFolder
    name: str
    """The path of the file in the folder, without .yaml."""


def piece_names(project: gbkfit.project.Project, folder: str) -> list[str]:
    """
    Return the names of the pieces in a folder of a project, in order.
    """
    if folder in STUDIO_PIECES:
        return [name for name, _ in studio_pieces_of(project.path, folder)]
    return project.names(folder)


def studio_pieces_of(
        project: str, folder: str
) -> Iterator[tuple[str, Path]]:
    """
    Yield the names and the files of the pieces in a folder of the
    Studio, in the order of the names. `project` is the path of the
    project.
    """
    base = Path(project, folder)
    for path in sorted(base.rglob('*.yaml')):
        yield path.relative_to(base).with_suffix('').as_posix(), path


def piece_file(
        project: gbkfit.project.Project, folder: str, name: str) -> Path:
    """
    Return the file of a piece. The piece need not exist yet.

    Raises
    ------
    ValueError
        If the name is not valid (see check_name), or if the piece has
        two files.
    """
    check_name(name)
    if folder not in STUDIO_PIECES:
        return Path(project.piece_file(folder, name))
    return Path(project.path, folder, f'{name}.yaml')


def create_file(
        project: gbkfit.project.Project, folder: str, name: str,
        content: Mapping[str, Any] | None = None
) -> None:
    """
    Create the file of a piece.

    Parameters
    ----------
    project : Project
        The project.
    folder, name : str
        The folder and the name of the piece.
    content : dict, optional
        The options of the piece. The default is the template of the
        folder (see gbkfit.project.TEMPLATES), or no options in a folder
        of the Studio.

    Raises
    ------
    ValueError
        If the name is not a path in the folder.
    FileExistsError
        If the piece exists.
    """
    if folder not in STUDIO_PIECES:
        project.create_piece(folder, name, content)
        return
    write_text(_free_file(project, folder, name), config_text(content or {}))


def update_file(
        project: gbkfit.project.Project, folder: str, name: str,
        content: Mapping[str, Any]
) -> None:
    """
    Write the options of a piece. Only the options that change are
    written, so the comments in the file stay (see
    gbkfit.project.Project.update_piece). A piece of the Studio is
    written as a whole.
    """
    if folder not in STUDIO_PIECES:
        project.update_piece(folder, name, content)
        return
    write_text(piece_file(project, folder, name), config_text(content))


def rename_file(
        project: gbkfit.project.Project, folder: str, name: str, new: str
) -> None:
    """
    Rename a piece, also in the pieces that name it (see
    gbkfit.project.Project.rename_piece).

    Raises
    ------
    ValueError
        If the new name is not a path in the folder.
    FileExistsError
        If a piece of the new name exists.
    """
    if folder not in STUDIO_PIECES:
        project.rename_piece(folder, name, new)
        return
    source = piece_file(project, folder, name)
    target = _free_file(project, folder, new)
    target.parent.mkdir(parents=True, exist_ok=True)
    source.rename(target)
    _prune(Path(project.path, folder), source.parent)


def delete_file(
        project: gbkfit.project.Project, folder: str, name: str) -> None:
    """
    Delete the file of a piece. Other pieces that name it are not
    changed.
    """
    if folder not in STUDIO_PIECES:
        project.delete_piece(folder, name)
        return
    path = piece_file(project, folder, name)
    path.unlink()
    _prune(Path(project.path, folder), path.parent)


def setup_file(project: gbkfit.project.Project, name: str) -> str:
    """
    Return the absolute path of the file of a setup.

    Raises
    ------
    NotFound
        If the project has no setup of this name.
    Invalid
        If the setup has two files.
    """
    if name not in project.names('setups'):
        raise NotFound(f"no setup '{name}'")
    with input_errors():
        return project.piece_file('setups', name)


def _free_file(
        project: gbkfit.project.Project, folder: str, name: str) -> Path:
    """
    Return the file of a new piece of the Studio.

    Raises
    ------
    FileExistsError
        If the piece exists.
    """
    path = piece_file(project, folder, name)
    if path.exists():
        raise FileExistsError(f"the project has a piece '{name}' of {folder}")
    return path


def _prune(base: Path, folder: Path) -> None:
    """
    Remove a folder and the folders above it, as long as they are empty.
    The folder `base` stays.
    """
    while folder != base and folder.is_relative_to(base):
        try:
            folder.rmdir()
        except OSError:
            break
        folder = folder.parent
