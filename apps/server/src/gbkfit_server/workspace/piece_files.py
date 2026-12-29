"""
The files of the pieces of a project, by their folders and names: those
that the library knows (see gbkfit.project), and those of the Studio
(see STUDIO_PIECES), which are found and changed here in the same way.
"""

import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import gbkfit.project
from gbkfit.config import config_text
from gbkfit_server.errors import NotFound, input_errors
from gbkfit_server.model import Model

from .folders import STUDIO_PIECES, PieceFolder
from .text_files import write_text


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
    """A piece (or a setup) of a project: its folder and its name."""
    folder: PieceFolder
    name: str
    """Its path in the folder, without .yaml."""


def piece_names(project: gbkfit.project.Project, folder: str) -> list[str]:
    """
    Return the names of the pieces (or the setups) of a folder of a
    project, in order.
    """
    if folder in STUDIO_PIECES:
        return [name for name, _ in studio_pieces_of(project.path, folder)]
    return project.names(folder)


def studio_pieces_of(
        project: str, folder: str
) -> Iterator[tuple[str, Path]]:
    """
    Yield the pieces of the Studio of a folder of a project (its path):
    their names and files, in the order of the names.
    """
    base = Path(project, folder)
    for path in sorted(base.rglob('*.yaml')):
        yield path.relative_to(base).with_suffix('').as_posix(), path


def piece_file(
        project: gbkfit.project.Project, folder: str, name: str) -> Path:
    """
    Return the file of a piece (or a setup) of a project, or that of a
    new one.

    Raises
    ------
    ValueError
        If the name is not a path in the folder, or the piece has two
        files.
    """
    if folder not in STUDIO_PIECES:
        return Path(project.piece_file(folder, name))
    base = Path(project.path, folder)
    path = Path(os.path.normpath(base / f'{name}.yaml'))
    if os.path.isabs(name) or not path.is_relative_to(base):
        raise ValueError(
            f"the name of a piece must be a path in {folder}/; it is "
            f"'{name}'")
    return path


def create_file(
        project: gbkfit.project.Project, folder: str, name: str,
        content: Mapping[str, Any] | None = None
) -> None:
    """
    Create the file of a piece with its content, or from the template of
    its folder (see gbkfit.project.TEMPLATES); of the Studio, or empty.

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
    Write the content of a piece: its options that change, so that its
    comments stay (see gbkfit.project.Project.update_piece); of the
    Studio, all of it.
    """
    if folder not in STUDIO_PIECES:
        project.update_piece(folder, name, content)
        return
    write_text(piece_file(project, folder, name), config_text(content))


def rename_file(
        project: gbkfit.project.Project, folder: str, name: str, new: str
) -> None:
    """
    Rename a piece, and the pieces and setups that name it with it
    (see gbkfit.project.Project.rename_piece).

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
    """Delete the file of a piece; what names it still does."""
    if folder not in STUDIO_PIECES:
        project.delete_piece(folder, name)
        return
    path = piece_file(project, folder, name)
    path.unlink()
    _prune(Path(project.path, folder), path.parent)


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
    Remove a folder of a piece gone and those above it that it leaves
    empty, up to the folder of its kind (base).
    """
    while folder != base and folder.is_relative_to(base):
        try:
            folder.rmdir()
        except OSError:
            break
        folder = folder.parent
