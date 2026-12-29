"""
The pieces and the setups of a project: created, copied, renamed,
written and deleted, with what names them.
"""

import json
import os
import re
from pathlib import Path
from typing import Any

import ruamel.yaml

import gbkfit.project
from gbkfit.config import config_text
from gbkfit_server.errors import Invalid, NotFound, refusal

from .comparisons import comparison_links, replace_runs
from .folders import STUDIO_PIECES
from .names import alternatives
from .piece_files import piece_names, piece_path, studio_file
from .run_folders import check_ended, delete_runs, move_runs
from .text_files import copy_text, write_text
from .workspace import Workspace


__all__ = [
    'copy_piece',
    'create_piece',
    'delete_piece',
    'read_piece',
    'references',
    'rename_piece',
    'update_piece'
]


# The folders of the pieces whose values of parameters the Studio keeps
# in the piece of params of their name (e.g. galaxies/disk.yaml in
# params/disk.yaml): as one is renamed or deleted, that piece follows
_VALUED = ('galaxies', 'lenses')


def create_piece(
        workspace: Workspace,
        project: str,
        folder: str,
        name: str,
        content: dict[str, Any] | None = None
) -> str:
    """
    Create a piece (or a setup) of a project with its content, or
    from its template (see gbkfit.project.Project.create_piece), and
    return its path. A piece of the Studio (e.g. a comparison) is
    made with its content, or empty.

    Raises
    ------
    NotFound
        If the project does not exist.
    Invalid
        If the folder or the name is invalid.
    Exists
        If the piece does.
    """
    with workspace.writing(project):
        target = workspace.open_project(project)
        try:
            if folder not in STUDIO_PIECES:
                return workspace.relative(
                    target.create_piece(folder, name, content))
            path = studio_file(target.path, folder, name)
            if path.exists():
                raise FileExistsError(
                    f"the project has a piece '{name}' of {folder}")
            write_text(path, config_text(content or {}))
            return workspace.relative(str(path))
        except (ValueError, OSError) as e:
            raise refusal(
                e, f"cannot create the piece '{name}': {e}") from e


def references(workspace: Workspace, relative: str) -> list[dict[str, str]]:
    """
    Return the pieces and setups of a project that name one of its
    pieces (see gbkfit.project.Project.references), and of a
    dataset, the comparisons of its fits, by its path: their folders
    and names ({folder, name}).

    Raises
    ------
    NotFound
        If the piece is not one of a project.
    """
    target, folder, name = _piece_of(workspace, relative)
    comparisons = [
        source for source, linked in comparison_links(target)
        if linked == (folder, name)]
    return [
        dict(folder=other, name=other_name)
        for other, other_name
        in [*target.references(folder, name), *comparisons]]


def rename_piece(workspace: Workspace, relative: str, name: str) -> str:
    """
    Rename a piece (or a setup) of a project by its path, and the
    pieces and setups that name it with it
    (see gbkfit.project.Project.rename_piece); a galaxy or a lens
    with its piece of params (see _VALUED), and a setup with its
    runs, which the comparisons then name anew. Return its new path.

    Raises
    ------
    NotFound
        If the piece is not one of a project.
    Invalid
        If the name is invalid.
    Exists
        If a piece of the name does; or, of a setup, if the name has
        runs too (of a setup deleted).
    InUse
        If a run of the setup has not ended.
    """
    with workspace.writing(relative):
        target, folder, old = _piece_of(workspace, relative)
        try:
            if folder in STUDIO_PIECES:
                source = studio_file(target.path, folder, old)
                path = studio_file(target.path, folder, name)
                if path.exists():
                    raise FileExistsError(
                        f"the project has a piece '{name}' of {folder}")
                path.parent.mkdir(parents=True, exist_ok=True)
                source.rename(path)
                _prune(Path(target.path, folder), source.parent)
                return workspace.relative(str(path))
            valued = folder in _VALUED and old in target.names('params')
            if valued and name in target.names('params'):
                raise FileExistsError(
                    f"the project has a piece '{name}' of params")
            runs = target.runs(old) if folder == 'setups' else []
            check_ended(runs)
            if runs and target.runs(name):
                raise FileExistsError(
                    f"runs/{name} has the runs of another, deleted before")
            renamed = target.rename_piece(folder, old, name)
            if valued:
                target.rename_piece('params', old, name)
        except (ValueError, FileExistsError) as e:
            raise refusal(
                e, f"cannot rename the piece '{old}': {e}") from e
        if runs:
            moved = move_runs(target, runs, name)
            replace_runs(target, dict(zip(runs, moved, strict=True)))
        return workspace.relative(renamed)


def copy_piece(workspace: Workspace, relative: str) -> tuple[str, str]:
    """
    Copy a piece (or a setup) of a project by its path, its text as
    it is, under the first free name after its own (e.g. disk_copy,
    disk_copy_2), and return the folder and the name of the copy. A
    galaxy or a lens goes with its piece of params (see _VALUED); a
    setup without its runs; a dataset names the files of data of
    the other, which stay while either does (see delete_data).

    Raises
    ------
    NotFound
        If the piece is not one of a project.
    Invalid
        If it has two files.
    """
    with workspace.writing(relative):
        target, folder, name = _piece_of(workspace, relative)
        # The pieces to copy: of its name, in each of these folders
        folders = [folder]
        if folder in _VALUED and name in target.names('params'):
            folders.append('params')
        # A copy of a copy is another of the first; a name is taken by
        # the values, or the runs, that it would find too
        taken = {
            *piece_names(target, folder),
            *(target.names('params') if folder in _VALUED else ()),
            *(run.setup for run in target.runs() if folder == 'setups')}
        first = re.sub(r'_copy(_\d+)?$', '', name)
        copy = next(
            other for other in alternatives(f'{first}_copy')
            if other not in taken)
        for each in folders:
            source = piece_path(target, each, name)
            if source is None:
                raise Invalid(f"the piece '{name}' of {each} has two files")
            copy_text(
                source, source.with_name(Path(copy).name + source.suffix))
        return folder, copy


def update_piece(
        workspace: Workspace, relative: str, content: dict[str, Any]
) -> None:
    """
    Write the content of a piece (or a setup) of a project by its
    path (see gbkfit.project.Project.update_piece: its comments
    stay; those of a piece of the Studio go).

    Raises
    ------
    NotFound
        If the piece is not one of a project.
    """
    with workspace.writing(relative):
        target, folder, name = _piece_of(workspace, relative)
        if folder not in STUDIO_PIECES:
            target.update_piece(folder, name, content)
            return
        write_text(
            studio_file(target.path, folder, name), config_text(content))


def delete_piece(
        workspace: Workspace, relative: str, runs: bool = False) -> None:
    """
    Delete a piece (or a setup) of a project by its path; its files
    of data stay. A galaxy or a lens goes with its piece of params
    (see _VALUED): a new one of its name starts from its defaults.
    The runs of a setup stay, unless they are to go with it (runs).

    Raises
    ------
    NotFound
        If the piece is not one of a project.
    InUse, Invalid
        If a run that is to go cannot (see delete_runs); nothing is
        then deleted.
    """
    with workspace.writing(relative):
        target, folder, name = _piece_of(workspace, relative)
        if folder == 'setups' and runs:
            gone = target.runs(name)
            delete_runs(gone)
            replace_runs(target, dict.fromkeys(gone))
        if folder not in STUDIO_PIECES:
            target.delete_piece(folder, name)
            if folder in _VALUED and name in target.names('params'):
                target.delete_piece('params', name)
            return
        path = studio_file(target.path, folder, name)
        path.unlink()
        _prune(Path(target.path, folder), path.parent)


def _piece_of(
        workspace: Workspace, relative: str
) -> tuple[gbkfit.project.Project, str, str]:
    """
    Return the project of a piece (or a setup) by its path, and its
    folder and name.

    Raises
    ------
    NotFound
        If the file is not a piece of a project.
    """
    path = workspace.path(relative)
    try:
        target = gbkfit.project.find(path)
    except ValueError as e:
        raise NotFound(str(e)) from e
    parts = Path(os.path.relpath(path, target.path)).parts \
        if target is not None else ()
    if target is None or len(parts) < 2 or not os.path.isfile(path):
        raise NotFound(f"no piece '{relative}'")
    folder, name = parts[0], Path(*parts[1:]).with_suffix('').as_posix()
    if piece_path(target, folder, name) != Path(path):
        raise NotFound(f"no piece '{relative}'")
    return target, folder, name


def read_piece(workspace: Workspace, relative: str) -> dict[str, Any]:
    """
    Return a piece (or a setup) of a project: the options of its
    file.

    Raises
    ------
    NotFound
        If the file does not exist.
    Invalid
        If it is not YAML (or JSON, by its extension), or not a
        dictionary.
    """
    text = workspace.read_text(relative)
    try:
        piece = json.loads(text) if relative.endswith('.json') \
            else ruamel.yaml.YAML(typ='safe').load(text)
    except (ruamel.yaml.YAMLError, json.JSONDecodeError) as e:
        raise Invalid(f"cannot read '{relative}': {e}") from e
    if not isinstance(piece, dict):
        raise Invalid(f"'{relative}' is not a dictionary of options")
    return piece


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
