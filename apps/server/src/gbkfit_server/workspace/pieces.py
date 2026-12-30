"""
The pieces of projects: read, created, copied, written, renamed and
deleted. A galaxy or a lens includes the values of its parameters (see
folders.VALUED). The runs of a setup are renamed with it, and can be
deleted with it.
"""

import datetime
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

import ruamel.yaml
from pydantic import Field

import gbkfit.project
from gbkfit.config import config_text
from gbkfit_server.errors import Invalid, NotFound, refusal
from gbkfit_server.files.names import alternatives
from gbkfit_server.files.text import all_or_none, copy_text, options_of
from gbkfit_server.model import Model, Options, Problem, Time

from .changes import RenamedPiece
from .comparisons import replace_runs
from .folders import VALUED, PieceFolder
from .piece_files import (
    PieceRef,
    create_file,
    delete_file,
    piece_file,
    piece_names,
    rename_file,
    update_file,
)
from .project_runs import delete_project_runs
from .revisions import ANY, check_revision, revision_of
from .run_folders import move_runs
from .workspace import Workspace


__all__ = [
    'NewFromContent',
    'NewFromCopy',
    'NewFromTemplate',
    'NewPiece',
    'Piece',
    'PieceContent',
    'PieceName',
    'PieceText',
    'UnreadablePiece',
    'create_piece',
    'delete_piece',
    'piece_path',
    'piece_text',
    'read_piece',
    'read_pieces',
    'rename_piece',
    'write_piece'
]


class PieceName(Model):
    """A name for a piece: its path in the folder, without .yaml."""
    name: str


class PieceContent(Model):
    """The content of a piece."""
    content: Options
    values: Options | None = None
    """
    The values of the parameters of a galaxy or a lens, {} if no value
    is given; null for any other piece.
    """


class Piece(PieceRef, PieceContent):
    """A piece of a project."""
    project: str
    file: str
    """The path of the file in the workspace."""
    modified: Time
    revision: str
    """
    The revision changes with the options and the values of the piece.
    """


class UnreadablePiece(PieceRef):
    """A piece of a project whose file cannot be read."""
    file: str
    problems: tuple[Problem, ...]


class NewFromTemplate(PieceRef):
    """A new piece from the template of its folder."""
    kind: Literal['template'] = 'template'
    project: str


class NewFromContent(PieceRef, PieceContent):
    """A new piece with the given content."""
    kind: Literal['content'] = 'content'
    project: str


class NewFromCopy(Model):
    """
    A new piece as a copy of another one in the same folder. The copy of
    a galaxy or a lens has the same values. The copy of a setup has no
    runs.
    """
    kind: Literal['copy'] = 'copy'
    project: str
    folder: PieceFolder
    source: str
    """The name of the piece to copy."""
    name: str | None = None
    """
    The name of the copy. By default it is the first free name after
    that of the source, e.g. disk_copy_2.
    """


type NewPiece = Annotated[
    NewFromTemplate | NewFromContent | NewFromCopy,
    Field(discriminator='kind')]


class PieceText(Model):
    """
    The text of a piece as projects store it: YAML in block style, with
    small values inline.
    """
    text: str


def piece_text(content: Mapping[str, Any]) -> PieceText:
    """Return the options of a piece as text."""
    return PieceText(text=config_text(content))


def piece_path(
        workspace: Workspace, project: str, folder: str, name: str) -> str:
    """
    Return the path of the file of a piece in the workspace.

    Raises
    ------
    NotFound
        If the project does not exist, or has no such piece.
    Invalid
        If the name is not a path in the folder, or if the piece has two
        files.
    """
    files = _existing(workspace.open_project(project), folder, name)
    return workspace.relative(str(files[folder]))


def read_piece(
        workspace: Workspace, project: str, folder: str, name: str) -> Piece:
    """
    Return a piece of a project.

    Raises
    ------
    NotFound
        If the project does not exist, or has no such piece.
    Invalid
        If the file of the piece or of its values cannot be read.
    """
    return _read(workspace, workspace.open_project(project), folder, name)


def read_pieces(
        workspace: Workspace, project: str, folder: str
) -> tuple[Piece | UnreadablePiece, ...]:
    """
    Return the pieces in a folder of a project, sorted by name. Pieces
    that cannot be read are included, with their problems.

    Raises
    ------
    NotFound
        If the project does not exist.
    """
    target = workspace.open_project(project)
    pieces = []
    for name in piece_names(target, folder):
        try:
            pieces.append(_read(workspace, target, folder, name))
        except Invalid as e:
            pieces.append(UnreadablePiece(
                folder=folder, name=name,
                file=workspace.relative(
                    str(Path(target.path, folder, f'{name}.yaml'))),
                problems=(
                    Problem(severity='error', path=(), message=str(e)),)))
        except NotFound:  # Deleted meanwhile
            continue
    return tuple(pieces)


def create_piece(workspace: Workspace, new: NewPiece) -> Piece:
    """
    Create a piece of a project. If the values of a galaxy or a lens
    cannot be written, the piece is not created either.

    Raises
    ------
    NotFound
        If the project does not exist, or has no piece to copy.
    Invalid
        If the name is not valid, or if the values of a galaxy or a lens
        are missing.
    Exists
        If a piece of this name exists, or if a galaxy or a lens would
        get values that already exist under this name.
    """
    with workspace.writing(new.project):
        target = workspace.open_project(new.project)
        name = new.name if not isinstance(new, NewFromCopy) \
            else new.name or _free_copy_name(target, new.folder, new.source)
        try:
            files = _files_of(target, new.folder, name)
            _check_free(target, new.folder, name)
            with all_or_none(files.values()):
                match new:
                    case NewFromCopy():
                        _copy_files(target, new.folder, new.source, files)
                    case NewFromContent():
                        _check_values(new.folder, new)
                        create_file(target, new.folder, name, new.content)
                        if new.values:
                            create_file(
                                target, 'params', name,
                                dict(properties=new.values))
                    case NewFromTemplate():
                        create_file(target, new.folder, name)
        except (ValueError, OSError) as e:
            raise refusal(
                e, f"cannot create the piece '{name}': {e}") from e
        return _read(workspace, target, new.folder, name)


def write_piece(
        workspace: Workspace, project: str, folder: str, name: str,
        new: PieceContent, based_on: str
) -> Piece:
    """
    Write the content of a piece, and return the piece.

    Only the options that change are written, so the comments in the
    file stay. The options and the values of a galaxy or a lens are
    written together, or not at all. If nothing changes, nothing is
    written.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    project, folder, name : str
        The path of the project, and the folder and the name of the
        piece.
    new : PieceContent
        The new content.
    based_on : str
        The revision of the piece that the client has edited, or ANY.

    Raises
    ------
    NotFound
        If the project does not exist, or has no such piece.
    Changed
        If the piece has another revision, and its content is not
        already the new one.
    Invalid
        If the piece cannot be read, or if the values of a galaxy or a
        lens are missing.
    """
    with workspace.writing(project):
        target = workspace.open_project(project)
        _check_values(folder, new)
        piece = _read(workspace, target, folder, name)
        if _revision(new) == piece.revision:
            return piece
        check_revision(
            f"the piece '{name}' of {folder}", piece.revision, based_on)
        with all_or_none(_existing(target, folder, name).values()):
            if revision_of(new.content) != revision_of(piece.content):
                update_file(target, folder, name, new.content)
            if revision_of(new.values) != revision_of(piece.values):
                _write_values(target, name, new.values)
        return _read(workspace, target, folder, name)


def rename_piece(
        workspace: Workspace, project: str, folder: str, name: str, new: str,
        based_on: str
) -> Piece:
    """
    Rename a piece, also in the pieces that name it. The values of a
    galaxy or a lens and the runs of a setup are renamed too, and the
    comparisons then have the new names of the runs.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    project, folder, name : str
        The path of the project, and the folder and the name of the
        piece.
    new : str
        The new name.
    based_on : str
        The revision of the piece that the client has read, or ANY.

    Raises
    ------
    NotFound
        If the project does not exist, or has no such piece.
    Changed
        If the piece has another revision.
    Invalid
        If the new name is not valid, or if the piece cannot be read.
    Exists
        If the new name is taken by a piece, by values that a galaxy or
        a lens would get, or by runs that a deleted setup has left.
    """
    with workspace.writing(project):
        target = workspace.open_project(project)
        piece = _read(workspace, target, folder, name)
        check_revision(
            f"the piece '{name}' of {folder}", piece.revision, based_on)
        files = _existing(target, folder, name)
        runs = target.runs(name) if folder == 'setups' else []
        try:
            renamed = _files_of(target, folder, new)
            _check_free(target, folder, new)
            if runs and target.runs(new):
                raise FileExistsError(
                    f"runs/{new} has the runs of another, deleted before")
            with all_or_none([
                    *files.values(), *renamed.values(),
                    *_files_that_name(target)]):
                for each, file in files.items():
                    if file.is_file():
                        rename_file(target, each, name, new)
        except (ValueError, FileExistsError) as e:
            raise refusal(
                e, f"cannot rename the piece '{name}': {e}") from e
        if runs:
            moved = move_runs(target, runs, new)
            replace_runs(target, dict(zip(runs, moved, strict=True)))
        now = _read(workspace, target, folder, new)
        workspace.tell(target.path, renamed=RenamedPiece(
            folder=now.folder, name=now.name, before=name))
        return now


def delete_piece(
        workspace: Workspace, project: str, folder: str, name: str,
        based_on: str, with_runs: bool = False
) -> None:
    """
    Delete a piece. Pieces that name it are not changed, and its data
    files stay.

    The values of a galaxy or a lens are deleted too. Otherwise a new
    piece of the same name would get them.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    project, folder, name : str
        The path of the project, and the folder and the name of the
        piece.
    based_on : str
        The revision of the piece that the client has read, or ANY.
    with_runs : bool, optional
        Whether to delete the runs of a setup too. By default they stay.

    Raises
    ------
    NotFound
        If the project does not exist, or has no such piece.
    Changed
        If the piece has another revision.
    WrongState
        If a run cannot be deleted (see delete_runs). Nothing is deleted
        in this case.
    """
    with workspace.writing(project):
        target = workspace.open_project(project)
        files = _existing(target, folder, name)
        # With ANY, a piece can be deleted even if it cannot be read
        if based_on != ANY:
            check_revision(
                f"the piece '{name}' of {folder}",
                _read(workspace, target, folder, name).revision, based_on)
        if folder == 'setups' and with_runs:
            delete_project_runs(target, target.runs(name))
        with all_or_none(files.values()):
            for each, file in files.items():
                if file.is_file():
                    delete_file(target, each, name)


def _read_options(workspace: Workspace, relative: str) -> dict[str, Any]:
    """
    Return the options in a file of the workspace, which is a piece or
    the configuration of a run. The caller must not change them (see
    options_of).

    Raises
    ------
    NotFound
        If the file does not exist.
    Invalid
        If the file is not valid YAML, or JSON if its name ends in
        .json, or if it does not contain a dictionary.
    """
    try:
        text = workspace.read_text(relative)
        options = json.loads(text) if relative.endswith('.json') \
            else options_of(text)
    except (ruamel.yaml.YAMLError, ValueError) as e:
        raise Invalid(f"cannot read '{relative}': {e}") from e
    if not isinstance(options, dict):
        raise Invalid(f"'{relative}' is not a dictionary of options")
    return options


def _read(
        workspace: Workspace, project: gbkfit.project.Project, folder: str,
        name: str
) -> Piece:
    """Return a piece of an open project (see read_piece)."""
    files = _existing(project, folder, name)
    relative = workspace.relative(str(files[folder]))
    has = PieceContent(
        content=_read_options(workspace, relative),
        values=_read_values(workspace, files['params'])
        if folder in VALUED else None)
    return Piece(
        project=workspace.relative(project.path), folder=folder, name=name,
        content=has.content, values=has.values, file=relative,
        modified=datetime.datetime.fromtimestamp(
            files[folder].stat().st_mtime, datetime.UTC),
        revision=_revision(has))


def _revision(piece: PieceContent) -> str:
    """Return the revision of the content of a piece."""
    return revision_of([piece.content, piece.values])


def _read_values(workspace: Workspace, file: Path) -> Options:
    """
    Return the parameter values of a galaxy or a lens, from its file in
    the folder params. Without this file there are no values.
    """
    if not file.is_file():
        return {}
    properties = _read_options(
        workspace, workspace.relative(str(file))).get('properties')
    return properties if isinstance(properties, dict) else {}


def _write_values(
        project: gbkfit.project.Project, name: str, values: Options | None
) -> None:
    """
    Write the parameter values of a galaxy or a lens in its file in the
    folder params. The file is created if needed. Other options in it,
    e.g. priors, stay.
    """
    if piece_file(project, 'params', name).is_file():
        params = project.piece('params', name)
        update_file(project, 'params', name, params | dict(properties=values))
    else:
        create_file(project, 'params', name, dict(properties=values))


def _check_values(folder: str, piece: PieceContent) -> None:
    """
    Check that a galaxy or a lens has values, and that any other piece
    has none.

    Raises
    ------
    Invalid
        If this is not so.
    """
    if (folder in VALUED) == (piece.values is None):
        message = "needed: those of its parameters, {} for none" \
            if folder in VALUED \
            else f"a piece of {folder} has no values"
        raise Invalid(f"values: {message}", (Problem(
            severity='error', path=('values',), message=message),))


def _files_of(
        project: gbkfit.project.Project, folder: str, name: str
) -> dict[str, Path]:
    """
    Return the file of a piece, and for a galaxy or a lens also the file
    of its values, by their folders. The files need not exist.

    Raises
    ------
    ValueError
        If the name is not a path in the folder, or if the piece has two
        files.
    """
    folders = (folder, 'params') if folder in VALUED else (folder,)
    return {each: piece_file(project, each, name) for each in folders}


def _existing(
        project: gbkfit.project.Project, folder: str, name: str
) -> dict[str, Path]:
    """
    Return the files of an existing piece (see _files_of).

    Raises
    ------
    NotFound
        If the piece does not exist.
    Invalid
        If the name is not a path in the folder, or if the piece has two
        files.
    """
    try:
        files = _files_of(project, folder, name)
    except ValueError as e:
        raise Invalid(str(e)) from e
    if not files[folder].is_file():
        raise NotFound(f"no piece '{name}' of {folder}")
    return files


def _files_that_name(project: gbkfit.project.Project) -> list[Path]:
    """Return the files of the pieces that can name other pieces."""
    return [
        file for folder in ('observations', 'setups')
        for file in Path(project.path, folder).rglob('*') if file.is_file()]


def _check_free(
        project: gbkfit.project.Project, folder: str, name: str) -> None:
    """
    Check that a name is free for a new piece. For a galaxy or a lens,
    there must be no values of this name either.

    Raises
    ------
    FileExistsError
        If the name is taken.
    """
    for each, file in _files_of(project, folder, name).items():
        if file.exists():
            raise FileExistsError(
                f"the project has a piece '{name}' of {each}")


def _free_copy_name(
        project: gbkfit.project.Project, folder: str, source: str) -> str:
    """
    Return the first free name for a copy of a piece, e.g. disk_copy or
    disk_copy_2. No piece has this name, and neither do any values or
    runs that the copy would get.
    """
    taken = {
        *piece_names(project, folder),
        *(project.names('params') if folder in VALUED else ()),
        *(run.setup for run in project.runs() if folder == 'setups')}
    # A copy of disk_copy is called disk_copy_2, not disk_copy_copy
    first = re.sub(r'_copy(_\d+)?$', '', source)
    return next(
        name for name in alternatives(f'{first}_copy') if name not in taken)


def _copy_files(
        project: gbkfit.project.Project, folder: str, source: str,
        targets: Mapping[str, Path]
) -> None:
    """
    Copy the files of a piece unchanged, with their comments.

    Parameters
    ----------
    project : Project
        The project.
    folder, source : str
        The folder and the name of the piece.
    targets : Mapping
        The new files, by their folders.

    Raises
    ------
    NotFound
        If the project has no such piece.
    """
    for each, file in _existing(project, folder, source).items():
        if file.is_file():
            copy_text(file, targets[each].with_suffix(file.suffix))
