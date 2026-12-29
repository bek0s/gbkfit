"""
The pieces and the setups of projects: read, created, copied, written,
renamed and deleted, with what goes with them. A galaxy or a lens is one
with the values of its parameters (see folders.VALUED), and a setup with
its runs.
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
from gbkfit_server.model import Model, Options, Problem, Time

from .changes import RenamedPiece
from .comparisons import replace_runs
from .folders import VALUED, PieceFolder
from .names import alternatives
from .piece_files import (
    PieceRef,
    create_file,
    delete_file,
    piece_file,
    piece_names,
    rename_file,
    update_file,
)
from .revisions import ANY, check_revision, revision_of
from .run_folders import check_ended, delete_runs, move_runs
from .text_files import all_or_none, copy_text, options_of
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
    """A name for a piece: its path in its folder, without .yaml."""
    name: str


class PieceContent(Model):
    """What a piece (or a setup) has."""
    content: Options
    values: Options | None = None
    """
    Those of the parameters of a galaxy or a lens ({}: none is given);
    null of any other piece.
    """


class Piece(PieceRef, PieceContent):
    """A piece (or a setup) of a project."""
    project: str
    file: str
    """Its file, in the workspace."""
    modified: Time
    revision: str
    """It changes with its content and its values."""


class UnreadablePiece(PieceRef):
    """A piece (or a setup) of a project whose file cannot be read."""
    file: str
    problems: tuple[Problem, ...]


class NewFromTemplate(PieceRef):
    """A new piece, of the template of its folder."""
    kind: Literal['template'] = 'template'
    project: str


class NewFromContent(PieceRef, PieceContent):
    """A new piece, of its content."""
    kind: Literal['content'] = 'content'
    project: str


class NewFromCopy(Model):
    """
    A new piece, a copy of another of its folder: with the values of a
    galaxy or a lens, without the runs of a setup.
    """
    kind: Literal['copy'] = 'copy'
    project: str
    folder: PieceFolder
    source: str
    """The name of the piece to copy."""
    name: str | None = None
    """By default the first free one after it (e.g. disk_copy_2)."""


type NewPiece = Annotated[
    NewFromTemplate | NewFromContent | NewFromCopy,
    Field(discriminator='kind')]


class PieceText(Model):
    """
    The text of a piece, as a project writes it: YAML in block style,
    with small leaves inline.
    """
    text: str


def piece_text(content: Mapping[str, Any]) -> PieceText:
    """Return the text of a piece of its options."""
    return PieceText(text=config_text(content))


def piece_path(
        workspace: Workspace, project: str, folder: str, name: str) -> str:
    """
    Return the file of a piece in the workspace.

    Raises
    ------
    NotFound
        If the project does not exist, or has no such piece.
    Invalid
        If the name is not a path in the folder, or it has two files.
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
        If its file, or that of its values, cannot be read.
    """
    return _read(workspace, workspace.open_project(project), folder, name)


def read_pieces(
        workspace: Workspace, project: str, folder: str
) -> tuple[Piece | UnreadablePiece, ...]:
    """
    Return the pieces of a folder of a project, by their names, those
    that cannot be read too.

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
    Create a piece of a project; a galaxy or a lens with its values, or
    neither.

    Raises
    ------
    NotFound
        If the project does not exist, or has no piece to copy.
    Invalid
        If the name is invalid, or the values of a galaxy or a lens are
        missing.
    Exists
        If the name is taken: by a piece, or, of a galaxy or a lens, by
        values that it would find.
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
    Write what a piece has, and return it as it is then: the options
    that change (its comments stay), and the values of a galaxy or a
    lens, all or none. What it has already is not written.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    project, folder, name : str
        The path of the project, and the folder and the name of the
        piece.
    new : PieceContent
        What it is to have.
    based_on : str
        The revision of the piece that this is a change of, or ANY.

    Raises
    ------
    NotFound
        If the project does not exist, or has no such piece.
    Changed
        If the piece is of another revision, and other than this.
    Invalid
        If it cannot be read, or the values of a galaxy or a lens are
        missing.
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
    Rename a piece, and what names it with it: a galaxy or a lens with
    its values, and a setup with its runs, which the comparisons then
    name anew.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    project, folder, name : str
        The path of the project, and the folder and the name of the
        piece.
    new : str
        Its new name.
    based_on : str
        The revision of the piece that the client read, or ANY.

    Raises
    ------
    NotFound
        If the project does not exist, or has no such piece.
    Changed
        If the piece is of another revision.
    Invalid
        If the name is invalid, or the piece cannot be read.
    Exists
        If a piece of the name does; or, of a galaxy or a lens, values
        of it; or, of a setup, runs of it (of a setup deleted).
    InUse
        If a run of the setup has not ended.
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
            check_ended(runs)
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
    Delete a piece; what names it still does, and its files of data
    stay. A galaxy or a lens goes with its values: a new one of its name
    starts from its defaults.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    project, folder, name : str
        The path of the project, and the folder and the name of the
        piece.
    based_on : str
        The revision of the piece that the client read, or ANY.
    with_runs : bool, optional
        Whether the runs of a setup go with it; else they stay.

    Raises
    ------
    NotFound
        If the project does not exist, or has no such piece.
    Changed
        If the piece is of another revision.
    InUse, Invalid
        If a run that is to go cannot (see delete_runs); nothing is
        then deleted.
    """
    with workspace.writing(project):
        target = workspace.open_project(project)
        files = _existing(target, folder, name)
        # One that cannot be read can be deleted, whatever it has
        if based_on != ANY:
            check_revision(
                f"the piece '{name}' of {folder}",
                _read(workspace, target, folder, name).revision, based_on)
        if folder == 'setups' and with_runs:
            gone = target.runs(name)
            delete_runs(gone)
            replace_runs(target, dict.fromkeys(gone))
        with all_or_none(files.values()):
            for each, file in files.items():
                if file.is_file():
                    delete_file(target, each, name)


def _read_options(workspace: Workspace, relative: str) -> dict[str, Any]:
    """
    Return the options of a file of a workspace: of a piece, or of the
    configuration of a run; to read only (see options_of).

    Raises
    ------
    NotFound
        If the file does not exist.
    Invalid
        If it is not YAML (or JSON, by its extension), or not a
        dictionary.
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
    """Return a piece of a project (see read_piece)."""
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
    """Return the revision of what a piece has."""
    return revision_of([piece.content, piece.values])


def _read_values(workspace: Workspace, file: Path) -> Options:
    """
    Return the values of the parameters of a galaxy or a lens: the
    properties of its piece of params, if it has one, of its file.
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
    Write the values of the parameters of a galaxy or a lens in its
    piece of params, whose other options stay (e.g. its priors), or in a
    new one.
    """
    if piece_file(project, 'params', name).is_file():
        params = project.piece('params', name)
        update_file(project, 'params', name, params | dict(properties=values))
    else:
        create_file(project, 'params', name, dict(properties=values))


def _check_values(folder: str, piece: PieceContent) -> None:
    """
    Check that a galaxy or a lens has values, and any other piece none.

    Raises
    ------
    Invalid
        If not.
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
    Return the file of a piece, and of a galaxy or a lens that of its
    values, by their folders; either may not be there.

    Raises
    ------
    ValueError
        If the name is not a path in the folder, or it has two files.
    """
    folders = (folder, 'params') if folder in VALUED else (folder,)
    return {each: piece_file(project, each, name) for each in folders}


def _existing(
        project: gbkfit.project.Project, folder: str, name: str
) -> dict[str, Path]:
    """
    Return the files of a piece that a project has (see _files_of).

    Raises
    ------
    NotFound
        If it does not have it.
    Invalid
        If the name is not a path in the folder, or it has two files.
    """
    try:
        files = _files_of(project, folder, name)
    except ValueError as e:
        raise Invalid(str(e)) from e
    if not files[folder].is_file():
        raise NotFound(f"no piece '{name}' of {folder}")
    return files


def _files_that_name(project: gbkfit.project.Project) -> list[Path]:
    """Return the files of the pieces and setups that name others."""
    return [
        file for folder in ('observations', 'setups')
        for file in Path(project.path, folder).rglob('*') if file.is_file()]


def _check_free(
        project: gbkfit.project.Project, folder: str, name: str) -> None:
    """
    Check that a name is free for a new piece: also, for a galaxy or a
    lens, of values that it would find.

    Raises
    ------
    FileExistsError
        If it is taken.
    """
    for each, file in _files_of(project, folder, name).items():
        if file.exists():
            raise FileExistsError(
                f"the project has a piece '{name}' of {each}")


def _free_copy_name(
        project: gbkfit.project.Project, folder: str, source: str) -> str:
    """
    Return the first free name for a copy of a piece after its own (e.g.
    disk_copy, disk_copy_2): one that no piece of the folder has, nor
    any values or runs that it would find.
    """
    taken = {
        *piece_names(project, folder),
        *(project.names('params') if folder in VALUED else ()),
        *(run.setup for run in project.runs() if folder == 'setups')}
    # A copy of a copy is another of the first
    first = re.sub(r'_copy(_\d+)?$', '', source)
    return next(
        name for name in alternatives(f'{first}_copy') if name not in taken)


def _copy_files(
        project: gbkfit.project.Project, folder: str, source: str,
        targets: Mapping[str, Path]
) -> None:
    """
    Copy the files of a piece as they are, comments and format too, to
    others, by their folders.

    Raises
    ------
    NotFound
        If the project has no such piece.
    """
    for each, file in _existing(project, folder, source).items():
        if file.is_file():
            copy_text(file, targets[each].with_suffix(file.suffix))
