"""
The projects of a workspace: listed, created, renamed, deleted and
migrated to the current version of the format. The caller makes sure
that no run or preparation is at work in a project that changes (see
gbkfit_server.tasks.jobs).
"""

import os
import shutil
from pathlib import Path

import gbkfit.project
from gbkfit.config import FORMAT_VERSION, ConfigError
from gbkfit.tasks.migrate import migrate
from gbkfit_server.errors import (
    Exists,
    Invalid,
    WrongState,
    input_errors,
    refusal,
)
from gbkfit_server.files.names import alternatives, temporary_beside
from gbkfit_server.files.text import write_text
from gbkfit_server.model import Model

from .names import check_project_name
from .revisions import NOTES, check_revision, revision_of
from .workspace import Workspace


__all__ = [
    'Migration',
    'MigrationRequest',
    'Notes',
    'NotesText',
    'ProjectPath',
    'ProjectSummary',
    'create_project',
    'delete_project',
    'list_projects',
    'migrate_project',
    'project_name',
    'read_notes',
    'rename_project',
    'write_notes'
]


class ProjectSummary(Model):
    """A project of the workspace."""
    path: str
    """
    The path of the folder in the workspace, which identifies the
    project; '.' if the workspace is the project.
    """
    name: str
    """The name for people."""
    problem: str | None = None
    """
    The reason why the project cannot be opened, e.g. that a newer
    GBKFIT has made it.
    """


class ProjectPath(Model):
    """The folder of a project in the workspace."""
    path: str
    """
    The path must have no part that is empty, `..`, hidden,
    `node_modules` or `__pycache__`.
    """


class MigrationRequest(Model):
    """A project to migrate to the current version of the format."""
    project: str


class Migration(Model):
    """
    A project that was migrated to the current version of the format.
    """
    project: str
    backup: str
    """
    The folder with the copy of the old project, beside the new one. The
    path is relative to the workspace, or absolute if the workspace is
    the project.
    """


class NotesText(Model):
    """A text for the notes of a project."""
    text: str


class Notes(NotesText):
    """
    The notes of a project, from its README.md. The text is empty if
    there is no such file.
    """
    revision: str


def list_projects(workspace: Workspace) -> tuple[ProjectSummary, ...]:
    """Return the projects of a workspace, sorted by path."""
    return tuple(
        ProjectSummary(
            path=path, name=project_name(workspace, path),
            problem=_problem(workspace.path(path)))
        for path in workspace.projects())


def _problem(folder: str) -> str | None:
    """
    Return the reason why a project cannot be opened; None if it can.
    """
    try:
        gbkfit.project.open(folder)
    except ValueError as e:
        return str(e)
    return None


def project_name(workspace: Workspace, relative: str) -> str:
    """
    Return the name of a project for people. This is its path, or the
    name of the folder of the workspace if the workspace is the project.
    """
    return relative if relative != '.' \
        else os.path.basename(workspace.root) or workspace.root


def create_project(workspace: Workspace, relative: str) -> None:
    """
    Create a project (see gbkfit.project.create).

    Raises
    ------
    Exists
        If the folder is already a project.
    Invalid
        If the name is not valid (see check_project_name), if the folder
        is inside another project, or if it cannot be created.
    """
    try:
        check_project_name(relative)
        path = workspace.path(relative)
        if (outer := gbkfit.project.find(path)) is not None:
            kind = Exists if outer.path == path else Invalid
            raise kind(
                f"'{relative}' is in the project "
                f"'{workspace.relative(outer.path)}'")
        workspace.tell(gbkfit.project.create(path).path)
    except (OSError, ValueError) as e:
        raise refusal(
            e, f"cannot create the project '{relative}': {e}") from e


def rename_project(workspace: Workspace, relative: str, to: str) -> str:
    """
    Move a project to another folder of the workspace, and return its
    new path. The pieces name their files relative to the project, so
    these names stay valid. If the project is a link to a folder
    elsewhere, only the link is moved.

    Raises
    ------
    NotFound
        If the project does not exist.
    Invalid
        If the project is the workspace itself, if the new name is not
        valid (see check_project_name), or if the new folder is inside
        another project.
    Exists
        If the new folder exists.
    """
    with workspace.writing(relative, older=True):
        project = workspace.open_project(relative)
        with input_errors():
            check_project_name(to)
        target = workspace.path(to)
        if project.path == workspace.root:
            raise Invalid("the workspace itself cannot move")
        if os.path.exists(target):
            raise Exists(f"'{to}' exists")
        try:
            outer = gbkfit.project.find(os.path.dirname(target))
        except ValueError as e:
            raise Invalid(str(e)) from e
        if outer is not None:
            raise Invalid(
                f"'{to}' is in the project '{workspace.relative(outer.path)}'")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if os.path.islink(project.path):
            os.symlink(os.path.realpath(project.path), target)
            os.unlink(project.path)
        else:
            os.rename(project.path, target)
        workspace.tell(target, moved_from=project.path)
        return workspace.relative(target)


def delete_project(workspace: Workspace, relative: str) -> None:
    """
    Delete a project with all its files, including data and runs. If the
    project is a link to a folder elsewhere, only the link is deleted.

    Raises
    ------
    NotFound
        If the project does not exist.
    Invalid
        If the project is the workspace itself.
    """
    with workspace.writing(relative, older=True):
        project = workspace.open_project(relative)
        if project.path == workspace.root:
            raise Invalid("the workspace itself cannot be deleted")
        if os.path.islink(project.path):
            os.unlink(project.path)
        else:
            shutil.rmtree(project.path)


def migrate_project(workspace: Workspace, relative: str) -> Migration:
    """
    Migrate a project from an older version of the format to the current
    one, in place (see gbkfit.tasks.migrate). A copy of the old project
    is made beside it first, e.g. lecture_old.

    Raises
    ------
    NotFound
        If the project does not exist.
    WrongState
        If the project already has the current version.
    Invalid
        If the project cannot be copied or migrated. The project is then
        unchanged, unless the message names the copy, which has the old
        project.
    """
    with workspace.writing(relative, older=True):
        project = workspace.open_project(relative)
        if project.version() == FORMAT_VERSION:
            raise WrongState(f"the project '{relative}' is up to date")
        refused = f"cannot update the project '{relative}'"
        try:
            copy = _copy_beside(project.path)
        except OSError as e:
            raise refusal(
                e, f"{refused}: it cannot be copied: {e}") from e
        try:
            migrate(project.path)
        except (ConfigError, ValueError, OSError) as e:
            # The migration has failed before it wrote anything, so the
            # copy is not needed
            if not isinstance(e, OSError) \
                    and project.version() < FORMAT_VERSION:
                shutil.rmtree(copy)
                raise Invalid(f"{refused}: {e}") from e
            raise refusal(
                e, f"{refused}: {e}; it is as it was in "
                f"'{workspace.relative(copy)}'") from e
        workspace.tell(copy)
        return Migration(
            project=workspace.relative(project.path),
            backup=workspace.relative(copy))


def _copy_beside(folder: str) -> str:
    """
    Copy a folder beside itself, and return the copy. The name of the
    copy is e.g. lecture_old, or lecture_old_2 if the first name is
    taken. The copy gets its name only once it is complete.
    """
    copy = next(
        name for name in alternatives(f'{folder}_old')
        if not os.path.lexists(name))
    temporary = temporary_beside(Path(copy))
    try:
        shutil.copytree(folder, temporary, symlinks=True)
        os.rename(temporary, copy)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return copy


def read_notes(workspace: Workspace, project: str) -> Notes:
    """
    Return the notes of a project.

    Raises
    ------
    NotFound
        If the project does not exist.
    Invalid
        If the notes are not UTF-8 text.
    """
    file = _notes_file(workspace, project)
    try:
        text = file.read_text(encoding='utf-8')
    except FileNotFoundError:
        text = ''
    except UnicodeDecodeError as e:
        raise Invalid(
            f"cannot read '{workspace.relative(str(file))}': {e}") from e
    return Notes(text=text, revision=revision_of(text))


def write_notes(
        workspace: Workspace, project: str, text: str, based_on: str
) -> Notes:
    """
    Write the notes of a project, and return them.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    project : str
        The path of the project.
    text : str
        The new text.
    based_on : str
        The revision of the notes that the client has edited, or ANY.

    Raises
    ------
    NotFound
        If the project does not exist.
    Changed
        If the notes have another revision, and their text is not
        already the new one.
    """
    with workspace.writing(project):
        notes = read_notes(workspace, project)
        if text != notes.text:
            check_revision("the notes", notes.revision, based_on)
            write_text(_notes_file(workspace, project), text)
        return read_notes(workspace, project)


def _notes_file(workspace: Workspace, project: str) -> Path:
    """
    Return the file of the notes of an existing project. The file itself
    need not exist.
    """
    return Path(workspace.open_project(project).path, NOTES)
