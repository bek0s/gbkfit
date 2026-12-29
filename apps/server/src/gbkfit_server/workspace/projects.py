"""
The projects of a workspace: created, renamed, deleted, and migrated to
the current version of the format.
"""

import os
import shutil
from pathlib import Path

import gbkfit.project
from gbkfit.config import FORMAT_VERSION, ConfigError
from gbkfit.tasks.migrate import migrate
from gbkfit_server.errors import Exists, Invalid, refusal

from .names import alternatives, temporary_beside
from .overview import ProjectOverview, project_overview
from .run_folders import check_ended
from .workspace import Workspace


__all__ = [
    'create_project',
    'delete_project',
    'migrate_project',
    'rename_project'
]


def create_project(workspace: Workspace, relative: str) -> ProjectOverview:
    """
    Create a project (see gbkfit.project.create).

    Raises
    ------
    Exists
        If the folder is a project.
    Invalid
        If it is in one, or cannot be made.
    """
    path = workspace.path(relative)
    try:
        if (outer := gbkfit.project.find(path)) is not None:
            kind = Exists if outer.path == path else Invalid
            raise kind(
                f"'{relative}' is in the project "
                f"'{workspace.relative(outer.path)}'")
        gbkfit.project.create(path)
    except (OSError, ValueError) as e:
        raise refusal(
            e, f"cannot create the project '{relative}': {e}") from e
    return project_overview(workspace, relative)


def rename_project(
        workspace: Workspace, relative: str, to: str) -> ProjectOverview:
    """
    Move a project to another folder of the workspace (its pieces
    and setups name their files relative to it, so they follow).

    Raises
    ------
    NotFound
        If the project does not exist.
    Invalid
        If it is the workspace itself, or the new folder is in a
        project.
    InUse
        If a run of it is running.
    Exists
        If the new folder does.
    """
    with workspace.writing(relative, older=True):
        project = workspace.open_project(relative)
        target = workspace.path(to)
        if project.path == workspace.root:
            raise Invalid("the workspace itself cannot move")
        check_ended(project.runs())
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
        os.rename(project.path, target)
        return project_overview(workspace, workspace.relative(target))


def delete_project(workspace: Workspace, relative: str) -> None:
    """
    Delete a project, and all its files: its data and runs too.

    Raises
    ------
    NotFound
        If the project does not exist.
    Invalid
        If it is the workspace itself.
    InUse
        If a run of it is running.
    """
    with workspace.writing(relative, older=True):
        project = workspace.open_project(relative)
        if project.path == workspace.root:
            raise Invalid("the workspace itself cannot be deleted")
        check_ended(project.runs())
        shutil.rmtree(project.path)


def migrate_project(workspace: Workspace, relative: str) -> str:
    """
    Rewrite a project of an older version of the format in the
    current one, in place (see gbkfit.tasks.migrate), once a copy of
    all of it is beside it (e.g. lecture_old), and return the path
    of the copy.

    Raises
    ------
    NotFound
        If the project does not exist.
    InUse
        If a run of it is running.
    Invalid
        If it is of the current version, or it cannot be copied or
        rewritten: it is then as it was, unless the error names the
        copy.
    """
    with workspace.writing(relative, older=True):
        project = workspace.open_project(relative)
        if project.version() == FORMAT_VERSION:
            raise Invalid(f"the project '{relative}' is up to date")
        check_ended(project.runs())
        refused = f"cannot update the project '{relative}'"
        try:
            copy = _copy_beside(project.path)
        except OSError as e:
            raise refusal(
                e, f"{refused}: it cannot be copied: {e}") from e
        try:
            migrate(project.path)
        except (ConfigError, ValueError, OSError) as e:
            # Refused as it is read: nothing is written yet
            if not isinstance(e, OSError) \
                    and project.version() < FORMAT_VERSION:
                shutil.rmtree(copy)
                raise Invalid(f"{refused}: {e}") from e
            raise refusal(
                e, f"{refused}: {e}; it is as it was in "
                f"'{workspace.relative(copy)}'") from e
        return workspace.relative(copy)


def _copy_beside(folder: str) -> str:
    """
    Copy a folder beside itself, named as the old one (e.g. lecture_old,
    or lecture_old_2 if there is one), and return the copy; it is there
    once it is whole.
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
