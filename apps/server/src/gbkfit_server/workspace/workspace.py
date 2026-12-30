"""
The workspace: the folder that the server serves, with its projects (see
gbkfit.project). The paths in requests are relative to this folder, and
cannot lead out of it.
"""

import contextlib
import os
import threading
from collections.abc import Callable, Generator
from pathlib import Path

import gbkfit.outputs
import gbkfit.project
from gbkfit.config import FORMAT_VERSION
from gbkfit_server.errors import (
    InUse,
    Invalid,
    NotFound,
    OtherFormat,
    WrongState,
)

from .changes import ProjectChange, RenamedPiece
from .names import is_searched, run_name_of
from .revisions import project_revision


__all__ = [
    'Workspace'
]


class Workspace:
    """
    The folder that the server serves.

    Parameters
    ----------
    root : str
        The folder, which contains projects or is one. A folder inside a
        project, e.g. its folder data, stands for this project.
    changed : Callable, optional
        A function that is called after each write in a project, in the
        thread that has written.

    Raises
    ------
    NotADirectoryError
        If the folder does not exist.
    """

    def __init__(
            self, root: str,
            changed: Callable[[ProjectChange], None] | None = None):
        self._root = os.path.realpath(root)
        if not os.path.isdir(self._root):
            raise NotADirectoryError(f"{root} is not a folder")
        self._changed = changed
        # The lock of each project, by its folder (see locked)
        self._locks: dict[str, threading.RLock] = {}
        # The last revision that clients know, for each project with a
        # write in progress. Only the thread that has the lock may
        # change it.
        self._writing: dict[str, str | None] = {}
        # An error in the project is reported later, when the project is
        # opened
        with contextlib.suppress(ValueError):
            if (project := gbkfit.project.find(self._root)) is not None:
                self._root = project.path

    @property
    def root(self) -> str:
        """The absolute path of the folder."""
        return self._root

    @property
    def is_project(self) -> bool:
        """
        Whether the folder is itself a project. It is then the only one.
        """
        return os.path.isfile(os.path.join(self._root, gbkfit.project.MARKER))

    def path(self, relative: str) -> str:
        """
        Return the absolute path for a path relative to the workspace,
        to list, write or delete a file or a folder.

        The path must stay in the workspace, but a link in the workspace
        may lead out of it.

        Raises
        ------
        Invalid
            If the path is outside the workspace.
        """
        path = os.path.normpath(os.path.join(self._root, relative))
        if not Path(path).is_relative_to(self._root):
            raise Invalid(f"the path '{relative}' is out of the workspace")
        return path

    def path_to_read(self, given: str) -> str:
        """
        Return the absolute path of a data file to read. The given path
        is relative to the workspace, absolute, or in the home folder
        (~), as in the options of a piece. The file can be anywhere.
        """
        return os.path.normpath(
            os.path.join(self._root, os.path.expanduser(given)))

    def relative(self, path: str) -> str:
        """
        Return a path as clients know it: relative to the workspace,
        with '/'. An absolute path outside the workspace stays
        unchanged.
        """
        if not Path(path).is_relative_to(self._root):
            return path
        return Path(os.path.relpath(path, self._root)).as_posix()

    def projects(self) -> list[str]:
        """
        Return the paths of the projects in the workspace. A link to a
        project outside the workspace counts as a project. Other links
        are not followed.
        """
        found = []
        for folder, folders, files in os.walk(self._root):
            if gbkfit.project.MARKER in files:
                found.append(self.relative(folder))
                folders.clear()
                continue
            folders[:] = filter(is_searched, folders)
            paths = (os.path.join(folder, name) for name in folders)
            found += map(self.relative, filter(self._is_linked, paths))
        return sorted(found)

    def _is_linked(self, folder: str) -> bool:
        """
        Check whether a folder is a link to a project outside the
        workspace.
        """
        return os.path.islink(folder) \
            and os.path.isfile(os.path.join(folder, gbkfit.project.MARKER)) \
            and not Path(os.path.realpath(folder)).is_relative_to(self._root)

    def open_project(self, relative: str) -> gbkfit.project.Project:
        """
        Open a project (see gbkfit.project.open).

        Raises
        ------
        NotFound
            If the folder is not a project, e.g. because the project was
            renamed.
        OtherFormat
            If this GBKFIT cannot read the format of the project, e.g.
            because a newer one has made it.
        """
        path = self.path(relative)
        try:
            return gbkfit.project.open(path)
        except ValueError as e:
            # Checked after the failure, because the project can move
            # while it is opened
            if not os.path.isfile(os.path.join(path, gbkfit.project.MARKER)):
                raise NotFound(f"no project '{relative}'") from e
            raise OtherFormat(str(e)) from e

    def open_current_project(self, relative: str) -> gbkfit.project.Project:
        """
        Open a project whose format is the current one, e.g. to write in
        it.

        Raises
        ------
        NotFound
            If the folder is not a project, e.g. because the project was
            renamed.
        OtherFormat
            If the format of the project is older or newer than the
            current one.
        """
        project = self.open_project(relative)
        self._check_current(project)
        return project

    def open_run(self, relative: str) -> gbkfit.outputs.Run:
        """
        Open a run (see gbkfit.outputs.open).

        Raises
        ------
        NotFound
            If the folder is not a run, e.g. because the run was
            deleted.
        InUse
            If the run has not written anything yet. It waits, is
            starting, or has failed before it wrote anything.
        WrongState
            If the manifest of the run cannot be read.
        """
        path = self.path(relative)
        try:
            return gbkfit.outputs.open(path)
        except ValueError as e:
            # Checked after the failure, because the run can be deleted
            # while it is opened
            if os.path.exists(os.path.join(path, gbkfit.outputs.MANIFEST)):
                raise WrongState(str(e)) from e
            name = run_name_of(relative)
            if name != relative and os.path.isdir(path):
                raise InUse(f"{name} has written nothing yet") from e
            raise NotFound(f"{name} does not exist") from e

    @contextlib.contextmanager
    def writing(
            self, relative: str, older: bool = False
    ) -> Generator[None]:
        """
        Write in the project of a file or a folder, inside a `with`
        block (see locked).

        Parameters
        ----------
        relative : str
            The path of the file or the folder.
        older : bool, optional
            Whether the project may have an older format, e.g. to move
            or to migrate it.

        Raises
        ------
        NotFound
            If the path is not in a project, e.g. because the project
            was renamed.
        OtherFormat
            If the format of the project is newer than the current one,
            or older and `older` is False.
        Invalid
            If the path is outside the workspace.
        """
        with self.locked(self.path(relative)) as project:
            if project is None:
                raise NotFound(f"no project '{relative}'")
            if not older:
                self._check_current(project)
            yield

    @contextlib.contextmanager
    def locked(
            self, path: str) -> Generator[gbkfit.project.Project | None]:
        """
        Lock the project of an absolute path for a `with` block, so that
        no other request writes in it. If the path is in no project, its
        folder is locked. The block gets the project, or None.

        A lock is needed when a request changes several files, e.g. to
        rename a piece, or when it looks for a free name. If the
        revision of the project is different after the block, clients
        are told, even if the block has failed.

        Raises
        ------
        OtherFormat
            If the format of the project is newer than this GBKFIT can
            read.
        """
        project = self.project_of(path)
        folder = os.path.dirname(path) if project is None else project.path
        with self._locks.setdefault(folder, threading.RLock()):
            project = self.project_of(path)
            if folder in self._writing:
                # This block is inside another one of the same thread,
                # which will tell the clients
                yield project
                return
            self._writing[folder] = project_revision(folder)
            try:
                yield project
            finally:
                told = self._writing.pop(folder)
                if project_revision(folder) != told:
                    self.tell(folder)

    def tell(
            self, folder: str, moved_from: str | None = None,
            renamed: RenamedPiece | None = None
    ) -> None:
        """
        Tell the clients that a project has changed, was moved, or is
        gone, or that one of its pieces was renamed (see ProjectChange).

        Parameters
        ----------
        folder : str
            The absolute path of the project.
        moved_from : str, optional
            The absolute path of the project before a move.
        renamed : RenamedPiece, optional
            The renamed piece.
        """
        revision = project_revision(folder)
        if folder in self._writing:
            self._writing[folder] = revision
        if self._changed is not None:
            self._changed(ProjectChange(
                project=self.relative(folder), revision=revision,
                moved_from=None if moved_from is None
                else self.relative(moved_from),
                renamed=renamed))

    def check_current(self, relative: str) -> None:
        """
        Check that a path is not in a project with an older or a newer
        format (see migrate_project).

        Raises
        ------
        OtherFormat
            If it is in such a project.
        Invalid
            If the path is outside the workspace.
        """
        project = self.project_of(self.path(relative))
        if project is not None:
            self._check_current(project)

    def _check_current(self, project: gbkfit.project.Project) -> None:
        """
        Check that the format of an open project is the current one (see
        check_current).

        Raises
        ------
        NotFound
            If the project has moved since it was opened.
        OtherFormat
            If the format of the project is older than the current one.
        """
        name = self.relative(project.path)
        try:
            version = project.version()
        except ValueError as e:
            raise NotFound(f"no project '{name}'") from e
        if version < FORMAT_VERSION:
            raise OtherFormat(
                f"the project '{name}' was made with an older GBKFIT: update "
                f"it first")

    def project_of(self, path: str) -> gbkfit.project.Project | None:
        """
        Return the project that contains an absolute path, or None.

        Raises
        ------
        OtherFormat
            If the project cannot be read, e.g. because a newer GBKFIT
            has made it.
        """
        with contextlib.suppress(ValueError):
            return gbkfit.project.find(path)
        # Tried twice, because the project can move while it is opened
        try:
            return gbkfit.project.find(path)
        except ValueError as e:
            raise OtherFormat(str(e)) from e

    def read_text(self, relative: str) -> str:
        """
        Return the text of a file.

        Raises
        ------
        NotFound
            If the file does not exist.
        """
        try:
            return Path(self.path(relative)).read_text(encoding='utf-8')
        except (FileNotFoundError, IsADirectoryError) as e:
            raise NotFound(f"no file '{relative}'") from e

    def file(self, relative: str) -> str:
        """
        Return the absolute path of a file.

        Raises
        ------
        NotFound
            If the file does not exist.
        """
        path = self.path(relative)
        if not os.path.isfile(path):
            raise NotFound(f"no file '{relative}'")
        return path
