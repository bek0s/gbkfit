"""
The workspace: the folder that the server serves, with the projects
under it (see gbkfit.project). The paths of the requests are relative to
it, and stay in it.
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
        The folder: of projects, or of one. One in a project (e.g. its
        folder of data) stands for the project.
    changed : Callable, optional
        What is told of each project written in here, in the thread that
        did.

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
        # One for each project written in, by its folder (see locked)
        self._locks: dict[str, threading.RLock] = {}
        # The revisions last told of those being written in, changed by
        # who has their lock
        self._writing: dict[str, str | None] = {}
        # A project that cannot be read says why once it is opened
        with contextlib.suppress(ValueError):
            if (project := gbkfit.project.find(self._root)) is not None:
                self._root = project.path

    @property
    def root(self) -> str:
        """The folder (absolute)."""
        return self._root

    @property
    def is_project(self) -> bool:
        """
        Whether the folder is itself a project ('.'), its only one.
        """
        return os.path.isfile(os.path.join(self._root, gbkfit.project.MARKER))

    def path(self, relative: str) -> str:
        """
        Return the absolute path of a path relative to the workspace,
        to list, write or delete what is there. It is in the workspace
        by its name: a link there is followed, wherever it leads.

        Raises
        ------
        Invalid
            If the path is out of the workspace.
        """
        path = os.path.normpath(os.path.join(self._root, relative))
        if not Path(path).is_relative_to(self._root):
            raise Invalid(f"the path '{relative}' is out of the workspace")
        return path

    def path_to_read(self, given: str) -> str:
        """
        Return the absolute path of a file of data to read, wherever it
        is, as the options of the pieces name theirs: relative to the
        workspace, absolute, or in the home folder (~).
        """
        return os.path.normpath(
            os.path.join(self._root, os.path.expanduser(given)))

    def relative(self, path: str) -> str:
        """
        Return what clients call a path (absolute): relative to the
        workspace, with '/'; as it is, out of it.
        """
        if not Path(path).is_relative_to(self._root):
            return path
        return Path(os.path.relpath(path, self._root)).as_posix()

    def projects(self) -> list[str]:
        """
        Return the paths of the projects in the workspace. A link to a
        project elsewhere is one too; no other link is followed.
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
        """Check whether a folder is a link to a project elsewhere."""
        return os.path.islink(folder) \
            and os.path.isfile(os.path.join(folder, gbkfit.project.MARKER)) \
            and not Path(os.path.realpath(folder)).is_relative_to(self._root)

    def open_project(self, relative: str) -> gbkfit.project.Project:
        """
        Open a project (see gbkfit.project.open).

        Raises
        ------
        NotFound
            If the folder is not a project (e.g. it was renamed).
        OtherFormat
            If this gbkfit does not read its format (e.g. a newer one).
        """
        path = self.path(relative)
        try:
            return gbkfit.project.open(path)
        except ValueError as e:
            # Looked for only now: it can move as it is opened
            if not os.path.isfile(os.path.join(path, gbkfit.project.MARKER)):
                raise NotFound(f"no project '{relative}'") from e
            raise OtherFormat(str(e)) from e

    def open_current_project(self, relative: str) -> gbkfit.project.Project:
        """
        Open a project, to use its setups or to add to it.

        Raises
        ------
        NotFound
            If the folder is not a project (e.g. it was renamed).
        OtherFormat
            If it is of an older version of the format, or of one newer
            than this gbkfit reads.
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
            If the folder is not a run (e.g. it was deleted).
        InUse
            If it has written nothing yet: it waits or starts, unless it
            failed before it did.
        WrongState
            If its manifest cannot be read.
        """
        path = self.path(relative)
        try:
            return gbkfit.outputs.open(path)
        except ValueError as e:
            # Looked for only now: it can go as it is opened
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
        In the block, write in the project of a file or a folder (see
        locked).

        Parameters
        ----------
        relative : str
            The file or the folder.
        older : bool, optional
            Whether the project can be of an older version of the format
            (e.g. to move it as a whole, or to migrate it).

        Raises
        ------
        NotFound
            If it is in no project (e.g. it was renamed).
        OtherFormat
            If the project is of an older version, or of one newer than
            this gbkfit reads.
        Invalid
            If it is out of the workspace.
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
        In the block, be the only one that writes in the project of a
        path (absolute), or in its folder, if it is in none: a request
        that changes several files (e.g. a piece renamed, and those that
        name it), or chooses the name of one, is not mixed with another.
        Lend the project, as it is once those before have ended; and if
        it is another after the block, whatever ended this, tell so.

        Raises
        ------
        OtherFormat
            If the project is of a version newer than this gbkfit reads.
        """
        project = self.project_of(path)
        folder = os.path.dirname(path) if project is None else project.path
        with self._locks.setdefault(folder, threading.RLock()):
            project = self.project_of(path)
            if folder in self._writing:
                # In another block of its thread, which tells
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
        Tell that the project of a folder (absolute) changed, came there
        from another folder, had a piece renamed, or is gone (see
        ProjectChange).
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
        Check that a file or a folder is not in a project of an older
        version of the format (see migrate_project), or of one newer
        than this gbkfit reads.

        Raises
        ------
        OtherFormat
            If it is.
        Invalid
            If it is out of the workspace.
        """
        project = self.project_of(self.path(relative))
        if project is not None:
            self._check_current(project)

    def _check_current(self, project: gbkfit.project.Project) -> None:
        """
        Check the version of a project that was opened (see
        check_current).

        Raises
        ------
        NotFound
            If it has moved since.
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
        Return the project of a path (absolute), if it is in one.

        Raises
        ------
        OtherFormat
            If the project cannot be read (e.g. of a newer version).
        """
        with contextlib.suppress(ValueError):
            return gbkfit.project.find(path)
        # Once more: it can have moved as it was opened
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
