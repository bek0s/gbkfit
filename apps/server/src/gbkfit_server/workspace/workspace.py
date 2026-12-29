"""
The workspace: the folder that the server serves, with the projects
under it (see gbkfit.project). The paths of the requests are relative to
it, and stay in it.
"""

import contextlib
import dataclasses
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel

import gbkfit.outputs
import gbkfit.project
from gbkfit.config import DATA_FORMATS, FORMAT_VERSION
from gbkfit_server.errors import Invalid, NotFound

from .text_files import write_text


__all__ = [
    'DATA_FILES',
    'FileEntry',
    'Folder',
    'FolderInfo',
    'Workspace',
    'WorkspaceInfo'
]


# The folders not searched for projects: of their data and runs, and
# hidden ones
_SKIPPED = ('data', 'runs', 'node_modules', '__pycache__')

# The endings of the names of the files of data that the server reads:
# those of FITS files
DATA_FILES = next(
    format_.endings for format_ in DATA_FORMATS if format_.name == 'FITS')


class WorkspaceInfo(BaseModel):
    """
    The folder that the server serves: its path (absolute) and its name,
    and whether it is itself a project ('.'), its only one.
    """
    folder: str
    name: str
    is_project: bool


class FileEntry(BaseModel):
    """
    A file of a folder: its name, its size (bytes), and whether it is a
    file of data that GBKFIT reads (FITS).
    """
    name: str
    size: int
    data: bool


class FolderInfo(BaseModel):
    """
    A folder: its path, and its folders and files (but the hidden ones),
    by name.
    """
    path: str
    folders: list[str]
    files: list[FileEntry]


@dataclasses.dataclass
class Folder:
    """
    A folder: its path, and the names of its folders and the names and
    sizes (bytes) of its files, and whether each is a file of data that
    GBKFIT reads ({name, size, data}), but the hidden ones.
    """
    path: str
    folders: list[str]
    files: list[dict[str, Any]]


class Workspace:
    """
    The folder that the server serves.

    Parameters
    ----------
    root : str
        The folder: of projects, or of one. One in a project (e.g. its
        folder of data) stands for the project.

    Raises
    ------
    NotADirectoryError
        If the folder does not exist.
    """

    def __init__(self, root: str):
        self._root = os.path.realpath(root)
        if not os.path.isdir(self._root):
            raise NotADirectoryError(f"{root} is not a folder")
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
        Return the absolute path of a path relative to the workspace.

        Raises
        ------
        Invalid
            If the path is out of the workspace.
        """
        path = os.path.realpath(os.path.join(self._root, relative))
        if path != self._root and not path.startswith(self._root + os.sep):
            raise Invalid(f"the path '{relative}' is out of the workspace")
        return path

    def relative(self, path: str) -> str:
        """Return a path in the workspace relative to it (with '/')."""
        return Path(os.path.relpath(path, self._root)).as_posix()

    def projects(self) -> list[str]:
        """Return the paths of the projects in the workspace."""
        found = []
        for folder, folders, files in os.walk(self._root):
            if gbkfit.project.MARKER in files:
                found.append(self.relative(folder))
                folders.clear()
                continue
            folders[:] = sorted(
                name for name in folders
                if name not in _SKIPPED and not name.startswith('.'))
        return sorted(found)

    def open_project(self, relative: str) -> gbkfit.project.Project:
        """
        Open a project (see gbkfit.project.open).

        Raises
        ------
        NotFound
            If the folder is not a project (e.g. it was renamed).
        """
        try:
            return gbkfit.project.open(self.path(relative))
        except ValueError as e:
            raise NotFound(str(e)) from e

    def open_run(self, relative: str) -> gbkfit.outputs.Run:
        """
        Open a run (see gbkfit.outputs.open).

        Raises
        ------
        NotFound
            If the folder is not a run (e.g. it was deleted).
        """
        try:
            return gbkfit.outputs.open(self.path(relative))
        except ValueError as e:
            raise NotFound(str(e)) from e

    def check_current(self, relative: str) -> None:
        """
        Check that a file or a folder to write is not in a project of an
        older version of the format (see migrate_project), or of one
        newer than this gbkfit reads.

        Raises
        ------
        Invalid
            If it is, or is out of the workspace.
        """
        try:
            project = gbkfit.project.find(self.path(relative))
        except ValueError as e:
            raise Invalid(str(e)) from e
        if project is not None and project.version() < FORMAT_VERSION:
            raise Invalid(
                f"the project '{self.relative(project.path)}' was made with "
                f"an older GBKFIT: update it first")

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

    def folder(self, relative: str) -> Folder:
        """
        Return a folder.

        Raises
        ------
        NotFound
            If the folder does not exist.
        """
        path = Path(self.path(relative))
        if not path.is_dir():
            raise NotFound(f"no folder '{relative}'")
        entries = sorted(
            entry for entry in path.iterdir()
            if not entry.name.startswith('.'))
        return Folder(
            self.relative(str(path)),
            [entry.name for entry in entries if entry.is_dir()],
            [dict(name=entry.name, size=entry.stat().st_size,
                  data=entry.name.lower().endswith(DATA_FILES))
             for entry in entries if entry.is_file()])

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

    def write_text(self, relative: str, text: str) -> None:
        """
        Write the text of a file, and its folders (see text_files).
        """
        self.check_current(relative)
        write_text(self.path(relative), text)
