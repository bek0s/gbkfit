"""
The files of data of a workspace, and those of a project (of its folder
data): imported, sent, prepared and deleted.
"""

import asyncio
import filecmp
import itertools
import os
import shutil
from collections.abc import AsyncIterator, Iterable, Iterator
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel

import gbkfit.io
import gbkfit.project
from gbkfit.config import DATA_FORMATS, with_files
from gbkfit.tasks.prep import (
    PreparedFiles,
    preparation_path,
    read_preparation,
    write_preparation,
)
from gbkfit_server.errors import InUse, Invalid, NotFound
from gbkfit_server.model import Model

from .names import temporary_beside
from .workspace import Workspace


__all__ = [
    'DataFileName',
    'FileEntry',
    'Folder',
    'FolderEntry',
    'Header',
    'ImportRequest',
    'PreparationInfo',
    'data_file',
    'delete_data',
    'import_data',
    'keep_data',
    'keep_prepared',
    'preparation_of',
    'read_folder',
    'read_header',
    'receive_data'
]


# The endings of the names of the files of data that the server reads:
# those of FITS files
_ENDINGS = next(
    format_.endings for format_ in DATA_FORMATS if format_.name == 'FITS')


class FolderEntry(Model):
    """A folder in a folder."""
    name: str
    path: str
    """In the workspace."""


class FileEntry(Model):
    """A file in a folder."""
    name: str
    path: str
    """In the workspace."""
    size: int
    """bytes"""
    is_data: bool
    """Whether it is one of data that GBKFIT reads, by its name."""


class Folder(Model):
    """A folder of the workspace, but what is hidden in it, by name."""
    path: str
    parent: str | None
    """null: it is the workspace."""
    folders: tuple[FolderEntry, ...]
    files: tuple[FileEntry, ...]


class Header(Model):
    """The header of an array of a file of data, as it is there."""
    cards: tuple[str, ...]
    """Each a line, without the spaces at its end; END too."""


class ImportRequest(Model):
    """A file of data of the workspace to copy into a project."""
    project: str
    path: str


class DataFileName(Model):
    """A file of data of a project."""
    file: str
    """What names it: its path in the workspace."""


class PreparationInfo(BaseModel):
    """
    How a file of data was prepared, by the server or the command line
    (see gbkfit.tasks.prep.Preparation): the task, its options (their
    files: a path, or {file, hdu}; of moment maps, lists), the files it
    prepared (by the options of their files), with their paths relative
    to the workspace, and when (ISO 8601, UTC).
    """
    task: str
    options: dict[str, Any]
    files: dict[str, str | list[str | None]]
    time: str


def read_folder(workspace: Workspace, relative: str) -> Folder:
    """
    Return a folder ('.': the workspace).

    Raises
    ------
    NotFound
        If it does not exist.
    Invalid
        If it is out of the workspace.
    """
    folder = Path(workspace.path(relative))
    if not folder.is_dir():
        raise NotFound(f"no folder '{relative}'")
    entries = [
        (entry, workspace.relative(str(entry)))
        for entry in sorted(folder.iterdir())
        if not entry.name.startswith('.')]
    return Folder(
        path=workspace.relative(str(folder)),
        parent=None if str(folder) == workspace.root
        else workspace.relative(str(folder.parent)),
        folders=tuple(
            FolderEntry(name=entry.name, path=path)
            for entry, path in entries if entry.is_dir()),
        files=tuple(
            FileEntry(
                name=entry.name, path=path, size=entry.stat().st_size,
                is_data=entry.name.lower().endswith(_ENDINGS))
            for entry, path in entries if entry.is_file()))


def data_file(workspace: Workspace, relative: str) -> str:
    """
    Return the absolute path of a file of data.

    Raises
    ------
    NotFound
        If the file does not exist.
    Invalid
        If it is not one that GBKFIT reads, by its name.
    """
    path = workspace.file(relative)
    if not path.lower().endswith(_ENDINGS):
        raise Invalid(
            f"'{relative}' is not a file of data that GBKFIT reads: "
            f"FITS ({', '.join(_ENDINGS)})")
    return path


def read_header(
        workspace: Workspace, relative: str, array: int | str | None = None
) -> Header:
    """
    Return the header of an array of a file of data (of an HDU: the data
    and the errors of one file have each their own).

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    relative : str
        The file.
    array : int or str, optional
        The index of its HDU, also as text, or its name (EXTNAME). The
        default is the first with an array, or else the first.

    Raises
    ------
    NotFound
        If the file, or its HDU, does not exist.
    Invalid
        If it is not a file of data that GBKFIT reads.
    """
    path = data_file(workspace, relative)
    if isinstance(array, str) and array.isdigit():
        array = int(array)
    try:
        with gbkfit.io.open_fits(path) as hdus:
            found: Any
            if array is None:
                found = next((
                    hdu for hdu in cast(Iterable[Any], hdus)
                    if hdu.is_image and hdu.header.get('NAXIS', 0)),
                    hdus[0])
            else:
                try:
                    found = hdus[array]
                except (IndexError, KeyError):
                    raise NotFound(
                        f"{relative}: HDU {array!r} missing") from None
            return Header(cards=tuple(
                str(card).rstrip() for card in found.header.cards))
    except OSError as e:
        raise Invalid(
            f"{relative}: {str(e).removeprefix(f'{path}: ')}") from e


def preparation_of(
        workspace: Workspace, relative: str) -> dict[str, Any] | None:
    """
    Return how a file of data was prepared, from the record that
    prep wrote beside it (see gbkfit.tasks.prep.read_preparation):
    the task, its options and the files it prepared (paths relative
    to the workspace), and when; None if it has none (e.g. an
    imported file).

    Raises
    ------
    NotFound
        If the file does not exist.
    Invalid
        If the record is of a newer gbkfit.
    """
    try:
        found = read_preparation(workspace.file(relative))
    except ValueError as e:
        raise Invalid(str(e)) from e
    if found is None:
        return None
    found = found.with_paths(workspace.relative)
    return dict(
        task=found.task, options=found.options, files=found.files,
        time=found.created)


def delete_data(workspace: Workspace, relative: str) -> None:
    """
    Delete a file of data of a project (one of its folder data), if
    no piece, setup or run of the project names it (by its name, as
    a careful check), and the record of how it was prepared.

    Raises
    ------
    NotFound
        If the file does not exist.
    Invalid
        If it is not a file of data of the folder data of a project.
    InUse
        If the project names it.
    """
    with workspace.writing(relative):
        path = Path(workspace.file(relative))
        if not path.name.lower().endswith(_ENDINGS) \
                or path.parent.name != 'data':
            raise Invalid(
                f"'{relative}' is not a file of data of the folder data of "
                f"a project")
        project = path.parent.parent
        try:
            gbkfit.project.open(str(project))
        except ValueError as e:
            raise Invalid(
                f"'{relative}' is not a file of data of a project") from e
        texts = [*project.rglob('*.yaml'), *project.rglob('*.json')]
        for text in texts:
            # But the records of preparations, which name their files
            parts = text.relative_to(project).parts
            if parts[0] == 'data' or any(p.startswith('.') for p in parts):
                continue
            if path.name in text.read_text(
                    encoding='utf-8', errors='replace'):
                raise InUse(
                    f"'{relative}' is in use: "
                    f"{text.relative_to(project).as_posix()} names it")
        if read_preparation(str(path)) is not None:
            os.remove(preparation_path(str(path)))
        path.unlink()


def import_data(workspace: Workspace, project: str, relative: str) -> str:
    """
    Copy a file of data of the workspace into a project (its folder
    data), and return the path of the copy (see _keep); a file of
    that folder is not copied.

    Raises
    ------
    NotFound
        If the project or the file does not exist.
    Invalid
        If it is not a file of data that GBKFIT reads.
    """
    workspace.check_current(project)
    source = Path(workspace.file(relative))
    folder = _data_folder(workspace, project)
    if source.is_relative_to(folder):
        return workspace.relative(str(source))
    temporary = _temporary_data(folder, source.name)
    try:
        shutil.copyfile(source, temporary)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return _keep(workspace, temporary, source.name)


async def receive_data(
        workspace: Workspace, project: str, name: str,
        chunks: AsyncIterator[bytes]
) -> str:
    """
    Write a file of data received in chunks (e.g. from the computer
    of a page) into a project (its folder data), by its name, and
    return the path of the file (see _keep).

    Raises
    ------
    NotFound
        If the project does not exist.
    Invalid
        If the name is not that of a file of data that GBKFIT reads.
    """
    workspace.check_current(project)
    temporary = _temporary_data(_data_folder(workspace, project), name)
    try:
        with temporary.open('wb') as f:
            async for chunk in chunks:
                f.write(chunk)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    # It can be compared with a large one of its name
    return await asyncio.to_thread(_keep, workspace, temporary, name)


def keep_prepared(
        workspace: Workspace, files: PreparedFiles, folder: str
) -> PreparedFiles:
    """
    Move the files that a task of prep wrote (files, as it returned
    them) into a folder, each as keep_data keeps it, with the record
    of how they were prepared (see gbkfit.tasks.prep.Preparation)
    following them, and return their paths.
    """
    data = files['file_d']
    preparation = read_preparation(
        data if isinstance(data, str)
        else next(file for file in data if file is not None))
    moved = {}

    def keep(path: str) -> str:
        relative = keep_data(workspace, path, folder)
        moved[os.path.abspath(path)] = workspace.path(relative)
        return relative
    with workspace.locked(folder):
        kept = with_files(files, PreparedFiles, keep)
        if preparation is not None:
            write_preparation(
                preparation.with_paths(lambda path: moved.get(path, path)))
    return kept


def keep_data(workspace: Workspace, filename: str, folder: str) -> str:
    """
    Move a new file of data (e.g. one that prep wrote) into a
    folder, by its name, as imported files are kept (see _keep), and
    return its path.

    Raises
    ------
    Invalid
        If it is not a file of data that GBKFIT reads.
    """
    name = Path(filename).name
    temporary = _temporary_data(Path(folder), name)
    os.replace(filename, temporary)
    return _keep(workspace, temporary, name)


def _data_folder(workspace: Workspace, project: str) -> Path:
    """
    Return the folder data of a project.

    Raises
    ------
    NotFound
        If the project does not exist.
    """
    return Path(workspace.open_project(project).path, 'data')


def _temporary_data(folder: Path, name: str) -> Path:
    """
    Return a temporary file of a file of data of a folder (made if
    needed) by its name.

    Raises
    ------
    Invalid
        If the name is not that of a file of data that GBKFIT reads.
    """
    if name != Path(name).name or not name.lower().endswith(_ENDINGS):
        raise Invalid(
            f"'{name}' is not the name of a file of data that GBKFIT "
            f"reads: FITS ({', '.join(_ENDINGS)})")
    folder.mkdir(exist_ok=True)
    return temporary_beside(folder / name)


def _keep(workspace: Workspace, temporary: Path, name: str) -> str:
    """
    Keep a new file of data (a temporary file of its folder) by its
    name, and return its path: that of the file of the name already
    there if it is the same, or else of the name, or of the first
    free one numbered after it (e.g. cube-2.fits).

    Raises
    ------
    NotFound
        If its folder is gone since it was written there.
    """
    try:
        # Two files of one name, at once: each finds a name of its own
        with workspace.locked(str(temporary)):
            if not temporary.exists():
                raise NotFound(
                    f"the project of '{name}' was renamed or deleted")
            for target in _numbered(temporary.parent, name):
                if not target.exists():
                    os.replace(temporary, target)
                    return workspace.relative(str(target))
                if filecmp.cmp(temporary, target, shallow=False):
                    return workspace.relative(str(target))
    finally:
        temporary.unlink(missing_ok=True)
    raise AssertionError("unreachable: the names are endless")


def _numbered(folder: Path, name: str) -> Iterator[Path]:
    """
    Yield the files of a name of a file of data in a folder: itself,
    then numbered (e.g. cube.fits, cube-2.fits, cube-3.fits).
    """
    ending = next(e for e in _ENDINGS if name.lower().endswith(e))
    stem, ending = name[:-len(ending)], name[-len(ending):]
    yield folder / name
    for number in itertools.count(2):
        yield folder / f'{stem}-{number}{ending}'
