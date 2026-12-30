"""
The data files of the workspace and its projects: listed, read,
imported, uploaded and deleted. The data files of a project are in its
folder data.
"""

import asyncio
import filecmp
import itertools
import os
import re
import shutil
from collections.abc import AsyncIterator, Iterable, Iterator
from pathlib import Path
from typing import Any, cast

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
from gbkfit_server.files.names import temporary_beside
from gbkfit_server.model import Model

from .workspace import Workspace


__all__ = [
    'DataFileName',
    'FileEntry',
    'Folder',
    'FolderEntry',
    'Header',
    'ImportRequest',
    'data_file',
    'delete_data',
    'import_data',
    'keep_prepared',
    'read_folder',
    'read_header',
    'receive_data'
]


# The endings of the data files that the server reads, which are FITS
# files
_ENDINGS = next(
    format_.endings for format_ in DATA_FORMATS if format_.name == 'FITS')


class FolderEntry(Model):
    """A folder inside another folder."""
    name: str
    path: str
    """The path in the workspace."""


class FileEntry(Model):
    """A file in a folder."""
    name: str
    file: str
    """The path in the workspace."""
    size: int
    """The size in bytes."""
    is_data: bool
    """Whether GBKFIT can read the file, judged by the file's name."""


class Folder(Model):
    """
    A folder of the workspace, without its hidden files and folders.
    """
    path: str
    parent: str | None
    """null if the folder is the workspace itself."""
    folders: tuple[FolderEntry, ...]
    files: tuple[FileEntry, ...]


class Header(Model):
    """The header of an array of a data file, unchanged."""
    cards: tuple[str, ...]
    """
    The lines of the header, including END, without the spaces at their
    ends.
    """


class ImportRequest(Model):
    """A data file to copy into a project."""
    project: str
    file: str


class DataFileName(Model):
    """A data file of a project."""
    file: str
    """The path of the file in the workspace."""


def read_folder(workspace: Workspace, relative: str) -> Folder:
    """
    Return the content of a folder of the workspace, sorted by name.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    relative : str
        The path of the folder, or '.' for the workspace itself.

    Raises
    ------
    NotFound
        If the folder does not exist.
    Invalid
        If the folder is outside the workspace.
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
                name=entry.name, file=path, size=entry.stat().st_size,
                is_data=entry.name.lower().endswith(_ENDINGS))
            for entry, path in entries if entry.is_file()))


def data_file(workspace: Workspace, given: str) -> str:
    """
    Return the absolute path of a data file to read. The file can be
    outside the workspace (see Workspace.path_to_read).

    Raises
    ------
    NotFound
        If the file does not exist.
    Invalid
        If GBKFIT cannot read files with such a name.
    """
    path = workspace.path_to_read(given)
    if not path.lower().endswith(_ENDINGS):
        raise Invalid(
            f"'{given}' is not a file of data that GBKFIT reads: "
            f"FITS ({', '.join(_ENDINGS)})")
    if not os.path.isfile(path):
        raise NotFound(f"no file '{given}'")
    return path


def read_header(
        workspace: Workspace, relative: str, array: int | str | None = None
) -> Header:
    """
    Return the header of an array of a data file. The data and the
    errors in one file have separate headers.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    relative : str
        The path of the file.
    array : int or str, optional
        The index of the HDU, also as text, or its name (EXTNAME). The
        default is the first HDU with an array, or the first HDU if none
        has one.

    Raises
    ------
    NotFound
        If the file or the HDU does not exist.
    Invalid
        If GBKFIT cannot read the file.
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


def delete_data(workspace: Workspace, relative: str) -> None:
    """
    Delete a data file of a project, and the record of its preparation.
    The project must not use the file.

    Raises
    ------
    NotFound
        If the file does not exist.
    Invalid
        If the file is not a data file in the folder data of a project.
    InUse
        If the name of the file appears in a piece, a setup or a run of
        the project. The folder of the file is not compared, to be on
        the safe side.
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
        # The whole name of the file must match, so prep_cube.fits does
        # not count as cube.fits
        named = re.compile(rf'(?<![\w.-]){re.escape(path.name)}(?!\.?\w)')
        texts = [*project.rglob('*.yaml'), *project.rglob('*.json')]
        for text in texts:
            # The records of preparations also name the files, but they
            # do not use them
            parts = text.relative_to(project).parts
            if parts[0] == 'data' or any(p.startswith('.') for p in parts):
                continue
            if named.search(
                    text.read_text(encoding='utf-8', errors='replace')):
                raise InUse(
                    f"'{relative}' is in use: "
                    f"{text.relative_to(project).as_posix()} names it")
        if read_preparation(str(path)) is not None:
            os.remove(preparation_path(str(path)))
        path.unlink()


def import_data(workspace: Workspace, project: str, given: str) -> str:
    """
    Copy a data file into the folder data of a project, and return the
    path of the copy (see _keep). A file that is already in this folder
    is not copied. The file can be outside the workspace.

    Raises
    ------
    NotFound
        If the project or the file does not exist.
    Invalid
        If GBKFIT cannot read files with such a name.
    """
    workspace.check_current(project)
    folder = _data_folder(workspace, project)
    source = Path(data_file(workspace, given))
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
    Write a data file that arrives in chunks, e.g. an upload from a
    browser, into the folder data of a project. Return the path of the
    file (see _keep).

    Raises
    ------
    NotFound
        If the project does not exist.
    Invalid
        If GBKFIT cannot read files with such a name.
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
    # In a thread, because a large file may be compared with another
    return await asyncio.to_thread(_keep, workspace, temporary, name)


def keep_prepared(
        workspace: Workspace, files: PreparedFiles, folder: str
) -> PreparedFiles:
    """
    Put the files that a preparation has written into a folder, and
    return their paths there.

    Each file is kept as _keep_data does it. The record of the
    preparation (see gbkfit.tasks.prep.Preparation) then has the new
    paths. The original files stay in place, so if one file cannot be
    kept, the whole step can be repeated.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    files : PreparedFiles
        The files, as the task of the preparation has returned them.
    folder : str
        The absolute path of the folder.
    """
    data = files['file_d']
    preparation = read_preparation(
        data if isinstance(data, str)
        else next(file for file in data if file is not None))
    paths = {}

    def keep(path: str) -> str:
        relative = _keep_data(workspace, path, folder)
        paths[os.path.abspath(path)] = workspace.path(relative)
        return relative
    with workspace.locked(folder):
        kept = with_files(files, PreparedFiles, keep)
        if preparation is not None:
            write_preparation(
                preparation.with_paths(lambda path: paths.get(path, path)))
    return kept


def _keep_data(workspace: Workspace, filename: str, folder: str) -> str:
    """
    Put a data file that a preparation has written into a folder on the
    same disk, and return its new path (see _keep).

    Raises
    ------
    Invalid
        If GBKFIT cannot read files with such a name.
    """
    name = Path(filename).name
    temporary = _temporary_data(Path(folder), name)
    try:
        try:
            # A second name for the same file is instant, while a copy
            # of a large cube takes long
            os.link(filename, temporary)
        except OSError:
            shutil.copyfile(filename, temporary)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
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
    Return a temporary file for a new data file in a folder. The folder
    is created if needed.

    Raises
    ------
    Invalid
        If GBKFIT cannot read files with such a name.
    """
    if name != Path(name).name or not name.lower().endswith(_ENDINGS):
        raise Invalid(
            f"'{name}' is not the name of a file of data that GBKFIT "
            f"reads: FITS ({', '.join(_ENDINGS)})")
    folder.mkdir(exist_ok=True)
    return temporary_beside(folder / name)


def _keep(workspace: Workspace, temporary: Path, name: str) -> str:
    """
    Give a temporary file its final name in the same folder, and return
    its path.

    If a file of this name exists with the same content, the path of the
    existing file is returned. If its content differs, the new file gets
    the first free number, e.g. cube-2.fits.

    Raises
    ------
    NotFound
        If the folder has been moved or deleted since the temporary file
        was written.
    """
    try:
        # The lock stops two files from getting the same name at the
        # same time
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
    Yield the possible names of a data file in a folder, e.g. cube.fits,
    cube-2.fits, cube-3.fits.
    """
    ending = next(e for e in _ENDINGS if name.lower().endswith(e))
    stem, ending = name[:-len(ending)], name[-len(ending):]
    yield folder / name
    for number in itertools.count(2):
        yield folder / f'{stem}-{number}{ending}'
