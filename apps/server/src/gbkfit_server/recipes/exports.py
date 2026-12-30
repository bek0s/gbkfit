"""
The export of a setup, to run its fit on another computer: one
configuration with the options of the pieces in place of their names,
and the files of data beside it (see ExportedRecipe).
"""

import dataclasses
import os
import shlex
import zipfile
from pathlib import Path
from typing import IO

import gbkfit.setup
from gbkfit.config import FORMAT_VERSION, config_text
from gbkfit_server.errors import Invalid, input_errors
from gbkfit_server.model import Model, Problem
from gbkfit_server.workspace.named_files import (
    NamedFile,
    named_files,
    rename_file,
)
from gbkfit_server.workspace.piece_files import setup_file
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'Export',
    'ExportFile',
    'ExportedRecipe',
    'RecipeFile',
    'export_recipe'
]


# The folder of the files of data, beside the configuration
_FOLDER = 'data'


class ExportFile(Model):
    """A file that an exported recipe names."""
    name: str
    """The path relative to the recipe, e.g. 'data/cube.fits'."""
    size: int
    """The size of the file, in bytes."""


class Export(Model):
    """The recipe of a setup, exported to run on another computer."""
    name: str
    """The name of the folder and of the recipe in the zip file."""
    command: str
    """The command that runs the fit, in a shell in the folder."""
    files: tuple[ExportFile, ...]
    """The files that the recipe names, each once."""


@dataclasses.dataclass
class RecipeFile:
    """
    A file that a recipe names, or a folder, e.g. a measurement set.

    Attributes
    ----------
    name : str
        The path relative to the exported recipe, e.g. 'data/cube.fits'.
    path : str
        The path on this computer.
    size : int
        The size in bytes.
    """
    name: str
    path: str
    size: int


@dataclasses.dataclass
class ExportedRecipe:
    """
    The recipe of a setup, exported to run on another computer.

    Attributes
    ----------
    name : str
        The name of the setup, with '-' in place of '/'.
    command : str
        The command that runs the fit, in a shell in the folder.
    text : str
        The configuration in YAML. It names no piece of a project and no
        driver, and has the exported names of the files.
    files : list of RecipeFile
        The files that the recipe names, each once.
    """
    name: str
    command: str
    text: str
    files: list[RecipeFile]

    def info(self) -> Export:
        """Return the description of the export for clients."""
        return Export(
            name=self.name, command=self.command, files=tuple(
                ExportFile(name=file.name, size=file.size)
                for file in self.files))

    def write_zip(self, stream: IO[bytes], with_data: bool = True) -> None:
        """
        Write the recipe as a zip file with one folder, which has the
        configuration <name>.yaml and, if with_data, the files. The
        files are not compressed, because the noise of data does not
        compress.
        """
        with zipfile.ZipFile(stream, 'w', strict_timestamps=False) as archive:
            archive.writestr(f'{self.name}/{self.name}.yaml', self.text)
            for file in self.files if with_data else []:
                for path in _files_of(file.path):
                    inside = path.relative_to(file.path).as_posix()
                    name = file.name if inside == '.' \
                        else f'{file.name}/{inside}'
                    archive.write(path, f'{self.name}/{name}')


def export_recipe(
        workspace: Workspace, project: str, setup: str) -> ExportedRecipe:
    """
    Export the recipe of a setup of a project, as the setup is saved.

    Raises
    ------
    NotFound
        If there is no such project or setup.
    OtherFormat
        If the project is of an older version of the format.
    Invalid
        If the setup cannot be read, e.g. because one of its pieces has
        an error, or if the setup names a file that does not exist.
    """
    filename = setup_file(workspace.open_current_project(project), setup)
    with input_errors(str):
        read = gbkfit.setup.read_config(filename)
    name = setup.replace('/', '-')
    files: dict[str, RecipeFile] = {}
    for named in list(named_files(read.config, read.root)):
        if named.path not in files:
            files[named.path] = _recipe_file(
                named, {file.name for file in files.values()})
        rename_file(read.config, named, files[named.path].name)
    sections = {k: v for k, v in read.config.items() if k != 'driver'}
    command = f"gbkfit-cli fit {shlex.quote(f'{name}.yaml')}"
    text = (
        f'# Runs in this folder with: {command}\n'
        + config_text(dict(version=FORMAT_VERSION, root='.') | sections))
    return ExportedRecipe(name, command, text, list(files.values()))


def _recipe_file(named: NamedFile, taken: set[str]) -> RecipeFile:
    """
    Return a file that a recipe names. The file keeps its own name in
    the export. If another file has that name already, the file goes
    into a numbered folder, e.g. 'data/2/cube.fits'.
    """
    if not os.path.exists(named.path):
        message = f"no file '{named.given}'"
        raise Invalid(message, (Problem(
            severity='error', path=named.option, message=message),))
    base = os.path.basename(named.path)
    name, number = f'{_FOLDER}/{base}', 2
    while name in taken:
        name, number = f'{_FOLDER}/{number}/{base}', number + 1
    return RecipeFile(name, named.path, sum(
        file.stat().st_size for file in _files_of(named.path)))


def _files_of(path: str) -> list[Path]:
    """Return the file of a path, or all the files in a folder."""
    if os.path.isfile(path):
        return [Path(path)]
    return sorted(file for file in Path(path).rglob('*') if file.is_file())
