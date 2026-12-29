"""
The recipes of fits as files that run on another computer: the
configuration of a setup with the pieces of its project in place, and
the files that it names beside it (see ExportedRecipe).
"""

import dataclasses
import os
import shlex
import zipfile
from pathlib import Path
from typing import IO, Any

import gbkfit.setup
from gbkfit.config import FORMAT_VERSION, config_text
from gbkfit_server.errors import Invalid, input_errors
from gbkfit_server.model import Model, Problem
from gbkfit_server.workspace.named_files import NamedFile, named_files
from gbkfit_server.workspace.piece_files import setup_file
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'Export',
    'ExportFile',
    'ExportedRecipe',
    'Exports',
    'RecipeFile'
]


# The folder of the files of a recipe, beside it
_FOLDER = 'data'


class ExportFile(Model):
    """A file that a recipe names."""
    name: str
    """Relative to the recipe (e.g. 'data/cube.fits')."""
    size: int
    """In bytes."""


class Export(Model):
    """The recipe of a setup, to run on another computer."""
    name: str
    command: str
    """What runs it in its folder, in a shell."""
    files: tuple[ExportFile, ...]
    """Those that it names, once each."""


@dataclasses.dataclass
class RecipeFile:
    """
    A file that a recipe names (or a folder, of a measurement set).

    Attributes
    ----------
    name : str
        Its name relative to the recipe (e.g. 'data/cube.fits').
    path : str
        Its path on this computer.
    size : int
        Its size, in bytes.
    """
    name: str
    path: str
    size: int


@dataclasses.dataclass
class ExportedRecipe:
    """
    The recipe of a setup, which runs on another computer.

    Attributes
    ----------
    name : str
        Its name (that of its setup).
    command : str
        What runs it in its folder, in a shell.
    text : str
        Its configuration (YAML), which names no piece of a project and
        no driver, and its files by their names here.
    files : list of RecipeFile
        The files that it names, once each.
    """
    name: str
    command: str
    text: str
    files: list[RecipeFile]

    def info(self) -> Export:
        """Return what is told of it."""
        return Export(
            name=self.name, command=self.command, files=tuple(
                ExportFile(name=file.name, size=file.size)
                for file in self.files))

    def write_zip(self, stream: IO[bytes], with_data: bool = True) -> None:
        """
        Write it as a zip of one folder of its name: its configuration
        (<name>.yaml) and, if so asked, its files, not compressed (the
        noise of data does not compress).
        """
        with zipfile.ZipFile(stream, 'w', strict_timestamps=False) as archive:
            archive.writestr(f'{self.name}/{self.name}.yaml', self.text)
            for file in self.files if with_data else []:
                for path in _files_of(file.path):
                    inside = path.relative_to(file.path).as_posix()
                    name = file.name if inside == '.' \
                        else f'{file.name}/{inside}'
                    archive.write(path, f'{self.name}/{name}')


class Exports:
    """
    What exports the recipes of the setups of a workspace.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    """

    def __init__(self, workspace: Workspace):
        self._workspace = workspace

    def recipe(self, project: str, setup: str) -> ExportedRecipe:
        """
        Return the recipe of a setup of a project, as it is saved.

        Raises
        ------
        NotFound
            If there is no such project or setup.
        OtherFormat
            If the project is of an older version.
        Invalid
            If the setup cannot be read (e.g. a piece it names has an
            error), or names a file that does not exist.
        """
        filename = setup_file(
            self._workspace.open_current_project(project), setup)
        with input_errors(str):
            read = gbkfit.setup.read_config(filename)
        name = setup.replace('/', '-')
        files: dict[str, RecipeFile] = {}
        for named in list(named_files(read.config, read.root)):
            if named.path not in files:
                files[named.path] = _recipe_file(
                    named, {file.name for file in files.values()})
            _replace(read.config, named.option, files[named.path].name)
        sections = {k: v for k, v in read.config.items() if k != 'driver'}
        command = f"gbkfit-cli fit {shlex.quote(f'{name}.yaml')}"
        text = (
            f'# Runs in this folder with: {command}\n'
            + config_text(dict(version=FORMAT_VERSION, root='.') | sections))
        return ExportedRecipe(name, command, text, list(files.values()))


def _recipe_file(named: NamedFile, taken: set[str]) -> RecipeFile:
    """
    Return a file that a recipe names, by its own name, in a folder of a
    number if another file has it (e.g. 'data/2/cube.fits').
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
    """Return the files of a path: itself, or those in the folder."""
    if os.path.isfile(path):
        return [Path(path)]
    return sorted(file for file in Path(path).rglob('*') if file.is_file())


def _replace(config: Any, path: tuple[str | int, ...], value: str) -> None:
    """Replace the leaf of a configuration at a path."""
    *parents, last = path
    for key in parents:
        config = config[key]
    config[last] = value
