"""
The recipes of fits as files that run on another computer: the
configuration of a setup with the pieces of its project in place, and
the files that it names beside it (see Recipe).
"""

import dataclasses
import os
import shlex
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import IO, Any

import ruamel.yaml
from pydantic import BaseModel

import gbkfit.migration
import gbkfit.outputs
import gbkfit.setup
from gbkfit.config import (
    FORMAT_VERSION,
    ConfigError,
    config_text,
    paths_relative_to,
    resolve_path,
)
from gbkfit_server.errors import NotFound, input_errors
from gbkfit_server.workspace.workspace import Workspace

from .changes import Change, recipe_changes


__all__ = [
    'Recipe',
    'RecipeFile',
    'RecipeFileInfo',
    'RecipeInfo',
    'Recipes'
]


# The folder of the files of a recipe, beside it
_FOLDER = 'data'


class RecipeFileInfo(BaseModel):
    """
    A file that a recipe names: its name relative to the recipe
    (e.g. 'data/cube.fits') and its size (bytes).
    """
    name: str
    size: int


class RecipeInfo(BaseModel):
    """
    The recipe of a fit to export (see Recipe): its name, what runs it
    in its folder, and the files that it names.
    """
    name: str
    command: str
    files: list[RecipeFileInfo]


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
class Recipe:
    """
    The recipe of a fit, which runs on another computer.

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

    def write_zip(self, stream: IO[bytes], files: bool = True) -> None:
        """
        Write it as a zip of one folder of its name: its configuration
        (<name>.yaml) and, if so asked, its files, not compressed (the
        noise of data does not compress).
        """
        with zipfile.ZipFile(stream, 'w', strict_timestamps=False) as archive:
            archive.writestr(f'{self.name}/{self.name}.yaml', self.text)
            for file in self.files if files else []:
                for path in _files_of(file.path):
                    inside = path.relative_to(file.path).as_posix()
                    name = file.name if inside == '.' \
                        else f'{file.name}/{inside}'
                    archive.write(path, f'{self.name}/{name}')


class Recipes:
    """
    The recipes of the fits of the projects of a workspace.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    """

    def __init__(self, workspace: Workspace):
        self._workspace = workspace

    def recipe(self, path: str) -> Recipe:
        """
        Return the recipe of a setup, as its file (relative to the
        workspace) is saved.

        Raises
        ------
        NotFound
            If the setup, or a file that it names, does not exist.
        Invalid
            If the setup cannot be read (e.g. a piece it names has an
            error).
        """
        filename = self._workspace.file(path)
        with input_errors(str):
            read = gbkfit.setup.read_config(filename)
        name = (read.setup or Path(filename).stem).replace('/', '-')
        files: dict[str, RecipeFile] = {}
        for leaf in list(gbkfit.setup.setup_leaves(read.config)):
            if leaf.kind != 'file':
                continue
            with paths_relative_to(read.root):
                full = os.path.abspath(resolve_path(leaf.value))
            if full not in files:
                files[full] = _recipe_file(
                    leaf.value, full, {file.name for file in files.values()})
            _replace(read.config, leaf.path, files[full].name)
        sections = {k: v for k, v in read.config.items() if k != 'driver'}
        command = f"gbkfit-cli fit {shlex.quote(f'{name}.yaml')}"
        text = (
            f'# Runs in this folder with: {command}\n'
            + config_text(dict(version=FORMAT_VERSION, root='.') | sections))
        return Recipe(name, command, text, list(files.values()))

    def changes(
            self,
            path: str,
            since: str,
            texts: Mapping[str, str] | None = None
    ) -> list[Change] | None:
        """
        Return what changed from a recipe (since) to another (path), see
        recipe_changes: each that of a setup (its file as saved, with
        the pieces it names in place; the first, if given, of texts in
        place of the files, e.g. of a job that waits, see Job), or that
        of a run, as it ran (their paths relative to the workspace);
        None if either cannot be read (e.g. the setup has an error, or
        the run kept no configuration).
        """
        try:
            return recipe_changes(
                self._configuration(since, texts), self._configuration(path))
        except (ConfigError, OSError, LookupError, ValueError):
            return None

    def _configuration(
            self, path: str, texts: Mapping[str, str] | None = None
    ) -> dict[str, Any]:
        """
        Return the configuration of a run as it ran, or of a setup, with
        texts in place of files, if given (see changes).
        """
        full = self._workspace.path(path)
        if os.path.isdir(full):
            return self._ran(path)
        return gbkfit.setup.read_config(full, texts=texts).config

    def _ran(self, run: str) -> dict[str, Any]:
        """
        Return the configuration of a run as it ran, in the current
        version of the format.
        """
        kept = gbkfit.outputs.open(self._workspace.path(run))
        with open(kept.filename(kept.product('config')),
                  encoding='utf-8') as f:
            config = ruamel.yaml.YAML(typ='safe').load(f)
        gbkfit.migration.migrate(config)
        return config


def _recipe_file(given: str, path: str, taken: set[str]) -> RecipeFile:
    """
    Return the file of a recipe at a path (given: as the recipe names
    it), by its own name, in a folder of a number if another file has
    it (e.g. 'data/2/cube.fits').
    """
    if not os.path.exists(path):
        raise NotFound(f"the recipe names the file '{given}', which is missing")
    base = os.path.basename(path)
    name, number = f'{_FOLDER}/{base}', 2
    while name in taken:
        name, number = f'{_FOLDER}/{number}/{base}', number + 1
    return RecipeFile(
        name, path, sum(file.stat().st_size for file in _files_of(path)))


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
