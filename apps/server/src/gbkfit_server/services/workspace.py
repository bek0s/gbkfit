"""
The workspace: the folder that the server serves, with the projects
under it (see gbkfit.project), their files and their runs
(see gbkfit.outputs). The paths of the requests are relative to it, and
stay in it.
"""

import contextlib
import dataclasses
import datetime
import filecmp
import functools
import itertools
import json
import os
import re
import shutil
import uuid
from collections.abc import (
    AsyncIterator, Callable, Iterator, Mapping, Sequence)
from pathlib import Path
from typing import Any

import astropy.units
import numpy as np
import ruamel.yaml
from astropy.io import fits

import gbkfit.dataset
import gbkfit.grid
import gbkfit.io
import gbkfit.outputs
from gbkfit.config import (
    DATA_FORMATS, FORMAT_VERSION, ConfigError, ConfigProblem, config_leaves,
    config_text, paths_relative_to, with_files)
import gbkfit.model
import gbkfit.project
from gbkfit.tasks.migrate import migrate
from gbkfit.tasks.prep import (
    PreparedFiles, preparation_path, read_preparation, write_preparation)
import gbkfit.units

from .errors import Invalid, NotFound
from .runs import check_ended, delete_runs, move_runs, run_status


__all__ = [
    'FolderInfo',
    'ProjectInfo',
    'Workspace',
    'rest_text',
    'run_datasets',
    'run_sources'
]


# The folders not searched for projects: of their data and runs, and
# hidden ones
_SKIPPED = ('data', 'runs', 'node_modules', '__pycache__')

# The endings of the names of the files of data that the server reads:
# those of FITS files
_DATA_FILES = next(
    format_.endings for format_ in DATA_FORMATS if format_.name == 'FITS')

# The folders of the pieces of the Studio, which the library does not
# know and the workspace writes itself: comparisons, of the results of
# fits side by side (their options a dictionary: 'runs', the runs whose
# best fits they compare, by their folders relative to the project,
# e.g. 'runs/disk/2')
_STUDIO_PIECES = ('comparisons',)

# The folders of the pieces whose values of parameters the Studio keeps
# in the piece of params of their name (e.g. galaxies/disk.yaml in
# params/disk.yaml): as one is renamed or deleted, that piece follows
_VALUED = ('galaxies', 'lenses')

# How many descriptions of files of data are kept: the latest used
_DESCRIPTIONS = 64

# How many texts of pieces are kept as options: the latest used
_TEXTS = 1024


@dataclasses.dataclass
class ProjectInfo:
    """
    A project: its path, the names of its pieces and setups by folder
    (and of the pieces of the Studio, e.g. its comparisons), its runs
    ({setup, number, path}, the path relative to the workspace;
    see gbkfit.project.Project.runs), and its links: each piece or setup
    that names a piece, with the piece it names and whether that piece
    is missing ({source: {folder, name}, target: {folder, name},
    missing}; see gbkfit.project.Project.links). Also: whether it has
    notes (its README.md), the file of each piece (YAML or JSON;
    relative to the workspace), the type of each piece that has one (its
    option 'type'), and when the file of each piece last changed (ISO
    8601, UTC), by folder and name; the observations paired with a
    dataset in a setup, both by name ({setup, observation, dataset}; see
    _pairs); the status of the latest run of each setup that has run
    ('running', 'complete', 'failed' or 'interrupted'; see
    gbkfit.outputs.Run.state), by name; and whether it is of an older
    version of the format: nothing is written in it before it is
    migrated (see Workspace.migrate_project).
    """
    path: str
    pieces: dict[str, list[str]]
    runs: list[dict[str, Any]]
    links: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    notes: bool = False
    files: dict[str, dict[str, str]] = dataclasses.field(
        default_factory=dict)
    types: dict[str, dict[str, str]] = dataclasses.field(default_factory=dict)
    modified: dict[str, dict[str, str]] = dataclasses.field(
        default_factory=dict)
    pairs: list[dict[str, str]] = dataclasses.field(default_factory=list)
    latest: dict[str, str] = dataclasses.field(default_factory=dict)
    older: bool = False


@dataclasses.dataclass
class FolderInfo:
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
        """Whether the folder is itself a project ('.'), its only one."""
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

    def project(self, relative: str) -> ProjectInfo:
        """
        Return a project.

        Raises
        ------
        NotFound
            If the folder is not a project.
        """
        path = self.path(relative)
        try:
            target = gbkfit.project.open(path)
        except ValueError as e:
            raise NotFound(str(e)) from e
        pieces = {
            folder: _piece_names(target, folder)
            for folder in (*gbkfit.project.FOLDERS, *_STUDIO_PIECES)}
        files = {
            folder: {
                name: file for name in names
                if (file := _piece_path(target, folder, name)) is not None}
            for folder, names in pieces.items()}
        runs = target.runs()
        links = [
            dict(source=dict(folder=source[0], name=source[1]),
                 target=dict(folder=folder, name=name),
                 missing=name not in pieces.get(folder, ()))
            for source, (folder, name)
            in [*target.links(), *_comparison_links(target)]]
        return ProjectInfo(
            self.relative(path), pieces,
            [dict(setup=run.setup, number=run.number,
                  path=self.relative(run.path)) for run in runs],
            links,
            notes=Path(path, 'README.md').is_file(),
            files={
                folder: {
                    name: self.relative(str(file))
                    for name, file in paths.items()}
                for folder, paths in files.items()},
            types=_types(files),
            modified=_modified(files),
            pairs=_pairs(files.get('setups', {})),
            latest=_latest_runs(runs),
            older=target.version() < FORMAT_VERSION)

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

    def create_project(self, relative: str) -> ProjectInfo:
        """
        Create a project (see gbkfit.project.create).

        Raises
        ------
        Invalid
            If the folder is a project, or in one.
        """
        path = self.path(relative)
        try:
            if (outer := gbkfit.project.find(path)) is not None:
                raise Invalid(
                    f"'{relative}' is in the project "
                    f"'{self.relative(outer.path)}'")
            gbkfit.project.create(path)
        except (OSError, ValueError) as e:
            raise Invalid(f"cannot create the project '{relative}': {e}") \
                from e
        return self.project(relative)

    def create_piece(
            self,
            project: str,
            folder: str,
            name: str,
            content: dict[str, Any] | None = None
    ) -> str:
        """
        Create a piece (or a setup) of a project with its content, or
        from its template (see gbkfit.project.Project.create_piece), and
        return its path. A piece of the Studio (e.g. a comparison) is
        made with its content, or empty.

        Raises
        ------
        NotFound
            If the project does not exist.
        Invalid
            If the folder or the name is invalid, or the piece exists.
        """
        self.check_current(project)
        try:
            target = gbkfit.project.open(self.path(project))
        except ValueError as e:
            raise NotFound(str(e)) from e
        try:
            if folder not in _STUDIO_PIECES:
                return self.relative(
                    target.create_piece(folder, name, content))
            path = _studio_file(target.path, folder, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('x', encoding='utf-8') as f:
                f.write(config_text(content or {}))
            return self.relative(str(path))
        except (ValueError, OSError) as e:
            raise Invalid(f"cannot create the piece '{name}': {e}") from e

    def rename_project(self, relative: str, to: str) -> ProjectInfo:
        """
        Move a project to another folder of the workspace (its pieces
        and setups name their files relative to it, so they follow).

        Raises
        ------
        NotFound
            If the project does not exist.
        Invalid
            If it is the workspace itself, or a run of it is running, or
            the new folder exists, or is in a project.
        """
        source = self._project_path(relative)
        target = self.path(to)
        if source == self._root:
            raise Invalid("the workspace itself cannot move")
        check_ended(gbkfit.project.open(source).runs())
        if os.path.exists(target):
            raise Invalid(f"'{to}' exists")
        try:
            outer = gbkfit.project.find(os.path.dirname(target))
        except ValueError as e:
            raise Invalid(str(e)) from e
        if outer is not None:
            raise Invalid(
                f"'{to}' is in the project '{self.relative(outer.path)}'")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        os.rename(source, target)
        return self.project(self.relative(target))

    def delete_project(self, relative: str) -> None:
        """
        Delete a project, and all its files: its data and runs too.

        Raises
        ------
        NotFound
            If the project does not exist.
        Invalid
            If it is the workspace itself, or a run of it is running.
        """
        path = self._project_path(relative)
        if path == self._root:
            raise Invalid("the workspace itself cannot be deleted")
        check_ended(gbkfit.project.open(path).runs())
        shutil.rmtree(path)

    def migrate_project(self, relative: str) -> str:
        """
        Rewrite a project of an older version of the format in the
        current one, in place (see gbkfit.tasks.migrate), once a copy of
        all of it is beside it (e.g. lecture_old), and return the path
        of the copy.

        Raises
        ------
        NotFound
            If the project does not exist.
        Invalid
            If it is of the current version, or a run of it is running,
            or it cannot be copied or rewritten: it is then as it was,
            unless the error names the copy.
        """
        path = self._project_path(relative)
        project = gbkfit.project.open(path)
        if project.version() == FORMAT_VERSION:
            raise Invalid(f"the project '{relative}' is up to date")
        check_ended(project.runs())
        refused = f"cannot update the project '{relative}'"
        try:
            copy = _copy_beside(path)
        except OSError as e:
            raise Invalid(f"{refused}: it cannot be copied: {e}") from e
        try:
            migrate(path)
        except (ConfigError, ValueError, OSError) as e:
            # (refused as it is read: nothing is written yet)
            if not isinstance(e, OSError) \
                    and project.version() < FORMAT_VERSION:
                shutil.rmtree(copy)
                raise Invalid(f"{refused}: {e}") from e
            raise Invalid(
                f"{refused}: {e}; it is as it was in "
                f"'{self.relative(copy)}'") from e
        return self.relative(copy)

    def references(self, relative: str) -> list[dict[str, str]]:
        """
        Return the pieces and setups of a project that name one of its
        pieces (see gbkfit.project.Project.references), and of a
        dataset, the comparisons of its fits, by its path: their folders
        and names ({folder, name}).

        Raises
        ------
        NotFound
            If the piece is not one of a project.
        """
        target, folder, name = self._piece_of(relative)
        comparisons = [
            source for source, linked in _comparison_links(target)
            if linked == (folder, name)]
        return [
            dict(folder=other, name=other_name)
            for other, other_name
            in [*target.references(folder, name), *comparisons]]

    def rename_piece(self, relative: str, name: str) -> str:
        """
        Rename a piece (or a setup) of a project by its path, and the
        pieces and setups that name it with it
        (see gbkfit.project.Project.rename_piece); a galaxy or a lens
        with its piece of params (see _VALUED), and a setup with its
        runs, which the comparisons then name anew. Return its new path.

        Raises
        ------
        NotFound
            If the piece is not one of a project.
        Invalid
            If the name is invalid, or a piece of it exists; or, of a
            setup, if a run of it has not ended, or the name has runs
            too (of a setup deleted).
        """
        self.check_current(relative)
        target, folder, old = self._piece_of(relative)
        try:
            if folder in _STUDIO_PIECES:
                source = _studio_file(target.path, folder, old)
                path = _studio_file(target.path, folder, name)
                if path.exists():
                    raise FileExistsError(
                        f"the project has a piece '{name}' of {folder}")
                path.parent.mkdir(parents=True, exist_ok=True)
                source.rename(path)
                _prune(Path(target.path, folder), source.parent)
                return self.relative(str(path))
            valued = folder in _VALUED and old in target.names('params')
            if valued and name in target.names('params'):
                raise FileExistsError(
                    f"the project has a piece '{name}' of params")
            runs = target.runs(old) if folder == 'setups' else []
            check_ended(runs)
            if runs and target.runs(name):
                raise FileExistsError(
                    f"runs/{name} has the runs of another, deleted before")
            renamed = target.rename_piece(folder, old, name)
            if valued:
                target.rename_piece('params', old, name)
        except (ValueError, FileExistsError) as e:
            raise Invalid(f"cannot rename the piece '{old}': {e}") from e
        if runs:
            moved = move_runs(target, runs, name)
            _replace_runs(target, dict(zip(runs, moved, strict=True)))
        return self.relative(renamed)

    def copy_piece(self, relative: str) -> tuple[str, str]:
        """
        Copy a piece (or a setup) of a project by its path, its text as
        it is, under the first free name after its own (e.g. disk_copy,
        disk_copy_2), and return the folder and the name of the copy. A
        galaxy or a lens goes with its piece of params (see _VALUED); a
        setup without its runs; a dataset names the files of data of
        the other, which stay while either does (see delete_data).

        Raises
        ------
        NotFound
            If the piece is not one of a project.
        """
        self.check_current(relative)
        target, folder, name = self._piece_of(relative)
        # The pieces to copy: of its name, in each of these folders
        folders = [folder]
        if folder in _VALUED and name in target.names('params'):
            folders.append('params')
        # (a copy of a copy is another of the first; a name is taken by
        # the values, or the runs, that it would find too)
        taken = {
            *_piece_names(target, folder),
            *(target.names('params') if folder in _VALUED else ()),
            *(run.setup for run in target.runs() if folder == 'setups')}
        first = re.sub(r'_copy(_\d+)?$', '', name)
        copy = next(
            other for other in _alternatives(f'{first}_copy')
            if other not in taken)
        for each in folders:
            source = _piece_path(target, each, name)
            shutil.copyfile(
                source,
                source.with_name(Path(copy).name + source.suffix))
        return folder, copy

    def update_piece(self, relative: str, content: dict[str, Any]) -> None:
        """
        Write the content of a piece (or a setup) of a project by its
        path (see gbkfit.project.Project.update_piece: its comments
        stay; those of a piece of the Studio go).

        Raises
        ------
        NotFound
            If the piece is not one of a project.
        """
        self.check_current(relative)
        target, folder, name = self._piece_of(relative)
        if folder not in _STUDIO_PIECES:
            target.update_piece(folder, name, content)
            return
        _studio_file(target.path, folder, name).write_text(
            config_text(content), encoding='utf-8')

    def delete_piece(self, relative: str, runs: bool = False) -> None:
        """
        Delete a piece (or a setup) of a project by its path; its files
        of data stay. A galaxy or a lens goes with its piece of params
        (see _VALUED): a new one of its name starts from its defaults.
        The runs of a setup stay, unless they are to go with it (runs).

        Raises
        ------
        NotFound
            If the piece is not one of a project.
        Invalid
            If a run that is to go cannot (see delete_run); nothing is
            then deleted.
        """
        self.check_current(relative)
        target, folder, name = self._piece_of(relative)
        if folder == 'setups' and runs:
            gone = target.runs(name)
            delete_runs(gone)
            _replace_runs(target, dict.fromkeys(gone))
        if folder not in _STUDIO_PIECES:
            target.delete_piece(folder, name)
            if folder in _VALUED and name in target.names('params'):
                target.delete_piece('params', name)
            return
        path = _studio_file(target.path, folder, name)
        path.unlink()
        _prune(Path(target.path, folder), path.parent)

    def delete_run(self, relative: str) -> None:
        """
        Delete a run of a project by its folder, with all its files; the
        comparisons that name it lose it.

        Raises
        ------
        NotFound
            If the folder is not that of a run of a project.
        Invalid
            If the run has not ended, or the folder has files but no
            manifest of a run (see runs.delete_runs).
        """
        self.check_current(relative)
        path = self.path(relative)
        try:
            project = gbkfit.project.find(path)
        except ValueError as e:
            raise NotFound(str(e)) from e
        runs = [] if project is None \
            else [run for run in project.runs() if run.path == path]
        if not runs:
            raise NotFound(f"no run '{relative}'")
        delete_runs(runs)
        _replace_runs(project, dict.fromkeys(runs))

    def _project_path(self, relative: str) -> str:
        """
        Return the folder of a project (absolute).

        Raises
        ------
        NotFound
            If the folder is not a project.
        """
        path = self.path(relative)
        try:
            gbkfit.project.open(path)
        except ValueError as e:
            raise NotFound(str(e)) from e
        return path

    def _piece_of(
            self, relative: str
    ) -> tuple[gbkfit.project.Project, str, str]:
        """
        Return the project of a piece (or a setup) by its path, and its
        folder and name.

        Raises
        ------
        NotFound
            If the file is not a piece of a project.
        """
        path = self.path(relative)
        try:
            target = gbkfit.project.find(path)
        except ValueError as e:
            raise NotFound(str(e)) from e
        parts = Path(os.path.relpath(path, target.path)).parts \
            if target is not None else ()
        if len(parts) < 2 or not os.path.isfile(path):
            raise NotFound(f"no piece '{relative}'")
        folder, name = parts[0], Path(*parts[1:]).with_suffix('').as_posix()
        if _piece_path(target, folder, name) != Path(path):
            raise NotFound(f"no piece '{relative}'")
        return target, folder, name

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

    def piece(self, relative: str) -> dict[str, Any]:
        """
        Return a piece (or a setup) of a project: the options of its
        file.

        Raises
        ------
        NotFound
            If the file does not exist.
        Invalid
            If it is not YAML (or JSON, by its extension), or not a
            dictionary.
        """
        text = self.read_text(relative)
        try:
            piece = json.loads(text) if relative.endswith('.json') \
                else ruamel.yaml.YAML(typ='safe').load(text)
        except (ruamel.yaml.YAMLError, json.JSONDecodeError) as e:
            raise Invalid(f"cannot read '{relative}': {e}") from e
        if not isinstance(piece, dict):
            raise Invalid(f"'{relative}' is not a dictionary of options")
        return piece

    def folder(self, relative: str) -> FolderInfo:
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
        return FolderInfo(
            self.relative(str(path)),
            [entry.name for entry in entries if entry.is_dir()],
            [dict(name=entry.name, size=entry.stat().st_size,
                  data=entry.name.lower().endswith(_DATA_FILES))
             for entry in entries if entry.is_file()])

    def describe(
            self, relative: str,
            spectral: gbkfit.io.SpectralReading = gbkfit.io.SpectralReading(),
            unit: str | None = None, stated: Sequence[str] = (),
            plane: int | None = None
    ) -> list[dict[str, Any]]:
        """
        Describe a file of data from its headers
        (see gbkfit.io.describe_fits), with its spectral axis read as
        given where its headers do not say (see SpectralReading), the
        unit of its values, which replaces BUNIT, the options of the
        grid that a dataset of it states (stated, e.g. 'rpix'), and the
        image to describe of its arrays of several (plane), if given:
        each of its arrays (its index, name, shape and axes, in the
        order of the model, unit, the names of its images, of an array
        of several, see gbkfit.io.HDUDescription.planes, the size of its
        pixels in that order (only the spatial ones while its spectral
        axis cannot be read: velocities of no convention, or wavelengths
        without a rest), beam, the noise its header states, whether its
        velocities are ambiguous, problems, the rest of its spectral
        axis as text, if any, the velocities of its channels, and what
        the values of that axis are, see gbkfit.io.spectral_quantity).

        Raises
        ------
        NotFound
            If the file does not exist.
        Invalid
            If it is not a file of data that GBKFIT reads, or has no
            arrays (e.g. only tables).
        """
        path = self.file(relative)
        if not path.lower().endswith(_DATA_FILES):
            raise Invalid(
                f"'{relative}' is not a file of data that GBKFIT reads: "
                f"FITS ({', '.join(_DATA_FILES)})")
        try:
            hdus = _description(
                path, os.stat(path).st_mtime_ns, spectral, unit,
                tuple(stated), plane)
        except OSError as e:
            raise Invalid(
                f"{relative}: {str(e).removeprefix(f'{path}: ')}") from e
        if not hdus:
            raise Invalid("no image or cube in it")
        return [
            dict(index=hdu.index, name=hdu.name, shape=list(hdu.shape),
                 axes=list(hdu.axes), axis_units=list(hdu.axis_units),
                 unit=_readable_unit(hdu.unit), planes=list(hdu.planes),
                 # Of all axes, or of those on the sky alone while
                 # the spectral one cannot be read
                 step=None if hdu.sky_step is None
                 else [float(step) for step in (
                     hdu.sky_step if hdu.coords is None
                     else hdu.coords.step)],
                 # The pixel the model measures x and y from: 0-based
                 rpix=None if hdu.coords is None
                 else [float(r) for r in hdu.coords.rpix[:2]],
                 beam=None if hdu.beam is None else dict(
                     bmaj=np.asarray(hdu.beam.bmaj).tolist(),
                     bmin=np.asarray(hdu.beam.bmin).tolist(),
                     bpa=np.asarray(hdu.beam.bpa).tolist()),
                 rms=hdu.rms, ambiguous_velocity=hdu.ambiguous_velocity,
                 # The paths of files in the problems: in the
                 # workspace
                 problems=[
                     dict(severity=p.severity, path=p.path,
                          message=p.message.replace(path, relative))
                     for p in hdu.problems],
                 holds=hdu.error_kind, marks=hdu.mask_kind,
                 rest=_rest_text(hdu.coords),
                 velocities=_velocities(hdu),
                 spectral_quantity=hdu.spectral_quantity,
                 spectral_values=hdu.spectral_values,
                 spectral_medium=None if hdu.spectral_medium is None
                 else hdu.spectral_medium.value)
            for hdu in hdus]

    def check_dataset(
            self, project: str, options: Mapping[str, Any]
    ) -> list[dict[str, Any]]:
        """
        Check how the files of a dataset of the options of a piece of a
        project (its files relative to the project) fit together, from
        their headers alone (see gbkfit.dataset.check_files): its
        problems, each at the path of its option.

        Raises
        ------
        Invalid
            If a file is out of the workspace.
        """
        return self._check(project, options, gbkfit.dataset.check_files)

    def check_dataset_values(
            self, project: str, options: Mapping[str, Any]
    ) -> list[dict[str, Any]]:
        """
        Check the values of a dataset, as check_dataset its files
        (see gbkfit.dataset.check_values).

        Raises
        ------
        Invalid
            If a file is out of the workspace.
        """
        return self._check(project, options, gbkfit.dataset.check_values)

    def _check(
            self,
            project: str,
            options: Mapping[str, Any],
            check: Callable[[Mapping[str, Any]], Sequence[ConfigProblem]]
    ) -> list[dict[str, Any]]:
        """
        Return the problems that a check finds of a dataset of a project
        (see check_dataset).
        """
        folder = self.path(project)
        for leaf in config_leaves(options, gbkfit.dataset.Dataset):
            if leaf.kind == 'file':
                self.path(os.path.join(project, leaf.value))
        with paths_relative_to(folder):
            problems = check(options)
        return [problem._asdict() for problem in problems]

    def header(
            self, relative: str, hdu: int | str | None = None
    ) -> list[str]:
        """
        Return the header of an HDU of a file of data as it is in the
        file: its cards, as lines of text (their spaces at the end left
        out; the END card too). The HDU is that given, by its index
        (also as text, e.g. '1') or its name (EXTNAME), or by default
        the first with data (else the first).

        Raises
        ------
        NotFound
            If the file, or its HDU, does not exist.
        Invalid
            If it is not a file of data that GBKFIT reads.
        """
        path = self.file(relative)
        if not path.lower().endswith(_DATA_FILES):
            raise Invalid(
                f"'{relative}' is not a file of data that GBKFIT reads: "
                f"FITS ({', '.join(_DATA_FILES)})")
        if isinstance(hdu, str) and hdu.isdigit():
            hdu = int(hdu)
        try:
            with gbkfit.io.open_fits(path) as hdus:
                if hdu is None:
                    found = next((
                        each for each in hdus
                        if each.is_image and each.header.get('NAXIS', 0)),
                        hdus[0])
                else:
                    try:
                        found = hdus[hdu]
                    except (IndexError, KeyError):
                        raise NotFound(
                            f"{relative}: HDU {hdu!r} missing") from None
                return [str(card).rstrip() for card in found.header.cards]
        except OSError as e:
            raise Invalid(
                f"{relative}: {str(e).removeprefix(f'{path}: ')}") from e

    def preparation(self, relative: str) -> dict[str, Any] | None:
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
            found = read_preparation(self.file(relative))
        except ValueError as e:
            raise Invalid(str(e)) from e
        if found is None:
            return None
        found = found.with_paths(self.relative)
        return dict(
            task=found.task, options=found.options, files=found.files,
            time=found.created)

    def delete_data(self, relative: str) -> None:
        """
        Delete a file of data of a project (one of its folder data), if
        no piece, setup or run of the project names it (by its name, as
        a careful check), and the record of how it was prepared.

        Raises
        ------
        NotFound
            If the file does not exist.
        Invalid
            If it is not a file of data of the folder data of a project,
            or the project names it.
        """
        self.check_current(relative)
        path = Path(self.file(relative))
        if not path.name.lower().endswith(_DATA_FILES) \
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
            # (but the records of preparations, which name their files)
            parts = text.relative_to(project).parts
            if parts[0] == 'data' or any(p.startswith('.') for p in parts):
                continue
            if path.name in text.read_text(errors='replace'):
                raise Invalid(
                    f"'{relative}' is in use: "
                    f"{text.relative_to(project).as_posix()} names it")
        if read_preparation(str(path)) is not None:
            os.remove(preparation_path(str(path)))
        path.unlink()

    def import_data(self, project: str, relative: str) -> str:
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
        self.check_current(project)
        source = Path(self.file(relative))
        folder = self._data_folder(project)
        if source.is_relative_to(folder):
            return self.relative(str(source))
        temporary = self._temporary_data(folder, source.name)
        try:
            shutil.copyfile(source, temporary)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return self._keep(temporary, source.name)

    async def receive_data(
            self, project: str, name: str, chunks: AsyncIterator[bytes]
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
        self.check_current(project)
        temporary = self._temporary_data(self._data_folder(project), name)
        try:
            with temporary.open('wb') as f:
                async for chunk in chunks:
                    f.write(chunk)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return self._keep(temporary, name)

    def keep_prepared(
            self, files: PreparedFiles, folder: str) -> PreparedFiles:
        """
        Move the files that a task of prep wrote (files, as it returned
        them) into a folder, each as keep_data keeps it, with the record
        of how they were prepared (see gbkfit.tasks.prep.Preparation)
        following them, and return their paths.
        """
        data = files['file_d']
        preparation = read_preparation(
            data if isinstance(data, str) else data[0])
        moved = {}

        def keep(path: str) -> str:
            relative = self.keep_data(path, folder)
            moved[os.path.abspath(path)] = self.path(relative)
            return relative
        kept = with_files(files, PreparedFiles, keep)
        if preparation is not None:
            write_preparation(
                preparation.with_paths(lambda path: moved.get(path, path)))
        return kept

    def keep_data(self, filename: str, folder: str) -> str:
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
        temporary = self._temporary_data(Path(folder), name)
        os.replace(filename, temporary)
        return self._keep(temporary, name)

    def _data_folder(self, project: str) -> Path:
        """
        Return the folder data of a project.

        Raises
        ------
        NotFound
            If the project does not exist.
        """
        try:
            return Path(gbkfit.project.open(self.path(project)).path, 'data')
        except ValueError as e:
            raise NotFound(str(e)) from e

    def _temporary_data(self, folder: Path, name: str) -> Path:
        """
        Return a temporary file of a file of data of a folder (made if
        needed) by its name.

        Raises
        ------
        Invalid
            If the name is not that of a file of data that GBKFIT reads.
        """
        if name != Path(name).name or not name.lower().endswith(_DATA_FILES):
            raise Invalid(
                f"'{name}' is not the name of a file of data that GBKFIT "
                f"reads: FITS ({', '.join(_DATA_FILES)})")
        folder.mkdir(exist_ok=True)
        return _temporary(folder / name)

    def _keep(self, temporary: Path, name: str) -> str:
        """
        Keep a new file of data (a temporary file of its folder) by its
        name, and return its path: that of the file of the name already
        there if it is the same, or else of the name, or of the first
        free one numbered after it (e.g. cube-2.fits).
        """
        try:
            for target in _numbered(temporary.parent, name):
                if not target.exists():
                    os.replace(temporary, target)
                    return self.relative(str(target))
                if filecmp.cmp(temporary, target, shallow=False):
                    return self.relative(str(target))
        finally:
            temporary.unlink(missing_ok=True)
        raise AssertionError("unreachable: the names are endless")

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
        Write the text of a file, and its folders: atomically, so that
        readers see the old text or the new one.
        """
        self.check_current(relative)
        path = Path(self.path(relative))
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = _temporary(path)
        temporary.write_text(text)
        os.replace(temporary, path)

    def run(self, relative: str) -> dict[str, Any]:
        """
        Return a run: its manifest, and the datasets it fitted
        (see run_datasets), if it is a run of a project.

        Raises
        ------
        NotFound
            If the folder is not a run.
        """
        try:
            run = gbkfit.outputs.open(self.path(relative))
        except ValueError as e:
            raise NotFound(str(e)) from e
        sources = run_sources(run)
        try:
            project = gbkfit.project.find(run.path)
        except ValueError:
            # (its project's marker cannot be read)
            project = None
        return dict(
            path=self.relative(run.path), task=run.task, options=run.options,
            status=run_status(run), gbkfit_version=run.gbkfit_version,
            created=run.created, updated=run.updated,
            products=[p.dump() for p in run.products()],
            datasets=[] if project is None or sources is None
            else run_datasets(project, sources))

    def array(self, relative: str, plane: int | None = None) -> np.ndarray:
        """
        Return the data of a FITS file as float32, or one plane of them
        (along their first axis).

        Raises
        ------
        NotFound
            If the file does not exist.
        Invalid
            If it has no data, or not the plane.
        """
        try:
            data = fits.getdata(self.path(relative))
        except FileNotFoundError as e:
            raise NotFound(f"no file '{relative}'") from e
        except (OSError, IndexError) as e:
            raise Invalid(f"'{relative}' has no data: {e}") from e
        if plane is not None:
            if not 0 <= plane < data.shape[0] or data.ndim < 2:
                raise Invalid(
                    f"'{relative}' of shape {data.shape} has no plane {plane}")
            data = data[plane]
        return np.ascontiguousarray(data, dtype=np.float32)


def setup_lines(project: gbkfit.project.Project) -> gbkfit.model.LineCatalogue:
    """
    Return the lines and bands that the setups of a project declare
    (their sections 'lines' and 'bands'), which its pieces may name.
    A setup that cannot be read, or whose lines are not valid, adds
    none (its own checks say why); a name declared twice is that of
    the first setup.
    """
    lines, bands = {}, {}
    for name in project.names('setups'):
        try:
            setup = project.piece('setups', name)
            declared = setup.get('lines') or {}, setup.get('bands') or {}
            gbkfit.model.LineCatalogue(*declared)
        except (ConfigError, ValueError, TypeError, AttributeError):
            continue
        lines = declared[0] | lines
        bands = declared[1] | bands
    return gbkfit.model.LineCatalogue(lines, bands)


def rest_text(rest: astropy.units.Quantity) -> str:
    """
    Return a rest wavelength or frequency as short text, as the Studio
    shows it: a wavelength in Angstrom (um from 1 um), a frequency in
    GHz (MHz below 1 GHz).
    """
    if rest.unit.physical_type == 'length':
        unit = 'Angstrom' if rest.to_value('um') < 1 else 'um'
    else:
        unit = 'GHz' if rest.to_value('GHz') >= 1 else 'MHz'
    return f"{rest.to_value(unit):.7g} {unit}"


@functools.lru_cache(_DESCRIPTIONS)
def _description(
        path: str, changed: int, spectral: gbkfit.io.SpectralReading,
        unit: str | None, stated: tuple[str, ...], plane: int | None
) -> list[gbkfit.io.HDUDescription]:
    """
    Return the description of a file of data (see
    gbkfit.io.describe_fits), kept while the file does not change
    (changed: when it last did, st_mtime_ns): that of one of tens of
    arrays takes seconds, and each screen that shows it asks for it.
    """
    return gbkfit.io.describe_fits(
        path, spectral=spectral, unit=unit, stated=stated, plane=plane)


def _velocities(hdu: gbkfit.io.HDUDescription) -> dict[str, Any] | None:
    """
    Return the velocities of the first and last channels of an array
    (km/s), as read, and their convention; None if it has no spectral
    axis that can be read.
    """
    if hdu.coords is None or hdu.spectral_quantity is None:
        return None
    step, rpix, rval = (
        float(each[-1])
        for each in (hdu.coords.step, hdu.coords.rpix, hdu.coords.rval))
    convention = gbkfit.grid.VelocityConvention.of(hdu.coords.spectral)
    return dict(
        convention=(convention.name() or
                    gbkfit.grid.DopplerConvention.RELATIVISTIC).value,
        first=rval - rpix * step,
        last=rval + (hdu.shape[-1] - 1 - rpix) * step)


def _rest_text(coords: gbkfit.grid.Coords | None) -> str | None:
    """Return the text of the rest of world coordinates, if any."""
    if coords is None or coords.spectral is None \
            or coords.spectral.rest is None:
        return None
    return rest_text(coords.spectral.rest)


def _studio_file(project: str, folder: str, name: str) -> Path:
    """
    Return the file of a piece of the Studio of a project (absolute) by
    its folder and name.

    Raises
    ------
    ValueError
        If the name is not a path in the folder.
    """
    base = Path(project, folder)
    path = Path(os.path.normpath(base / f'{name}.yaml'))
    if os.path.isabs(name) or not path.is_relative_to(base):
        raise ValueError(
            f"the name of a piece must be a path in {folder}/; it is "
            f"'{name}'")
    return path


def _studio_pieces_of(
        project: str, folder: str
) -> Iterator[tuple[str, Path]]:
    """
    Yield the pieces of the Studio of a project of a folder: their names
    and files, in the order of the names.
    """
    base = Path(project, folder)
    for path in sorted(base.rglob('*.yaml')):
        yield path.relative_to(base).with_suffix('').as_posix(), path


def _piece_names(project: gbkfit.project.Project, folder: str) -> list[str]:
    """
    Return the names of the pieces (or the setups) of a project of a
    folder, or of the pieces of its Studio.
    """
    if folder in _STUDIO_PIECES:
        return [name for name, _ in _studio_pieces_of(project.path, folder)]
    return project.names(folder)


def _piece_path(
        project: gbkfit.project.Project, folder: str, name: str
) -> Path | None:
    """
    Return the file of a piece (or a setup) of a project, or of a piece
    of its Studio, by its folder and name; None if the folder is not one
    of pieces, or the piece has two files.
    """
    if folder in _STUDIO_PIECES:
        try:
            return _studio_file(project.path, folder, name)
        except ValueError:
            return None
    try:
        return Path(project.piece_file(folder, name))
    except ValueError:
        return None


def _comparison_links(
        project: gbkfit.project.Project
) -> list[tuple[tuple[str, str], tuple[str, str]]]:
    """
    Return the links of the comparisons of a project
    (see gbkfit.project.Project.links): each with the datasets of the
    project that its runs fitted, once each. A file that cannot be read
    has none.
    """
    datasets = set(project.names('datasets'))
    found: dict[tuple[tuple[str, str], tuple[str, str]], None] = {}
    for name, path in _studio_pieces_of(project.path, 'comparisons'):
        for run in _compared_runs(_read_yaml_quietly(path)):
            for dataset in _fitted_datasets(project, run):
                if dataset in datasets:
                    found[('comparisons', name), ('datasets', dataset)] = None
    return list(found)


def _compared_runs(comparison: Any) -> list[str]:
    """
    Return the runs that a comparison of the given options compares, by
    their folders relative to the project (see _STUDIO_PIECES).
    """
    runs = comparison.get('runs') if isinstance(comparison, dict) else None
    if not isinstance(runs, list):
        return []
    return [run for run in runs if isinstance(run, str)]


def _fitted_datasets(
        project: gbkfit.project.Project, relative: str
) -> list[str | None]:
    """
    Return the datasets that a run of a project fitted, by its folder
    relative to it (see run_datasets); none of one that cannot be read.
    """
    try:
        run = gbkfit.outputs.open(os.path.join(project.path, relative))
    except ValueError:
        return []
    sources = run_sources(run)
    return [] if sources is None else run_datasets(project, sources)


def _replace_runs(
        project: gbkfit.project.Project,
        replaced: Mapping[
            gbkfit.project.RunRef, gbkfit.project.RunRef | None]
) -> None:
    """
    Replace runs of a project in the comparisons that name them (see
    _STUDIO_PIECES): each with that it moved to, or with none if it is
    deleted.
    """
    def named(run: gbkfit.project.RunRef) -> str:
        return Path(os.path.relpath(run.path, project.path)).as_posix()

    names = {
        named(old): None if new is None else named(new)
        for old, new in replaced.items()}
    for _, path in _studio_pieces_of(project.path, 'comparisons'):
        content = _read_yaml_quietly(path)
        runs = _compared_runs(content)
        if names.keys().isdisjoint(runs):
            continue
        now = [names.get(run, run) for run in runs]
        content = content | dict(runs=[run for run in now if run is not None])
        path.write_text(config_text(content), encoding='utf-8')


def _types(
        files: dict[str, dict[str, Path]]
) -> dict[str, dict[str, str]]:
    """
    Return the type of each piece of a project that has one (its option
    'type'), by folder and name, of their files.
    """
    types: dict[str, dict[str, str]] = {}
    for folder, paths in files.items():
        for name, path in paths.items():
            options = _read_yaml_quietly(path)
            if isinstance(options, dict) \
                    and isinstance(kind := options.get('type'), str):
                types.setdefault(folder, {})[name] = kind
    return types


def _pairs(setups: dict[str, Path]) -> list[dict[str, str]]:
    """
    Return the observations that setups pair with a dataset, as they
    pair them (by position), of the files of the setups by name: the
    names of the pieces of both (no pair of one that is in place).
    """
    def pieces(options: dict[str, Any], section: str) -> list[str | None]:
        items = options.get(section)
        # A piece by name, or under a name of the setup ({name, use})
        names = [
            item.get('use') if isinstance(item, dict) else item
            for item in (items if isinstance(items, list) else [items])]
        return [name if isinstance(name, str) else None for name in names]

    pairs = []
    for setup, path in setups.items():
        options = _read_yaml_quietly(path)
        if not isinstance(options, dict):
            continue
        pairs.extend(
            dict(setup=setup, observation=observation, dataset=dataset)
            for observation, dataset in zip(
                pieces(options, 'observations'), pieces(options, 'datasets'),
                strict=False)
            if observation is not None and dataset is not None)
    return pairs


def _modified(
        files: dict[str, dict[str, Path]]
) -> dict[str, dict[str, str]]:
    """
    Return when the file of each piece of a project last changed (ISO
    8601, UTC), by folder and name, of their files.
    """
    return {
        folder: {
            name: datetime.datetime.fromtimestamp(
                path.stat().st_mtime, datetime.UTC).isoformat()
            for name, path in paths.items()}
        for folder, paths in files.items() if paths}


def run_sources(run: gbkfit.outputs.Run) -> gbkfit.project.Sources | None:
    """
    Return the sources of the setup of a run (its product 'setup';
    see gbkfit.project.Sources); None if it has none (e.g. a run of a
    configuration outside a project) or they cannot be read.
    """
    try:
        with open(run.filename(run.product('setup')), encoding='utf-8') as f:
            return gbkfit.project.Sources.from_dict(json.load(f))
    except (ValueError, LookupError, OSError):
        return None


def run_datasets(
        project: gbkfit.project.Project, sources: gbkfit.project.Sources
) -> list[str | None]:
    """
    Return the dataset of each observation of the setup of a run, by
    name, of its sources (see run_sources): None for an observation
    without data, or with data in place.
    """
    names = []
    for source in sources.datasets or []:
        piece = None if source is None \
            else project.piece_ref(os.path.join(project.path, source))
        names.append(
            piece.name if piece is not None and piece.folder == 'datasets'
            else None)
    return names


def _latest_runs(runs: Sequence[gbkfit.project.RunRef]) -> dict[str, str]:
    """
    Return the status of the latest run of each setup that has run, by
    name, of the runs of a project in their order (see
    gbkfit.project.Project.runs); none of one whose manifest cannot be
    read (e.g. as it is made).
    """
    latest = {run.setup: run for run in runs}
    statuses = {}
    for name, run in latest.items():
        try:
            statuses[name] = gbkfit.outputs.open(run.path).state
        except (ValueError, KeyError):
            continue
    return statuses


def _read_yaml_quietly(path: Path) -> Any:
    """
    Return the options of a file of YAML (or JSON, which YAML reads),
    to read only (see _options_of); none if it cannot be read.
    """
    try:
        return _options_of(path.read_text(encoding='utf-8'))
    except (OSError, ruamel.yaml.YAMLError):
        return None


@functools.lru_cache(_TEXTS)
def _options_of(text: str) -> Any:
    """
    Return the options of a text of YAML, kept, and so never to be
    changed: a project is read at each event of its runs, and the texts
    of its pieces take most of that time.
    """
    return ruamel.yaml.YAML(typ='safe').load(text)


def _prune(base: Path, folder: Path) -> None:
    """
    Remove a folder of a piece gone and those above it that it leaves
    empty, up to the folder of its kind (base).
    """
    while folder != base and folder.is_relative_to(base):
        try:
            folder.rmdir()
        except OSError:
            break
        folder = folder.parent


def _copy_beside(folder: str) -> str:
    """
    Copy a folder beside itself, named as the old one (e.g. lecture_old,
    or lecture_old_2 if there is one), and return the copy; it is there
    once it is whole.
    """
    copy = next(
        name for name in _alternatives(f'{folder}_old')
        if not os.path.lexists(name))
    temporary = _temporary(Path(copy))
    try:
        shutil.copytree(folder, temporary, symlinks=True)
        os.rename(temporary, copy)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return copy


def _alternatives(name: str) -> Iterator[str]:
    """
    Yield a name, then numbered (e.g. disk_copy, disk_copy_2, ...).
    """
    yield name
    for number in itertools.count(2):
        yield f'{name}_{number}'


def _temporary(path: Path) -> Path:
    """
    Return a temporary file beside a file, which is written first and
    then replaces it, so that readers see the old file or the whole new
    one.
    """
    return path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')


def _numbered(folder: Path, name: str) -> Iterator[Path]:
    """
    Yield the files of a name of a file of data in a folder: itself,
    then numbered (e.g. cube.fits, cube-2.fits, cube-3.fits).
    """
    ending = next(e for e in _DATA_FILES if name.lower().endswith(e))
    stem, ending = name[:-len(ending)], name[-len(ending):]
    yield folder / name
    for number in itertools.count(2):
        yield folder / f'{stem}-{number}{ending}'


def _readable_unit(text: str | None) -> str | None:
    """
    Return the unit of the values of an array (BUNIT, as its header
    writes it, e.g. Jy/beam.km/s) as gbkfit writes it (e.g. Jy km
    beam-1 s-1), or as written if it is not a unit.
    """
    if text is None:
        return None
    try:
        return gbkfit.units.format_unit(gbkfit.units.parse_unit(text))
    except ValueError:
        return text
