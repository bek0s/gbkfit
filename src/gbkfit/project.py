"""
Projects: the folder of a study, whose files hold the pieces of its
setups, one piece per file, in YAML (.yaml) or JSON (.json):

    gbkfit-project.yaml   the marker of the project (its format)
    galaxies/<name>       a galaxy (an item of the section galaxies)
    lenses/<name>         a lens (an item of lenses)
    observations/<name>   an observation (an item of observations)
    datasets/<name>       a dataset (an item of datasets: the data of
                          the observation at its place)
    params/<name>         parameters (the section params, or a layer)
    fitters/<name>        a fitter (the section fitter)
    noise/<name>          a noise (the option noise of an observation)
    psfs/<name>           a PSF (the option psf of an instrument)
    lsfs/<name>           an LSF (the option lsf of an instrument)
    setups/<name>         the configurations of tasks (eval, fit)
    data/                 the data, in any files and folders
    runs/<setup>/<n>/     the runs of the setups, numbered

The name of a piece is the path of its file in its folder, without the
extension, and can have folders (e.g. 'ngc1313/hi'). A piece has one
file: a YAML and a JSON file of one name are an error.

In a configuration in a project, a string in those sections and options
names a piece, and a dictionary is one in place. Of the pieces, only
observations name others (their noise, PSF and LSF). See resolve for
the pieces that a setup uses under its own names, and for the
parameters of each of its items. The relative paths of the
configurations in a project, and of its pieces, are relative to its
folder.
"""

import io
import json
import os
import string
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import ruamel.yaml

from gbkfit.config import (
    FORMAT_VERSION, ConfigError, TextFormat, config_path, config_text,
    config_yaml, plain_values)
from gbkfit.params import merge_layers, prefixed_params
from gbkfit.utils import pathutils
from gbkfit.utils.iterutils import listify


__all__ = [
    'FOLDERS',
    'FORMAT',
    'MARKER',
    'TEMPLATES',
    'Link',
    'PieceRef',
    'Project',
    'Resolved',
    'RunRef',
    'Sources',
    'create',
    'find',
    'open',
    'piece_family',
    'piece_folder',
    'piece_sections',
    'resolve'
]


FORMAT = 'gbkfit-project'
MARKER = 'gbkfit-project.yaml'

# The formats of the files of pieces, by extension
_FORMATS = {
    '.yaml': 'YAML',
    '.json': 'JSON'}

# Where configurations name pieces, with the folders of the pieces: the
# sections of setups, and the options of observations by their paths
_SECTIONS = dict(
    galaxies='galaxies',
    lenses='lenses',
    observations='observations',
    datasets='datasets',
    params='params',
    fitter='fitters')
_OPTIONS = {
    ('noise',): 'noise',
    ('instrument', 'psf'): 'psfs',
    ('instrument', 'lsf'): 'lsfs'}

# The folder of the pieces that each section or option names
_FOLDER_OF = _SECTIONS | {
    path[-1]: folder for path, folder in _OPTIONS.items()}

# The sections of setups that are lists once resolved: an item alone is
# the first (see resolve)
_LISTS = ('galaxies', 'lenses', 'observations', 'datasets')

# The families of the pieces of folders, of those that are members of
# one (see gbkfit.config.families)
_FAMILIES = dict(
    observations='observation',
    datasets='dataset',
    fitters='fitter',
    noise='noise',
    psfs='psf',
    lsfs='lsf')

# The folders of the files of pieces and of setups
FOLDERS = (*_FOLDER_OF.values(), 'setups')

# The templates of new pieces and setups, by folder
# (see Project.create_piece). A setup names the first piece of each
# folder ($galaxies, ...; see string.Template)
TEMPLATES = {
    'galaxies': """\
# A galaxy: its components and their traits. The names of its
# parameters start with those of its components (e.g. disk_incl).
components:
- type: line_thin_disk
  name: disk
  loose: false
  tilted: false
  rnodes: [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]
  rptraits: {type: exponential}
  vptraits: {type: arctan, direction: tan}
  dptraits: {type: uniform}
""",
    'lenses': """\
# A gravitational lens: its pieces of mass at the redshift of its plane,
# which bend the light of the galaxies behind it (every galaxy then
# needs a redshift). Its Einstein radius is that of a source at
# source_redshift. The names of its parameters start with its name and
# those of its pieces (e.g. lens_main_*).
name: lens
redshift: 0.3
source_redshift: 1.5
pieces:
- {name: main, type: sie}
- {name: shear, type: shear}
""",
    'observations': """\
# An observation: how the galaxies are seen (its grid, instrument and
# noise). To fit data, a setup pairs it with a dataset of the project
# (in its section datasets, at the place of the observation), whose
# grid then replaces the grid here. Its PSF, LSF and noise can name
# pieces of the project (e.g. psf: <name>). The spectral convention is
# usually radio for HI, and optical for lines of ionised gas.
type: pixel_spectra
size: [48, 48]
step: [1, 1]
spectral: {size: 40, step: 10, convention: radio}
instrument:
  psf: {type: gauss, sigma: 1.5}
  lsf: {type: gauss, sigma: 15 km/s}
""",
    'datasets': """\
# A dataset: data and their errors (FITS files; paths relative to the
# project), of the type of the observations that setups pair with it
# (in their section datasets, at the places of the observations).
type: pixel_spectra
data: data/cube.fits
error: data/error.fits
""",
    'psfs': """\
# A PSF. Observations name it in their instrument (psf: <name>).
type: gauss
sigma: 1.5
""",
    'lsfs': """\
# An LSF: a dispersion of the light as the instrument gives it (a
# velocity, a wavelength, a frequency or pixels of the data; or fwhm
# instead of sigma). Observations name it in their instrument
# (lsf: <name>).
type: gauss
sigma: 15 km/s
""",
    'noise': """\
# A noise, of mock data. Observations name it (noise: <name>).
type: gauss
rms: 0.01
""",
    'params': """\
# Parameters: fixed values, and free ones (value, min, max). Setups list
# layers of them; a later layer replaces each parameter it gives.
properties:
  disk_xpos: 0
  disk_ypos: 0
  disk_vsys: 0
  disk_posa: {value: 30, min: 0, max: 180}
  disk_incl: {value: 60, min: 5, max: 85}
  disk_rpt_a: 1
  disk_rpt_s: 5
  disk_vpt_rt: 3
  disk_vpt_vt: {value: 180, min: 50, max: 300}
  disk_dpt_a: 20
""",
    'fitters': """\
# A fitter. Least squares (scipy.least_squares) is the quickest;
# samplers (e.g. nautilus) give posteriors.
type: scipy.least_squares
""",
    'setups': """\
# A setup: the pieces of the project it is made of, by name (their paths
# in their folders, without the extension), or written in place.
# Evaluate it, or fit it (a fit needs a fitter, and fits the
# observations with data under their likelihoods: Gaussian by default,
# or one for all as below, or likelihoods by observation name). The
# datasets are the data of the observations, one for each, in their
# order (null for one without data). With several galaxies, name each
# in the setup and give each its own parameters, e.g.
#   galaxies: [{name: source, use: ngc1}, {name: deflector, use: ngc2}]
#   params: [{of: source, use: ngc1}, {of: deflector, use: ngc2}]
# It runs on the host (the CPU) unless it gives a driver.
# driver: {type: cuda}
galaxies: [$galaxies]
# lenses: [$lenses]
observations: [$observations]
# datasets: [$datasets]
params: [$params]
# likelihoods:
#   type: gauss
# fitter: $fitters
""",
}


class PieceRef(NamedTuple):
    """
    A piece (or a setup) of a project, by its folder and name.

    Attributes
    ----------
    folder : str
        The folder (e.g. 'psfs'; see FOLDERS).
    name : str
        The name (e.g. 'ngc1313/hi').
    """
    folder: str
    name: str


class Link(NamedTuple):
    """
    A piece (or a setup) that names a piece, and the piece it names
    (see Project.links).

    Attributes
    ----------
    source : PieceRef
        The piece or setup that names it.
    target : PieceRef
        The piece it names, which may not exist (e.g. once deleted).
    """
    source: PieceRef
    target: PieceRef


class Sources(NamedTuple):
    """
    The files of a configuration and of its pieces (see resolve),
    relative to its project, or to the folder of its file outside one.
    A section that the configuration does not have is None.

    Attributes
    ----------
    file : str
        The file of the configuration, the source of what it has in
        place.
    galaxies, lenses, observations : list of str
        The file of each item.
    datasets : list of (str or None)
        The file of each dataset, in the order of the observations;
        None for an observation without data.
    params : list of (str or list of str)
        The file of each layer; of the parameters of an item from a
        list of pieces, their files.
    parameters : dict of str to str
        The file of the layer that gives the properties of each
        parameter, by name.
    fitter : str
        The file of the fitter.
    noise, psf, lsf : list of (str or None)
        The file of the noise, the PSF and the LSF of each observation;
        None for one without. None if no observation has one.
    """
    file: str
    galaxies: list[str] | None = None
    lenses: list[str] | None = None
    observations: list[str] | None = None
    datasets: list[str | None] | None = None
    params: list[str | list[str]] | None = None
    parameters: dict[str, str] | None = None
    fitter: str | None = None
    noise: list[str | None] | None = None
    psf: list[str | None] | None = None
    lsf: list[str | None] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the sources that are not None, by name."""
        return {
            key: value for key, value in self._asdict().items()
            if value is not None}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Sources:
        """
        Return the sources of a dictionary of them (see to_dict; e.g.
        the product 'setup' of a run, whose other keys are left out).

        Parameters
        ----------
        data : Mapping
            The dictionary.

        Returns
        -------
        Sources
            The sources.

        Raises
        ------
        ValueError
            If it has no file of a configuration ('file').
        """
        if not isinstance(data.get('file'), str):
            raise ValueError(
                "sources have the file of their configuration ('file')")
        return cls(**{key: data[key] for key in cls._fields if key in data})


class RunRef(NamedTuple):
    """
    A run of a setup of a project (see Project.runs).

    Attributes
    ----------
    setup : str
        The name of the setup.
    number : int
        The number of the run among those of the setup (from 1).
    path : str
        The folder of the run (absolute): runs/<setup>/<number>.
    """
    setup: str
    number: int
    path: str


class Resolved(NamedTuple):
    """
    A configuration with its pieces in place, and its sources
    (see resolve).

    Attributes
    ----------
    config : dict
        The configuration, with its pieces in place and the layers of
        its parameters merged.
    sources : Sources
        The files of the configuration and of its pieces.
    """
    config: dict[str, Any]
    sources: Sources


class _Place(NamedTuple):
    """
    The place of the name of a piece in the content of a piece or a
    setup (see _name_places): the parent (a mapping or a list) whose
    item of the key is the name, the folder of the piece it names, and
    the path of the piece in the content once resolved (see resolve):
    that of the item it is (e.g. ['galaxies', 1]), or ['params'] for a
    layer, as the layers are merged.
    """
    parent: Any
    key: Any
    folder: str
    path: list[str | int]

    @property
    def target(self) -> PieceRef:
        """The piece it names."""
        return PieceRef(self.folder, self.parent[self.key])


class Project:
    """
    A project (see the module): its folder, its pieces, its setups and
    their runs.

    Parameters
    ----------
    path : str
        The folder of the project.
    texts : Mapping of str to str, optional
        Texts to read in place of files of the project, by their
        absolute paths (e.g. edits not saved yet).
    """

    def __init__(self, path: str, texts: Mapping[str, str] | None = None):
        self._path = os.path.abspath(path)
        self._texts = dict(texts or {})

    @property
    def path(self) -> str:
        """The folder of the project (absolute)."""
        return self._path

    def version(self) -> int:
        """
        Return the version of the format of its pieces and setups
        (see FORMAT_VERSION), from its marker.

        Raises
        ------
        ValueError
            If the marker is gone, or is not one of a project.
        """
        return _marker(self._path)['version']

    def names(self, folder: str) -> list[str]:
        """
        Return the names of the pieces (or setups) of a folder, in
        order.

        Parameters
        ----------
        folder : str
            The folder (e.g. 'psfs'; see FOLDERS).

        Returns
        -------
        list of str
            The names.

        Raises
        ------
        ValueError
            If the folder is not one of pieces or setups.
        """
        base = Path(self._folder(folder))
        return sorted({
            path.relative_to(base).with_suffix('').as_posix()
            for suffix in _FORMATS for path in base.rglob(f'*{suffix}')})

    def piece(self, folder: str, name: str) -> dict[str, Any]:
        """
        Return a piece (or a setup) by its folder and name.

        Parameters
        ----------
        folder : str
            The folder (e.g. 'psfs'; see FOLDERS).
        name : str
            The name of the piece (e.g. 'ngc1313/hi').

        Returns
        -------
        dict
            The piece.

        Raises
        ------
        ValueError
            If the folder is not one of pieces or setups, the name is
            not a path in it, or the piece has two files.
        ConfigError
            If the piece does not exist, cannot be parsed, or is not a
            dictionary.
        OSError
            If the piece cannot be read.
        """
        filename = self.piece_file(folder, name)
        relative = os.path.relpath(filename, self._path)
        stem = os.path.splitext(relative)[0]
        try:
            piece = self._load(filename)
        except FileNotFoundError:
            raise ConfigError(
                f"the project has no piece '{name}' of {folder} "
                f"({stem}.yaml or .json)") from None
        except (ruamel.yaml.YAMLError, json.JSONDecodeError,
                UnicodeDecodeError) as e:
            raise ConfigError(
                f"the piece {relative} is not "
                f"{_FORMATS[os.path.splitext(filename)[1]]}: {e}") from e
        if not isinstance(piece, dict):
            raise ConfigError(f"the piece {relative} must be a dictionary")
        return piece

    def piece_file(self, folder: str, name: str) -> str:
        """
        Return the file of a piece (or a setup) by its folder and name:
        its YAML or JSON file, or the YAML file of a new one.

        Parameters
        ----------
        folder, name : str
            See piece.

        Returns
        -------
        str
            The file (absolute).

        Raises
        ------
        ValueError
            If the folder is not one of pieces or setups, the name is
            not a path in it, or the piece has two files.
        """
        stem = self._stem(folder, name)
        files = self._files(stem)
        if len(files) > 1:
            raise ValueError(
                f"the piece '{name}' of {folder} has a YAML and a JSON "
                f"file; keep one")
        return files[0] if files else stem + '.yaml'

    def setup_name(self, filename: str) -> str | None:
        """
        Return the name of a setup by its file (see piece_ref).

        Parameters
        ----------
        filename : str
            The file.

        Returns
        -------
        str or None
            The name; None for a file outside the folder setups.
        """
        ref = self.piece_ref(filename)
        return ref.name if ref is not None and ref.folder == 'setups' \
            else None

    def piece_ref(self, filename: str) -> PieceRef | None:
        """
        Return the piece (or the setup) of a file: its folder, and its
        name, the path of the file in the folder without the extension.

        Parameters
        ----------
        filename : str
            The file.

        Returns
        -------
        PieceRef or None
            The piece; None for a file outside the folders of pieces and
            setups.
        """
        parts = Path(os.path.relpath(
            os.path.abspath(filename), self._path)).parts
        if len(parts) < 2 or parts[0] not in FOLDERS:
            return None
        return PieceRef(
            parts[0], Path(*parts[1:]).with_suffix('').as_posix())

    def runs_path(self, name: str) -> str:
        """
        Return the folder of the runs of a setup (runs/<name>).

        Parameters
        ----------
        name : str
            The name of the setup (see setup_name).

        Returns
        -------
        str
            The folder (absolute).

        Raises
        ------
        ValueError
            If the name is not a path in runs/.
        """
        return _inside(os.path.join(self._path, 'runs'), name)

    def make_run_directory(self, name: str) -> str:
        """
        Create the folder of the next run of a setup by name, and return
        it: runs/<name>/<n>, where n is one more than the greatest
        number of its runs (1 for the first). Creating a folder is
        atomic, so two runs started together get two folders.

        Parameters
        ----------
        name : str
            The name of the setup (see setup_name).

        Returns
        -------
        str
            The folder of the run (absolute).

        Raises
        ------
        ValueError
            If the name is not a path in runs/.
        """
        folder = Path(self.runs_path(name))
        folder.mkdir(parents=True, exist_ok=True)
        while True:
            numbers = [run.number for run in _runs_in(name, str(folder))]
            run = folder / str(max(numbers, default=0) + 1)
            try:
                run.mkdir()
                return str(run)
            except FileExistsError:
                # Another run made it first: take the next
                continue

    def runs(self, setup: str | None = None) -> list[RunRef]:
        """
        Return the runs of a setup, or of every setup: the numbered
        folders of runs/<setup>/ (see make_run_directory). The runs of a
        setup deleted are kept.

        Parameters
        ----------
        setup : str, optional
            The name of the setup (see setup_name); by default, every
            setup.

        Returns
        -------
        list of RunRef
            The runs, in the order of their setups and numbers.

        Raises
        ------
        ValueError
            If the name is not a path in runs/.
        """
        if setup is not None:
            return _runs_in(setup, self.runs_path(setup))
        root = os.path.join(self._path, 'runs')
        found = []
        for folder, children, _ in os.walk(root):
            if folder != root:
                # (a run is not walked into)
                setup = Path(os.path.relpath(folder, root)).as_posix()
                found += _runs_in(setup, folder)
                children[:] = [c for c in children if not c.isdigit()]
        return sorted(found)

    def links(self) -> list[Link]:
        """
        Return the links of the pieces and setups of the project
        (see the module): each piece or setup that names a piece, with
        the piece it names, once each. A file that cannot be read names
        none; a piece can be named and not exist (e.g. once deleted).

        Returns
        -------
        list of Link
            The links, in the order of the folders and of the names.
        """
        found: dict[Link, None] = {}
        for folder in ('observations', 'setups'):
            for name in self.names(folder):
                for place in self._name_places(folder, name):
                    found[Link(PieceRef(folder, name), place.target)] = None
        return list(found)

    def uses(self, folder: str, name: str) -> dict[str, list[list]]:
        """
        Return where the setups of the project use a piece: each setup
        that names it, or names an observation that names it (e.g. a
        PSF), with the paths of the piece in the setup once resolved
        (see resolve): those of the items it is (e.g. ['galaxies', 1]),
        or ['params'] for a layer, as the layers are merged. A file that
        cannot be read names none.

        Parameters
        ----------
        folder, name : str
            See piece.

        Returns
        -------
        dict of str to list of list
            The paths, by the names of the setups, in their order.
        """
        found = {}
        for setup in self.names('setups'):
            paths = []
            for place in self._name_places('setups', setup):
                if place.target == (folder, name):
                    paths.append(place.path)
                elif place.folder == 'observations':
                    paths += [
                        place.path + inner.path
                        for inner in self._name_places(*place.target)
                        if inner.target == (folder, name)]
            if paths:
                found[setup] = paths
        return found

    def references(self, folder: str, name: str) -> list[PieceRef]:
        """
        Return the pieces and setups that name a piece (see links).

        Parameters
        ----------
        folder, name : str
            See piece.

        Returns
        -------
        list of PieceRef
            The pieces and setups, in order.
        """
        return list(dict.fromkeys(
            link.source for link in self.links()
            if link.target == (folder, name)))

    def create_piece(
            self,
            folder: str,
            name: str,
            content: Mapping[str, Any] | None = None,
            format: TextFormat = 'yaml'
    ) -> str:
        """
        Create a piece (or a setup) with its content, or from the
        template of its folder (see TEMPLATES), and return its file. A
        setup made from its template names the first piece of each
        folder, if there is one. A JSON file has no comments, so one
        made from a template has only its content.

        Parameters
        ----------
        folder : str
            The folder (e.g. 'psfs'; see FOLDERS).
        name : str
            The name of the piece (e.g. 'ngc1313/hi').
        content : Mapping, optional
            The content of the piece (its options); by default, that of
            the template.
        format : {'yaml', 'json'}, optional
            The format of its file.

        Returns
        -------
        str
            The file of the piece (absolute).

        Raises
        ------
        ValueError
            If the folder is not one of pieces or setups, or the name is
            not a path in it.
        FileExistsError
            If the piece exists.
        """
        stem = self._stem(folder, name)
        if self._files(stem):
            raise FileExistsError(
                f"the project has a piece '{name}' of {folder}")
        if content is None:
            text = self._template(folder)
            if format == 'json':
                text = config_text(_yaml().load(text), 'json')
        else:
            text = config_text(content, format)
        filename = f'{stem}.{format}'
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        with Path(filename).open('x', encoding='utf-8') as f:
            f.write(text)
        return filename

    def update_piece(
            self, folder: str, name: str, content: Mapping[str, Any]
    ) -> str:
        """
        Write the content of a piece (or a setup) that exists, and
        return its file. In a YAML file, the options that change are
        written anew, and the rest of its text (e.g. its comments, and
        the options that stay) as it is.

        Parameters
        ----------
        folder, name : str
            See piece.
        content : Mapping
            The content of the piece (its options).

        Returns
        -------
        str
            The file of the piece (absolute).

        Raises
        ------
        ValueError
            If the folder is not one of pieces or setups, the name is
            not a path in it, or the piece has two files.
        FileNotFoundError
            If the piece does not exist.
        """
        filename = self._existing(folder, name)
        content = plain_values(content)
        try:
            old = _load_editable(filename)
        except (ruamel.yaml.YAMLError, json.JSONDecodeError):
            old = None
        if filename.endswith('.json') or not isinstance(old, Mapping):
            _save(filename, content)
            return filename
        for key in [key for key in old if key not in content]:
            del old[key]
        for key, value in content.items():
            if key not in old or plain_values(old[key]) != value:
                old[key] = value
        _save(filename, old)
        return filename

    def rename_piece(self, folder: str, name: str, new: str) -> str:
        """
        Rename a piece (or a setup), and the pieces and setups that name
        it with it (their other text, e.g. comments, stays as it is);
        and return its new file, of the format of the old one. The
        folders its old name leaves empty go. The runs of a setup stay
        under its old name, as what ran.

        Parameters
        ----------
        folder, name : str
            See piece.
        new : str
            The new name of the piece.

        Returns
        -------
        str
            The new file of the piece (absolute).

        Raises
        ------
        ValueError
            If the folder is not one of pieces or setups, a name is not
            a path in it, or the piece has two files.
        FileNotFoundError
            If the piece does not exist.
        FileExistsError
            If a piece of the new name exists.
        """
        source = self._existing(folder, name)
        stem = self._stem(folder, new)
        if self._files(stem):
            raise FileExistsError(
                f"the project has a piece '{new}' of {folder}")
        target = stem + os.path.splitext(source)[1]
        referring = self.references(folder, name)
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        os.rename(source, target)
        self._prune(folder, source)
        for other, other_name in referring:
            filename = self.piece_file(other, other_name)
            content = _load_editable(filename)
            for place in _name_places(other, content):
                if place.target == (folder, name):
                    place.parent[place.key] = new
            _save(filename, content)
        return target

    def delete_piece(self, folder: str, name: str) -> None:
        """
        Delete a piece (or a setup); the folders its name leaves empty
        go. The pieces and setups that name it still do
        (see references).

        Parameters
        ----------
        folder, name : str
            See piece.

        Raises
        ------
        ValueError
            If the folder is not one of pieces or setups, the name is
            not a path in it, or the piece has two files.
        FileNotFoundError
            If the piece does not exist.
        """
        filename = self._existing(folder, name)
        os.remove(filename)
        self._prune(folder, filename)

    def _folder(self, folder: str) -> str:
        """
        Return a folder of pieces or setups of the project (absolute).

        Raises
        ------
        ValueError
            If the folder is not one of pieces or setups.
        """
        if folder not in FOLDERS:
            raise ValueError(
                f"pieces are in the folders {list(FOLDERS)}; not {folder!r}")
        return os.path.join(self._path, folder)

    def _stem(self, folder: str, name: str) -> str:
        """
        Return the file of a piece (or a setup) by its folder and name,
        without its extension (absolute).

        Raises
        ------
        ValueError
            If the folder is not one of pieces or setups, or the name is
            not a path in it.
        """
        return _inside(self._folder(folder), name)

    def _files(self, stem: str) -> list[str]:
        """
        Return the files of a piece (or a setup) by its file without its
        extension (see _stem): its YAML and JSON files that exist, or
        whose texts are in place of them (see Project).
        """
        return [
            stem + suffix for suffix in _FORMATS
            if stem + suffix in self._texts or os.path.isfile(stem + suffix)]

    def _existing(self, folder: str, name: str) -> str:
        """
        Return the file of a piece (or a setup) that exists.

        Raises
        ------
        ValueError
            If the folder is not one of pieces or setups, the name is
            not a path in it, or the piece has two files.
        FileNotFoundError
            If the piece does not exist.
        """
        filename = self.piece_file(folder, name)
        if not os.path.isfile(filename):
            raise FileNotFoundError(
                f"the project has no piece '{name}' of {folder}")
        return filename

    def _name_places(self, folder: str, name: str) -> list[_Place]:
        """
        Return the places of the names of pieces in a piece or a setup
        (see _name_places); none if it cannot be read.
        """
        try:
            content = self._load(self.piece_file(folder, name))
        except (OSError, ValueError, ruamel.yaml.YAMLError):
            return []
        return list(_name_places(folder, content))

    def _load(self, filename: str) -> Any:
        """
        Return the content of a file of the project, or of its text in
        place of it (see Project): JSON if it ends with .json, else
        YAML.
        """
        text = self._texts.get(filename)
        if text is None:
            text = Path(filename).read_text(encoding='utf-8')
        if filename.endswith('.json'):
            return json.loads(text)
        return _yaml().load(text)

    def _template(self, folder: str) -> str:
        """
        Return the text of a new piece (or setup) of a folder, of its
        template (see TEMPLATES).
        """
        text = TEMPLATES[folder]
        if folder == 'setups':
            text = string.Template(text).substitute({
                f: _yaml_name(next(iter(self.names(f)), ''))
                for f in _FOLDER_OF.values()})
        return text

    def _prune(self, folder: str, filename: str) -> None:
        """
        Remove the folders of a file gone from a folder of the project
        that it leaves empty, up to that folder.
        """
        base = Path(self._path, folder)
        parent = Path(filename).parent
        while parent != base and parent.is_relative_to(base):
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent


def create(path: str) -> Project:
    """
    Create a project: its folder, if needed, its marker, and the folders
    of its pieces, setups, data and runs.

    Parameters
    ----------
    path : str
        The folder of the project.

    Returns
    -------
    Project
        The project.

    Raises
    ------
    FileExistsError
        If the folder is a project already.
    """
    os.makedirs(path, exist_ok=True)
    try:
        with Path(path, MARKER).open('x', encoding='utf-8') as f:
            f.write(config_text(dict(format=FORMAT, version=FORMAT_VERSION)))
    except FileExistsError:
        raise FileExistsError(
            f"{path} is a project already (it has {MARKER})") from None
    for folder in (*FOLDERS, 'data', 'runs'):
        os.makedirs(os.path.join(path, folder), exist_ok=True)
    return Project(path)


def open(path: str) -> Project:
    """
    Open the project of a folder.

    Parameters
    ----------
    path : str
        The folder of the project.

    Returns
    -------
    Project
        The project.

    Raises
    ------
    ValueError
        If the folder has no marker of a project, or one of another
        format or of a newer version.
    """
    if (version := _marker(path)['version']) > FORMAT_VERSION:
        raise ValueError(
            f"the project {path} is of version {version} of {FORMAT}, "
            f"newer than this version of gbkfit reads ({FORMAT_VERSION})")
    return Project(path)


def find(path: str) -> Project | None:
    """
    Return the project of a file or a folder: of the nearest folder with
    the marker of a project, from it up; None if there is none.

    Parameters
    ----------
    path : str
        The file or folder.

    Returns
    -------
    Project or None
        The project, if any.

    Raises
    ------
    ValueError
        If the marker found is invalid (see open).
    """
    folder = os.path.abspath(path)
    if not os.path.isdir(folder):
        folder = os.path.dirname(folder)
    while True:
        if os.path.isfile(os.path.join(folder, MARKER)):
            return open(folder)
        parent = os.path.dirname(folder)
        if parent == folder:
            return None
        folder = parent


def piece_sections() -> tuple[str, ...]:
    """
    Return the sections and the options of configurations that name
    pieces (see piece_folder).
    """
    return tuple(_FOLDER_OF)


def piece_family(folder: str) -> str | None:
    """
    Return the family of the pieces of a folder, if they are members of
    one (see gbkfit.config.families): e.g. 'psf', of psfs; None of
    galaxies.

    Parameters
    ----------
    folder : str
        The folder (see FOLDERS).

    Returns
    -------
    str or None
        The name of the family.

    Raises
    ------
    ValueError
        If the folder is not one of pieces or setups.
    """
    if folder not in FOLDERS:
        raise ValueError(
            f"the folders of pieces and setups are {list(FOLDERS)}; not "
            f"{folder!r}")
    return _FAMILIES.get(folder)


def piece_folder(section: str) -> str:
    """
    Return the folder of the pieces that a section or an option of
    configurations names (e.g. 'lsfs', of 'lsf').

    Parameters
    ----------
    section : str
        The section or the option (e.g. 'lsf').

    Returns
    -------
    str
        The folder.

    Raises
    ------
    ValueError
        If the section names no pieces.
    """
    if section not in _FOLDER_OF:
        raise ValueError(
            f"the sections and options that name pieces are "
            f"{list(_FOLDER_OF)}; not {section!r}")
    return _FOLDER_OF[section]


def resolve(
        config: Mapping[str, Any],
        filename: str,
        project: Project | None
) -> Resolved:
    """
    Put the pieces that a configuration names in place, and merge the
    layers of its section 'params', if it is a list (see merge_layers).

    An item of the sections galaxies, lenses and observations is the
    piece it names, or {name: <name>, use: <piece>}: the piece under a
    name of the configuration (e.g. a galaxy that is the deflector of a
    lens in one setup, and alone in another). An item of the section
    datasets is the piece it names, one in place, or null (an
    observation without data). A layer of params is the piece it names
    or one in place, in the names of the configuration, or the
    parameters of an item of it: {of: <item>, use: <piece or list of
    pieces>}, or {of: <item>, ...} with the options of params in place.
    Those are in the names of the item (e.g. gas_vsys), which its prefix
    makes those of the configuration (e.g. deflector_gas_vsys;
    see prefixed_params), so the parameters of a galaxy are the same in
    every setup it is in.

    Parameters
    ----------
    config : Mapping
        The configuration.
    filename : str
        Its file, the source of what it has in place.
    project : Project or None
        The project it is in, if any.

    Returns
    -------
    Resolved
        The configuration, and its sources.

    Raises
    ------
    ConfigError
        If it names pieces outside a project, or pieces that do not
        exist or have two files, a piece under another name than its
        own, the parameters of an item that it has not (by name), or
        invalid layers of 'params'.
    """
    base = os.path.dirname(filename) if project is None else project.path
    config = dict(config)
    sources: dict[str, Any] = dict(file=os.path.relpath(filename, base))

    def source(section: str, item: Any) -> str:
        path = (filename if not isinstance(item, str)
                else project.piece_file(_FOLDER_OF[section], item))
        return os.path.relpath(path, base)

    for section in ('galaxies', 'lenses', 'observations'):
        items = config.get(section)
        if isinstance(items, (str, Mapping)):
            items = [items]
        if not isinstance(items, list):
            continue
        config[section] = [
            _named_piece(project, item, section, i)
            for i, item in enumerate(items)]
        sources[section] = [
            source(section, item['use'] if _uses(item) else item)
            for item in items]
    if 'observations' in sources:
        resolved = [
            _resolve_observation(
                project, item, i, sources['observations'][i], base)
            for i, item in enumerate(config['observations'])]
        config['observations'] = [observation for observation, _ in resolved]
        for key in (path[-1] for path in _OPTIONS):
            if any(key in found for _, found in resolved):
                sources[key] = [found.get(key) for _, found in resolved]
    # A list of layers, or the name of one; a dictionary is the section
    # itself, in place
    params = config.get('params')
    if isinstance(params, str):
        params = [params]
    if isinstance(params, list):
        config['params'], sources['params'], sources['parameters'] = _layers(
            project, params, _prefixes(config), source)
    if (datasets := config.get('datasets')) is not None:
        # One, or one for each observation, None for one without data
        if not isinstance(datasets, list):
            datasets = [datasets]
        config['datasets'] = [
            None if item is None else _piece(project, item, 'datasets', i)
            for i, item in enumerate(datasets)]
        sources['datasets'] = [
            None if item is None else source('datasets', item)
            for item in datasets]
    if 'fitter' in config:
        item = config['fitter']
        config['fitter'] = _piece(project, item, 'fitter')
        sources['fitter'] = source('fitter', item)
    return Resolved(config, Sources(**sources))


def _resolve_observation(
        project: Project | None,
        observation: Any,
        index: int,
        source: str,
        base: str
) -> tuple[Any, dict[str, str]]:
    """
    Return an observation (the item of the section observations at an
    index) with the pieces that its options name in place (its noise,
    PSF and LSF), and the source of each of those options that it has,
    by name: the file of its piece, or that of the observation (source)
    if it is in place.
    """
    if not isinstance(observation, Mapping):
        return observation, {}
    observation, found = dict(observation), {}
    with config_path('observations', index):
        for (*outer, key), folder in _OPTIONS.items():
            options = _copied(observation, outer)
            if options is None or key not in options:
                continue
            value = options[key]
            with config_path(*outer):
                options[key] = _piece(project, value, key)
            found[key] = (
                source if not isinstance(value, str)
                else os.path.relpath(project.piece_file(folder, value), base))
    return observation, found


def _copied(
        options: dict[str, Any], path: Sequence[str]
) -> dict[str, Any] | None:
    """
    Return the dictionary at a path in a dictionary of options, with a
    copy of each dictionary on the way put in its place, so that the
    piece they are of stays as it is; None if there is none.
    """
    for step in path:
        if not isinstance(options.get(step), Mapping):
            return None
        options[step] = dict(options[step])
        options = options[step]
    return options


def _uses(item: Any) -> bool:
    """
    Check whether an item of a section uses a piece under a name of the
    configuration ({name: <name>, use: <piece>}; see resolve).
    """
    return isinstance(item, Mapping) and 'use' in item


def _named_piece(
        project: Project | None,
        item: Any,
        section: str,
        index: int
) -> Any:
    """
    Return an item of a section of a configuration: the piece it names,
    the piece it uses under a name of the configuration (see resolve),
    or itself.
    """
    if not _uses(item):
        return _piece(project, item, section, index)
    with config_path(section, index):
        if set(item) != {'name', 'use'} or not isinstance(item['use'], str):
            raise ConfigError(
                "an item that uses a piece gives only the piece (use) and "
                "its name (name)")
        piece = _content(project, item['use'], section)
        if not isinstance(piece, Mapping):
            return piece
        own = piece.get('name')
        if own is not None and own != item['name']:
            raise ConfigError(
                f"the piece {item['use']!r} is named {own!r}; it cannot be "
                f"used as {item['name']!r} (take the name out of the piece, "
                f"for the setups to name it)")
        return dict(piece) | dict(name=item['name'])


def _prefixes(config: Mapping[str, Any]) -> dict[str, str]:
    """
    Return the prefixes of the names of the parameters of the named
    items of a configuration (its galaxies, lenses and observations,
    with their pieces in place), by their names: each its name and '_'.
    """
    return {
        item['name']: f"{item['name']}_"
        for section in ('galaxies', 'lenses', 'observations')
        for item in listify(config.get(section))
        if isinstance(item, Mapping) and isinstance(item.get('name'), str)}


def _layers(
        project: Project | None,
        items: Sequence[Any],
        prefixes: Mapping[str, str],
        source: Callable[[str, Any], str]
) -> tuple[dict[str, Any], list[Any], dict[str, str]]:
    """
    Return the merged layers of the section params of a configuration
    (see resolve and merge_layers), the source of each item (a file, or
    of the parameters of an item from pieces, their files), and the
    source of the properties of each parameter, by name.
    """
    layers, files, sources = [], [], []
    for i, item in enumerate(items):
        if isinstance(item, Mapping) and 'of' in item:
            with config_path('params', i):
                own, used = _item_layers(project, item, prefixes, source)
            layers += own
            sources += used
            files.append(
                used if isinstance(item.get('use'), list) else used[0])
        else:
            layers.append(_piece(project, item, 'params', i))
            sources.append(source('params', item))
            files.append(sources[-1])
    with config_path('params'):
        merged, owners = merge_layers(layers)
    return merged, files, {
        name: sources[layer] for name, layer in owners.items()}


def _item_layers(
        project: Project | None,
        item: Mapping[str, Any],
        prefixes: Mapping[str, str],
        source: Callable[[str, Any], str]
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Return the layers of the parameters of an item of a configuration
    (of: its name), from the params pieces it uses (use) or in place,
    with the prefix of the item in their names (see resolve); and the
    file of each layer.
    """
    of = item['of']
    if of not in prefixes:
        raise ConfigError(
            f"the parameters are of {of!r}, which names no galaxy, lens or "
            f"observation of the configuration (by name: {sorted(prefixes)})")
    in_place = {k: v for k, v in item.items() if k not in ('of', 'use')}
    if 'use' in item and in_place:
        raise ConfigError(
            "the parameters of an item are from pieces (use) or in place, "
            "not both")
    uses = item.get('use')
    if isinstance(uses, str):
        uses = [uses]
    if uses is None:
        blocks, files = [in_place], [source('params', None)]
    elif isinstance(uses, list) and all(isinstance(u, str) for u in uses):
        blocks = [_content(project, use, 'params') for use in uses]
        files = [source('params', use) for use in uses]
    else:
        raise ConfigError("use names a params piece, or a list of them")
    layers = []
    for block in blocks:
        if not isinstance(block, Mapping):
            raise ConfigError("a layer of parameters must be a dictionary")
        try:
            layers.append(prefixed_params(block, prefixes[of]))
        except ValueError as e:
            raise ConfigError(str(e)) from None
    return layers, files


def _piece(
        project: Project | None,
        item: Any,
        section: str,
        *index: int | str
) -> Any:
    """
    Return an item of a section (or an option) of a configuration: the
    piece it names, or itself; its errors are at its path.
    """
    with config_path(section, *index):
        return _content(project, item, section)


def _content(project: Project | None, item: Any, section: str) -> Any:
    """
    Return the piece that an item of a section (or an option) of a
    configuration names, or the item itself.
    """
    if not isinstance(item, str):
        return item
    if project is None:
        raise ConfigError(
            f"'{item}' names a piece of a project, but the configuration is "
            f"not in one (no {MARKER} above it)")
    try:
        return project.piece(_FOLDER_OF[section], item)
    except ValueError as e:
        raise ConfigError(str(e)) from None


def _name_places(folder: str, content: Any) -> Iterator[_Place]:
    """
    Yield the places of the names of pieces in the content of a piece or
    a setup of a folder (see the module).
    """
    if not isinstance(content, Mapping):
        return
    if folder == 'observations':
        yield from _observation_places(content, [])
    elif folder == 'setups':
        for section, target in _SECTIONS.items():
            for place in _places(content, section, target, [section]):
                yield place._replace(path=_resolved_path(place.path))
        for i, observation in enumerate(
                listify(content.get('observations'))):
            yield from _observation_places(observation, ['observations', i])


def _resolved_path(path: list[str | int]) -> list[str | int]:
    """
    Return the path of an item of a section of a setup once resolved
    (see resolve): an item alone of a list is its first, and a layer of
    params is the section, as the layers are merged.
    """
    section = path[0]
    if section == 'params':
        return [section]
    if section in _LISTS and len(path) == 1:
        return [section, 0]
    return path


def _observation_places(
        options: Any, path: list[str | int]
) -> Iterator[_Place]:
    """
    Yield the places of the names of pieces in an observation at a path
    (see _name_places).
    """
    for (*outer, key), folder in _OPTIONS.items():
        parent = options
        for step in outer:
            parent = parent.get(step) if isinstance(parent, Mapping) else None
        yield from _places(parent, key, folder, [*path, *outer, key])


def _places(
        parent: Any, key: Any, folder: str, path: list[str | int]
) -> Iterator[_Place]:
    """
    Yield the places of the names of pieces of a folder in the option of
    a parent at a path (see _name_places): a name, a list of them, a
    piece under a name of the setup, or the parameters of an item from
    pieces (see resolve).
    """
    value = parent.get(key) if isinstance(parent, Mapping) else None
    if isinstance(value, str):
        yield _Place(parent, key, folder, path)
    elif isinstance(value, Mapping):
        yield from _places(value, 'use', folder, path)
    elif isinstance(value, list):
        for i, item in enumerate(value):
            if isinstance(item, str):
                yield _Place(value, i, folder, [*path, i])
            elif isinstance(item, Mapping):
                yield from _places(item, 'use', folder, [*path, i])


def _runs_in(setup: str, folder: str) -> list[RunRef]:
    """
    Return the runs of a setup in its folder of runs (see Project.runs),
    in the order of their numbers; none if it has no folder.
    """
    try:
        children = os.listdir(folder)
    except FileNotFoundError:
        return []
    return sorted(
        RunRef(setup, int(child), os.path.join(folder, child))
        for child in children
        if child.isdigit() and os.path.isdir(os.path.join(folder, child)))


def _inside(folder: str, name: str) -> str:
    """
    Return the path of a name in a folder (absolute).

    Raises
    ------
    ValueError
        If the name is not a path in the folder.
    """
    path = os.path.normpath(os.path.join(folder, name))
    if os.path.isabs(name) or not path.startswith(folder + os.sep):
        raise ValueError(
            f"the name must be a path in {os.path.basename(folder)}/; it "
            f"is '{name}'")
    return path


def _marker(path: str) -> dict[str, Any]:
    """
    Return the marker of the project of a folder.

    Raises
    ------
    ValueError
        If the folder has no marker, or one that is not YAML, not of the
        format of projects, or without a version.
    """
    filename = os.path.join(path, MARKER)
    try:
        marker = _yaml().load(Path(filename))
    except FileNotFoundError:
        raise ValueError(f"{path} is not a project (no {MARKER})") from None
    except ruamel.yaml.YAMLError as e:
        raise ValueError(f"{filename} is not YAML: {e}") from e
    if (not isinstance(marker, dict) or marker.get('format') != FORMAT
            or not isinstance(marker.get('version'), int)):
        raise ValueError(f"{filename} is not a marker of {FORMAT}")
    return marker


def _load_editable(filename: str) -> Any:
    """
    Return the content of the file of a piece (or a setup) to rewrite in
    place: JSON, or YAML with its comments and layout.
    """
    text = Path(filename).read_text(encoding='utf-8')
    if filename.endswith('.json'):
        return json.loads(text)
    return config_yaml().load(text)


def _save(filename: str, content: Any) -> None:
    """
    Write the content of the file of a piece (or a setup), atomically
    (a failed write leaves the old file): JSON, or YAML with the
    comments and layout of what _load_editable read.
    """
    if filename.endswith('.json'):
        text = config_text(content, 'json')
    else:
        stream = io.StringIO()
        config_yaml().dump(content, stream)
        text = stream.getvalue()
    pathutils.write_atomic(
        filename, lambda f: Path(f).write_text(text, encoding='utf-8'))


def _yaml_name(name: str) -> str:
    """
    Return a name as an item of a list of YAML (see TEMPLATES): as it
    is, or quoted where YAML would read it as another value (e.g. 1, or
    true).
    """
    try:
        plain = not name or _yaml().load(f'[{name}]') == [name]
    except ruamel.yaml.YAMLError:
        plain = False
    return name if plain else json.dumps(name)


def _yaml() -> ruamel.yaml.YAML:
    """Return a new YAML that reads plain values."""
    return ruamel.yaml.YAML(typ='safe')
