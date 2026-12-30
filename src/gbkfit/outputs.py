"""
The outputs of GBKFIT: each run of a task writes a directory of standard
files (FITS, ECSV, JSON and YAML) and a manifest, gbkfit.json, which
lists every product with its kind (e.g. 'model', 'residual', 'samples')
and the ids of what it is of (e.g. the observation and the data item).
Readers look products up by kind and ids, never by file name (see open);
tasks write them with a RunWriter (see create and reopen), or as outputs
(see Output and write_outputs).

The manifest is rewritten (atomically, as every file) after each
product, so a reader always sees a consistent run, also while it is
running (its status is then 'running'), and every minute while the run
is open, so that a reader tells a run whose process died without a word
(e.g. killed by the system for want of memory; see Run.state).
"""

import dataclasses
import datetime
import json
import math
import os
import platform
import signal
import threading
import typing
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path, PurePosixPath
from types import TracebackType
from typing import Any, Literal, NamedTuple, TypeAlias

import astropy.io.fits as fits
import numpy as np
import ruamel.yaml
from astropy.table import Table

import gbkfit.units
from gbkfit._version import __version__
from gbkfit.config import config_text
from gbkfit.control import Stopped
from gbkfit.grid import GridData, SpectraData
from gbkfit.io import read_image, write_data, write_image, write_spectra
from gbkfit.utils import numutils, pathutils


__all__ = [
    'FORMAT',
    'FORMAT_VERSION',
    'MANIFEST',
    'IfExists',
    'Output',
    'Product',
    'Run',
    'RunWriter',
    'Status',
    'create',
    'make_directory',
    'open',
    'product_extension',
    'provenance_cards',
    'reopen',
    'write_fits',
    'write_outputs'
]


# The name and the version of the format of the manifest: additive
# changes (new kinds, ids or fields) keep the version, so that readers
# of older versions still read newer runs
FORMAT = 'gbkfit-run'
FORMAT_VERSION = 1

# The file name of the manifest, in the directory of a run
MANIFEST = 'gbkfit.json'

# The status of a run: still running, finished, stopped by an error, or
# stopped before its end without one (e.g. by Ctrl-C, or a kill), with
# or without what it had until then
Status: TypeAlias = Literal['running', 'complete', 'failed', 'interrupted']

# What to do if the directory of a run exists (see make_directory)
IfExists: TypeAlias = Literal['fail', 'overwrite', 'unique']

# The extensions of the files of products, each that of its format
_EXTENSIONS = ('.fits', '.ecsv', '.json', '.yaml', '.png', '.pdf', '.svg')

# The formats of figures, written as the bytes of their files
_FIGURES = ('png', 'pdf', 'svg')

# The values that JSON and YAML products hold (with lists and dicts of
# them)
_PLAIN = (type(None), bool, int, float, str, list, tuple, dict, np.generic)

# How often an open run rewrites its manifest (s), and how long after
# that a run that says it is running is taken as interrupted (s), where
# its process cannot be looked up: it died without a word
# (see Run.state)
_HEARTBEAT = 60.0
_STALE = 600.0


@dataclasses.dataclass(frozen=True)
class Product:
    """
    A product of a run, as its manifest lists it.

    Attributes
    ----------
    path : str
        Its file, relative to the directory of the run ('/'-separated).
    kind : str
        What it is (e.g. 'model', 'residual', 'samples', 'figure').
    ids : dict of str to str
        What it is of (e.g. observation, galaxy, component, item).
    format : str
        The format of its file ('fits', 'ecsv', 'json', 'yaml', or that
        of a file written by other code, e.g. 'log').
    unit : str or None
        The unit of its values, if it has one (the columns of a table
        carry their own).
    shape : tuple of int or None
        The shape of its array (numpy order), or (nrows,) of a table.
    title : str or None
        A short title (e.g. for the caption of a figure of it).
    description : str or None
        What it is, in words.
    sources : tuple of str or None
        The products it is made from, by their paths (e.g. those of the
        run that a figure shows).
    """
    path: str
    kind: str
    ids: dict[str, str]
    format: str
    unit: str | None = None
    shape: tuple[int, ...] | None = None
    title: str | None = None
    description: str | None = None
    sources: tuple[str, ...] | None = None

    def matches(self, kind: str | None, ids: Mapping[str, str]) -> bool:
        """
        Return whether it is of the given kind (any, if None) and has
        the given ids (it may have others).

        Parameters
        ----------
        kind : str or None
            The kind, if any.
        ids : Mapping of str to str
            The ids.

        Returns
        -------
        bool
            Whether it matches.
        """
        return (kind is None or self.kind == kind) and all(
            self.ids.get(name) == value for name, value in ids.items())

    def dump(self) -> dict[str, Any]:
        """
        Return it as an entry of a manifest.

        Returns
        -------
        dict
            The entry (JSON values).
        """
        info = dict(
            path=self.path, kind=self.kind, ids=self.ids, format=self.format,
            unit=self.unit,
            shape=None if self.shape is None else list(self.shape),
            title=self.title, description=self.description,
            sources=None if self.sources is None else list(self.sources))
        return {key: x for key, x in info.items() if x is not None}

    @classmethod
    def load(cls, info: Mapping[str, Any]) -> Product:
        """
        Return the product of an entry of a manifest.

        Parameters
        ----------
        info : Mapping
            The entry.

        Returns
        -------
        Product
            The product.
        """
        shape, sources = info.get('shape'), info.get('sources')
        return cls(
            info['path'], info['kind'], dict(info.get('ids', {})),
            info['format'], info.get('unit'),
            None if shape is None else tuple(shape), info.get('title'),
            info.get('description'),
            None if sources is None else tuple(sources))


class Output(NamedTuple):
    """
    An output to write as a product of a run (see write_outputs).

    Attributes
    ----------
    path : str
        Its file, relative to the directory of the run.
    kind : str
        What it is (e.g. 'model', 'residual').
    value : Any
        What to write (see RunWriter.write).
    ids : dict of str to str
        What it is of (e.g. observation, item).
    title : str or None
        A short title.
    description : str or None
        What it is, in words.
    """
    path: str
    kind: str
    value: Any
    ids: dict[str, str]
    title: str | None = None
    description: str | None = None


class Run:
    """
    A run of a task, as its manifest describes it (see open).

    Attributes
    ----------
    path : str
        Its directory.
    task : str
        The task that made it (e.g. 'eval', 'fit', 'plot').
    options : dict
        The options of the task that tell its products apart (e.g. the
        mode of eval).
    status : {'running', 'complete', 'failed', 'interrupted'}
        Whether the task is still running, finished, stopped by an
        error, or stopped before its end without one, as the manifest
        says (see state).
    gbkfit_version : str
        The version of GBKFIT that made it.
    created, updated : str
        When it was created, and when its manifest was last written (ISO
        8601, UTC).
    """

    def __init__(self, path: str, manifest: Mapping[str, Any]) -> None:
        self.path = path
        self.task: str = manifest['task']
        self.options: dict[str, Any] = dict(manifest.get('options', {}))
        self.status: Status = manifest['status']
        self.gbkfit_version: str = manifest['gbkfit_version']
        self.created: str = manifest['created']
        self.updated: str = manifest['updated']
        self._process: dict[str, Any] | None = manifest.get('process')
        self._products = [Product.load(p) for p in manifest['products']]

    @property
    def state(self) -> Status:
        """
        Its status as far as it is known: that of its manifest, but
        'interrupted' for one that says it is running, whose process
        died without a word (e.g. killed by the system for want of
        memory): it is no longer there, or, of a run of another machine,
        has not rewritten the manifest for a while (see RunWriter).
        """
        if self.status == 'running' and (
                _is_gone(self._process) or _age(self.updated) > _STALE):
            return 'interrupted'
        return self.status

    def interrupt(self) -> None:
        """
        Interrupt it as Ctrl-C does, from any process of its machine
        (e.g. a fit then ends with its best so far, see
        gbkfit.tasks.fit). It is only asked to stop: its state says when
        it has.

        Raises
        ------
        RuntimeError
            If it is not running, or its process is not one that this
            one can interrupt (e.g. of another machine).
        """
        if self.state != 'running':
            raise RuntimeError(f"run {self.path} is not running")
        if not _is_here(self._process):
            raise RuntimeError(
                f"run {self.path} is not running on this machine")
        try:
            os.kill(self._process['id'], signal.SIGINT)
        except ProcessLookupError:  # It has just ended
            pass
        except PermissionError as e:
            raise RuntimeError(
                f"run {self.path} is of another user") from e

    def products(
            self,
            kind: str | None = None,
            **ids: str
    ) -> list[Product]:
        """
        Return its products of a kind (any, by default) and with the
        given ids, in the order they were written.

        Parameters
        ----------
        kind : str, optional
            The kind.
        **ids : str
            The ids (e.g. observation='observation0').

        Returns
        -------
        list of Product
            The products.

        Examples
        --------
        >>> run.products('model', observation='observation0')
        """
        return [p for p in self._products if p.matches(kind, ids)]

    def product(self, kind: str, **ids: str) -> Product:
        """
        Return its one product of a kind and with the given ids.

        Parameters
        ----------
        kind : str
            The kind.
        **ids : str
            The ids.

        Returns
        -------
        Product
            The product.

        Raises
        ------
        LookupError
            If it has none, or several.
        """
        found = self.products(kind, **ids)
        if len(found) != 1:
            raise LookupError(
                f"run {self.path} has {len(found)} products of kind "
                f"{kind!r} with the ids {ids}; one was asked for")
        return found[0]

    def filename(self, product: Product) -> str:
        """
        Return the absolute path of the file of a product.

        Parameters
        ----------
        product : Product
            The product.

        Returns
        -------
        str
            The path.
        """
        return os.path.join(self.path, *PurePosixPath(product.path).parts)

    def read(self, product: Product) -> Any:
        """
        Return a product, as astropy and Python objects: a FITS file as
        its primary HDU (with its data in memory; its header has the
        world coordinates and the unit), an ECSV file as an astropy
        Table (with the units of its columns), and a JSON or YAML file
        as its values.

        Parameters
        ----------
        product : Product
            The product.

        Returns
        -------
        PrimaryHDU, Table or JSON values
            Its content.

        Raises
        ------
        ValueError
            If it is in another format (read its file, see filename).
        """
        filename = self.filename(product)
        match product.format:
            case 'fits':
                return fits.PrimaryHDU(*read_image(filename))
            case 'ecsv':
                return Table.read(filename, format='ascii.ecsv')
            case 'json':
                return json.loads(Path(filename).read_text(encoding='utf-8'))
            case 'yaml':
                return ruamel.yaml.YAML(typ='safe').load(Path(filename))
        raise ValueError(
            f"products in the format {product.format!r} have no reader; "
            f"read the file {filename}")


class RunWriter:
    """
    Write the products of a run of a task, and its manifest (see create
    and reopen). Threads can write products at once. While it is open,
    it rewrites the manifest every minute, so that readers tell a run
    whose process died (see Run.state).

    Use it as a context manager: on leaving, the status of the run is
    'complete'; 'failed' if an error left, and 'interrupted' if a
    request to stop did (e.g. KeyboardInterrupt, of Ctrl-C, or Stopped,
    of a StopControl), or if it stopped short (see stopped_short).
    """

    def __init__(
            self,
            path: str,
            task: str,
            options: Mapping[str, Any],
            created: str,
            products: Iterable[Product]
    ) -> None:
        self.path = path
        self._task = task
        self._options = dict(options)
        self._created = created
        self._status: Status = 'running'
        self._short = False
        self._products = {product.path: product for product in products}
        self._lock = threading.Lock()
        self._write_manifest()
        self._closed = threading.Event()
        self._heartbeat = threading.Thread(
            target=self._beat, name='gbkfit-run-heartbeat', daemon=True)
        self._heartbeat.start()

    def __enter__(self) -> RunWriter:
        return self

    def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            traceback: TracebackType | None
    ) -> None:
        # A request to stop is not an error: Stopped, or an exception
        # that is not an Exception (KeyboardInterrupt, SystemExit)
        stopped = self._short if exc_type is None else (
            issubclass(exc_type, Stopped)
            or not issubclass(exc_type, Exception))
        self.close(
            'interrupted' if stopped
            else 'complete' if exc_type is None else 'failed')

    def stopped_short(self) -> None:
        """
        Say that the run was asked to stop, and ends with what it has so
        far (e.g. a fit, with its best point): it is 'interrupted', not
        'complete', when it is left.
        """
        self._short = True

    def write(
            self,
            path: str,
            kind: str,
            value: Any,
            *,
            unit: gbkfit.units.AnyUnit | None = None,
            title: str | None = None,
            description: str | None = None,
            sources: Iterable[str] | None = None,
            **ids: str
    ) -> Product:
        """
        Write a product, and add it to the manifest (a product of the
        same path is replaced, e.g. a best fit so far).

        The extension of the path gives the format, which must suit the
        value:

        - .fits: data on a grid (GridData) or spectra (SpectraData),
          with their world coordinates and unit, or another array (with
          the given unit); the header has provenance cards (ORIGIN,
          DATE, GBKFVER, GBKFTASK and GBKFKIND);
        - .ecsv: an astropy Table, with the units of its columns and the
          provenance in its metadata;
        - .json and .yaml: numbers, strings, lists and dicts (strict
          JSON: NaN and infinities are null);
        - .png, .pdf and .svg: the bytes of a figure (e.g. from
          matplotlib's savefig).

        Parameters
        ----------
        path : str
            The file, relative to the directory of the run
            ('/'-separated, without '..').
        kind : str
            What it is (e.g. 'model', 'residual', 'samples').
        value : Any
            What to write.
        unit : AnyUnit, optional
            The unit of an array (data on a grid and spectra carry their
            own).
        title : str, optional
            A short title (e.g. for the caption of a figure of it).
        description : str, optional
            What it is, in words.
        sources : Iterable of str, optional
            The products it is made from, by their paths.
        **ids : str
            What it is of (e.g. observation='ngc1313', item='vlos').

        Returns
        -------
        Product
            Its entry in the manifest.

        Raises
        ------
        ValueError
            If the path is invalid, or its extension is not of a format.
        TypeError
            If the value does not suit the format, a unit is given for a
            value that carries its own, or an id is not a string.
        """
        path = _check_path(path)
        _check_ids(path, ids)
        extension = PurePosixPath(path).suffix
        if extension not in _EXTENSIONS:
            raise ValueError(
                f"the extension of {path!r} must be one of "
                f"{list(_EXTENSIONS)}")
        format_ = extension[1:]
        write, unit, shape = self._writer(path, format_, kind, value, unit)
        pathutils.write_atomic(self.filename(path), write)
        return self._add(Product(
            path, kind, ids, format_, unit, shape, title, description,
            None if sources is None else tuple(sources)))

    def record(
            self,
            path: str,
            kind: str,
            format: str,
            *,
            title: str | None = None,
            description: str | None = None,
            **ids: str
    ) -> Product:
        """
        Add a product that other code writes (e.g. a log, written as it
        goes) to the manifest; write it to its filename (see filename).

        Parameters
        ----------
        path : str
            Its file, relative to the directory of the run.
        kind : str
            What it is.
        format : str
            The format of its file (e.g. 'log').
        title : str, optional
            A short title.
        description : str, optional
            What it is, in words.
        **ids : str
            What it is of.

        Returns
        -------
        Product
            Its entry in the manifest.

        Raises
        ------
        ValueError
            If the path is invalid.
        TypeError
            If an id is not a string.
        """
        path = _check_path(path)
        _check_ids(path, ids)
        return self._add(Product(
            path, kind, ids, format, None, None, title, description))

    def filename(self, path: str) -> str:
        """
        Return the absolute path of a file of the run, and create its
        directory.

        Parameters
        ----------
        path : str
            The file, relative to the directory of the run.

        Returns
        -------
        str
            The absolute path.
        """
        filename = os.path.join(self.path, *PurePosixPath(path).parts)
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        return filename

    def close(
            self,
            status: Literal['complete', 'failed', 'interrupted'] = 'complete'
    ) -> None:
        """
        Write the final status of the run to its manifest, and stop
        rewriting it.

        Parameters
        ----------
        status : {'complete', 'failed', 'interrupted'}, optional
            The status (see Status).
        """
        self._closed.set()
        self._heartbeat.join()
        with self._lock:
            self._status = status
            self._write_manifest()

    def _writer(
            self,
            path: str,
            format_: str,
            kind: str,
            value: Any,
            unit: gbkfit.units.AnyUnit | None
    ) -> tuple[Callable[[str], None], str | None, tuple[int, ...] | None]:
        """
        Return how to write a value to a file of a format, its unit and
        its shape.
        """
        carries_unit = isinstance(value, (GridData, SpectraData))
        if unit is not None and not isinstance(value, np.ndarray):
            raise TypeError(
                f"{path}: a unit is given only for an array; a "
                f"{type(value).__name__} carries its own, or has none")
        cards = provenance_cards(self._task, kind)
        if format_ == 'fits' and carries_unit:
            return (lambda f: write_fits(
                f, value, cards=cards, checksum=True, overwrite=True),
                _unit_text(value.unit), value.data.shape)
        if format_ == 'fits' and isinstance(value, np.ndarray):
            return (lambda f: write_fits(
                f, value, unit=unit, cards=cards, checksum=True,
                overwrite=True),
                _unit_text(unit), value.shape)
        if format_ == 'ecsv' and isinstance(value, Table):
            table = value.copy(copy_data=False)
            table.meta.update({key.lower(): v for key, v in cards.items()})
            return (lambda f: table.write(
                f, format='ascii.ecsv', overwrite=True), None, (len(table),))
        # Data on a grid and spectra are tuples, but not plain values
        if (format_ in ('json', 'yaml') and isinstance(value, _PLAIN)
                and not carries_unit):
            text = config_text(_strict(numutils.nativify(value)), format_)
            return (lambda f: Path(f).write_text(text, encoding='utf-8'),
                    None, None)
        if format_ in _FIGURES and isinstance(value, bytes):
            return lambda f: Path(f).write_bytes(value), None, None
        raise TypeError(
            f"{path}: a {type(value).__name__} cannot be written as "
            f"{format_}")

    def _beat(self) -> None:
        """Rewrite the manifest until closed (see _HEARTBEAT)."""
        while not self._closed.wait(_HEARTBEAT):
            with self._lock:
                self._write_manifest()

    def _add(self, product: Product) -> Product:
        """Add a product to the manifest (replacing one of its path)."""
        with self._lock:
            self._products.pop(product.path, None)
            self._products[product.path] = product
            self._write_manifest()
        return product

    def _write_manifest(self) -> None:
        """Write the manifest, atomically."""
        manifest = dict(
            format=FORMAT, version=FORMAT_VERSION, task=self._task,
            options=self._options, status=self._status,
            gbkfit_version=__version__, created=self._created,
            updated=_now(),
            process=dict(machine=platform.node(), id=os.getpid()),
            products=[p.dump() for p in self._products.values()])
        text = config_text(_strict(manifest), 'json')
        pathutils.write_atomic(
            os.path.join(self.path, MANIFEST),
            lambda f: Path(f).write_text(text, encoding='utf-8'))


def open(path: str) -> Run:
    """
    Open a run: read its manifest.

    A run that is still running gives its products so far; open it again
    to see newer ones.

    Parameters
    ----------
    path : str
        The directory of the run.

    Returns
    -------
    Run
        The run.

    Raises
    ------
    ValueError
        If the directory has no manifest of a run, or one of a newer
        version of the format.
    """
    path = os.path.abspath(path)
    filename = os.path.join(path, MANIFEST)
    try:
        manifest = json.loads(Path(filename).read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        raise ValueError(f"{path} is not a run of GBKFIT: {e}") from e
    if (not isinstance(manifest, dict) or manifest.get('format') != FORMAT
            or not isinstance(manifest.get('version'), int)):
        raise ValueError(
            f"{filename} is not the manifest of a run of GBKFIT")
    if manifest['version'] > FORMAT_VERSION:
        raise ValueError(
            f"run {path} is of version {manifest['version']} of the format, "
            f"newer than this GBKFIT reads ({FORMAT_VERSION}); upgrade GBKFIT")
    return Run(path, manifest)


def create(
        path: str,
        task: str,
        if_exists: IfExists = 'fail',
        options: Mapping[str, Any] | None = None
) -> RunWriter:
    """
    Create the directory of a run of a task, and its manifest (status
    'running').

    Parameters
    ----------
    path : str
        The directory.
    task : str
        The task (e.g. 'eval', 'fit', 'plot').
    if_exists : {'fail', 'overwrite', 'unique'}
        What to do if the directory exists: raise an error, use it (its
        manifest is replaced; files of the earlier run that this one
        does not rewrite stay, but are not in the manifest), or create
        the first free path with a numeric suffix (e.g. 'out_1').
    options : Mapping, optional
        The options of the task that tell its products apart (JSON
        values; e.g. the mode of eval).

    Returns
    -------
    RunWriter
        The writer of the run.

    Raises
    ------
    ValueError
        If if_exists is none of its choices.
    FileExistsError
        If the directory exists and if_exists is 'fail', or the path
        is a file.
    """
    return RunWriter(
        make_directory(path, if_exists), task, options or {}, _now(), ())


def reopen(path: str) -> RunWriter:
    """
    Reopen a run that is not running to write more products (status
    'running' again; e.g. to resume a fit, or to add a bootstrap to it),
    keeping its products.

    Parameters
    ----------
    path : str
        The directory of the run.

    Returns
    -------
    RunWriter
        The writer of the run.

    Raises
    ------
    ValueError
        If the directory is not a run that this GBKFIT reads (see open),
        or the run is running (see Run.state): two writers would drop
        each other's products from its manifest.
    """
    run = open(path)
    if run.state == 'running':
        raise ValueError(
            f"run {run.path} is still running (one whose process died on "
            f"another machine reads 'interrupted' {_STALE / 60:.0f} minutes "
            f"after it was last updated)")
    return RunWriter(
        run.path, run.task, run.options, run.created, run.products())


def make_directory(path: str, if_exists: IfExists) -> str:
    """
    Create the directory of a run, e.g. to know it before the run starts
    (create then writes into it with if_exists 'overwrite').

    Creating a directory is atomic, so two runs cannot both create the
    same one.

    Parameters
    ----------
    path : str
        The directory.
    if_exists : {'fail', 'overwrite', 'unique'}
        What to do if it exists: fail, use it, or create the first free
        path with a numeric suffix (e.g. output_1).

    Returns
    -------
    str
        The directory created (or used), absolute.

    Raises
    ------
    ValueError
        If if_exists is none of its choices.
    FileExistsError
        If the directory exists and if_exists is 'fail', or the path
        is a file.
    """
    if if_exists not in typing.get_args(IfExists):
        raise ValueError(
            f"if_exists must be 'fail', 'overwrite' or 'unique'; it is "
            f"{if_exists!r}")
    directory = Path(path).absolute()
    try:
        directory.mkdir(parents=True)
        return str(directory)
    except FileExistsError:
        pass
    if not directory.is_dir():
        raise FileExistsError(f"path '{directory}' exists as a file")
    if if_exists == 'fail':
        raise FileExistsError(f"path '{directory}' already exists")
    if if_exists == 'overwrite':
        return str(directory)
    while True:
        candidate = pathutils.unique_path(directory)
        try:
            candidate.mkdir(parents=True)
            return str(candidate)
        except FileExistsError:
            # Another run created it first: try the next one
            continue


def product_extension(value: Any) -> str:
    """
    Return the extension of the file of a product of a value, by its
    type: FITS for arrays (data on a grid and spectra with world
    coordinates), ECSV for tables, and JSON for plain values (numbers,
    strings, lists and dicts).

    Parameters
    ----------
    value : Any
        The value.

    Returns
    -------
    str
        The extension (e.g. '.fits').

    Raises
    ------
    TypeError
        If the type is not of these.
    """
    if isinstance(value, (GridData, SpectraData, np.ndarray)):
        return '.fits'
    if isinstance(value, Table):
        return '.ecsv'
    if isinstance(value, _PLAIN):
        return '.json'
    raise TypeError(f"outputs of type {type(value).__name__} are unsupported")


def provenance_cards(task: str, kind: str) -> dict[str, str]:
    """
    Return the provenance cards of a product of a kind (e.g. 'model') of
    a task (e.g. 'fit'), as FITS files of products carry them: who wrote
    it, when (UTC), its version of gbkfit, the task and the kind.

    Parameters
    ----------
    task : str
        The task (e.g. 'fit').
    kind : str
        The kind of the product (e.g. 'model').

    Returns
    -------
    dict of str to str
        The cards.
    """
    # The FITS DATE is in UTC, without a time zone
    date = datetime.datetime.now(datetime.timezone.utc).strftime(
        '%Y-%m-%dT%H:%M:%S')
    return dict(
        ORIGIN='GBKFIT', DATE=date, GBKFVER=__version__,
        GBKFTASK=task, GBKFKIND=kind)


def write_fits(
        filename: str,
        value: GridData | SpectraData | np.ndarray,
        *,
        unit: gbkfit.units.AnyUnit | None = None,
        cards: Mapping[str, Any] | None = None,
        checksum: bool = False,
        overwrite: bool = False
) -> None:
    """
    Write a value of a product to a FITS file, as a run writes it: data
    on a grid or spectra of regions with their world coordinates, their
    unit and their beam (see write_data and write_spectra), or an array,
    in the unit given (see write_image).

    Parameters
    ----------
    filename : str
        The file.
    value : GridData or SpectraData or ndarray
        The value.
    unit : AnyUnit, optional
        The unit of an array.
    cards : Mapping, optional
        Header cards to add (e.g. those of provenance_cards).
    checksum : bool, optional
        Whether to write the checksums of the HDUs.
    overwrite : bool, optional
        Whether to overwrite the file.

    Raises
    ------
    TypeError
        If the value is of another type, or a unit is given for a value
        that carries its own.
    """
    if unit is not None and not isinstance(value, np.ndarray):
        raise TypeError(
            f"a unit is given only for an array; a {type(value).__name__} "
            f"carries its own, or has none")
    if isinstance(value, GridData):
        write_data(
            filename, value.data, value.coords, value.spectral_axis,
            unit=value.unit, beam=value.beam, cards=cards,
            checksum=checksum, overwrite=overwrite)
    elif isinstance(value, SpectraData):
        write_spectra(
            filename, value.data, value.coords, unit=value.unit,
            beam=value.beam, cards=cards, checksum=checksum,
            overwrite=overwrite)
    elif isinstance(value, np.ndarray):
        write_image(
            filename, value, unit=unit, cards=cards, checksum=checksum,
            overwrite=overwrite)
    else:
        raise TypeError(
            f"a {type(value).__name__} cannot be written as FITS")


def write_outputs(run: RunWriter, outputs: Iterable[Output]) -> None:
    """
    Write outputs as products of a run (see RunWriter.write).

    Parameters
    ----------
    run : RunWriter
        The writer of the run.
    outputs : Iterable of Output
        The outputs.
    """
    for output in outputs:
        run.write(
            output.path, output.kind, output.value, title=output.title,
            description=output.description, **output.ids)


def _check_path(path: str) -> str:
    """
    Return the path of a product in a run, normalised ('/'-separated).

    Raises
    ------
    ValueError
        If it is absolute, goes up ('..'), or is the manifest.
    """
    parts = PurePosixPath(path.replace(os.sep, '/')).parts
    if not parts or parts[0] == '/' or '..' in parts:
        raise ValueError(
            f"the path of a product must be relative to the run, without "
            f"'..'; it is {path!r}")
    path = '/'.join(p for p in parts if p != '.')
    if path == MANIFEST:
        raise ValueError(f"{MANIFEST} is the manifest of the run")
    return path


def _check_ids(path: str, ids: Mapping[str, Any]) -> None:
    """
    Check that the ids of a product (of its path) are strings, before it
    is written; raise TypeError if not.
    """
    if bad := {k: v for k, v in ids.items() if not isinstance(v, str)}:
        raise TypeError(f"{path}: ids are strings; these are not: {bad}")


def _strict(x: Any) -> Any:
    """Return JSON values with NaN and infinities as None."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, list):
        return [_strict(item) for item in x]
    if isinstance(x, dict):
        return {key: _strict(value) for key, value in x.items()}
    return x


def _now() -> str:
    """Return the time now (ISO 8601, UTC, in seconds)."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec='seconds')


def _age(time: str) -> float:
    """Return how long ago a time of _now was (s)."""
    now = datetime.datetime.now(datetime.timezone.utc)
    return (now - datetime.datetime.fromisoformat(time)).total_seconds()


def _is_here(process: Mapping[str, Any] | None) -> bool:
    """
    Return whether the process that writes a run, as its manifest has it
    (its machine and its id), is known to be of this machine, where it
    can be sent signals (None, of an older manifest, is not known).
    """
    # On Windows, os.kill ends the process, whatever the signal
    return (process is not None and os.name == 'posix'
            and process['machine'] == platform.node())


def _is_gone(process: Mapping[str, Any] | None) -> bool:
    """
    Return whether the process that writes a run, as its manifest has it
    (its machine and its id), is known to be gone: it was of this
    machine, and is not there. None (of an older manifest), or one of
    another machine, is not known.
    """
    if not _is_here(process):
        return False
    try:
        os.kill(process['id'], 0)
    except ProcessLookupError:
        return True
    except PermissionError:  # Of another user
        return False
    return False


def _unit_text(unit: gbkfit.units.AnyUnit | None) -> str | None:
    """
    Return a unit as the manifest of a run writes it (see Product).
    """
    return None if unit is None else gbkfit.units.format_unit(unit)
