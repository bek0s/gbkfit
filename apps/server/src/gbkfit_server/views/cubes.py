"""
What views are cut from (see cut): the cubes of one thing, e.g. of a
file of data or of a model evaluated, with what was measured of them.
"""

import concurrent.futures
import dataclasses
import hashlib
import threading
from collections.abc import Callable, Hashable, Mapping
from typing import Any, Literal, cast

import numpy as np

from gbkfit.io import ErrorKind
from gbkfit_server.errors import Invalid
from gbkfit_server.model import Unit
from gbkfit_server.scene.axes import SpectralAxis
from gbkfit_server.scene.lines import CubeLine
from gbkfit_server.workspace.file_states import NO_FILES, FileStates


__all__ = [
    'ArrayKind',
    'Cube',
    'Cubes'
]


type ArrayKind = Literal[
    'data', 'error', 'model', 'mock', 'residual', 'wresidual']


@dataclasses.dataclass(eq=False)
class Cube:
    """
    An array to look at, in the orientation of the model.

    Attributes
    ----------
    array : ndarray
        Its values, the last axis along x: a cube, or of fewer axes
        (e.g. a map).
    unit : Unit
        That of its values.
    spectral_axis : SpectralAxis or None
        The coordinates of its channels, if they are known.
    error_kind : ErrorKind or None
        What its values are as errors, if they are.
    record : Any
        The value of the library that it is of, which can be written as
        a file, if there is one (see gbkfit.outputs.write_fits).
    """
    array: np.ndarray
    unit: Unit = None
    spectral_axis: SpectralAxis | None = None
    error_kind: ErrorKind | None = None
    record: Any = None

    @property
    def values(self) -> np.ndarray:
        """Its values as a cube (channels, ny, nx)."""
        return self.array[(np.newaxis,) * (3 - self.array.ndim)]


# What is measured of cubes: a mask, or maps by name
type Measure = np.ndarray | Mapping[str, np.ndarray]


class Cubes:
    """
    The cubes of one thing: of each of its items, one of each kind that
    it has.

    Parameters
    ----------
    of : str
        What they are of, as it was asked for.
    items : Mapping
        The cubes, by their items and kinds.
    files : FileStates, optional
        The files that they were made of, as they were then.
    pixel_scale : float, optional
        The size of their pixels, if it is known (arcsec).
    lines : tuple of CubeLine, optional
        The lines in them, if they are known.

    Attributes
    ----------
    of : str
    items : Mapping
    files : FileStates
    pixel_scale : float or None
    lines : tuple of CubeLine
    """

    def __init__(
            self,
            of: str,
            items: Mapping[str, Mapping[ArrayKind, Cube]],
            files: FileStates = NO_FILES,
            pixel_scale: float | None = None,
            lines: tuple[CubeLine, ...] = ()
    ):
        self.of = of
        self.items = items
        self.files = files
        self.pixel_scale = pixel_scale
        self.lines = lines
        # The first measured first
        self._measures: dict[
            Hashable, concurrent.futures.Future[Measure]] = {}
        # Views are cut in threads
        self._lock = threading.Lock()

    @property
    def source(self) -> str:
        """
        A word that changes with what they are of and with its files.
        """
        return hashlib.blake2b(
            repr((self.of, self.files.states)).encode(),
            digest_size=10).hexdigest()

    def item_name(self, asked: str | None) -> str:
        """
        Return the name of an item that is asked for, the first by
        default.

        Raises
        ------
        Invalid
            If there is no such item, or none at all.
        """
        if not self.items:
            raise Invalid("nothing to see in pixels or channels")
        name = next(iter(self.items)) if asked is None else asked
        if name not in self.items:
            raise Invalid(f"no item '{name}', only {', '.join(self.items)}")
        return name

    def measured[M: Measure](
            self, what: Hashable, measure: Callable[[], M]) -> M:
        """
        Return what is measured of the cubes, which is measured once, as
        long as it is kept (see forget_measure).

        Parameters
        ----------
        what : Hashable
            What it is.
        measure : Callable
            What measures it.
        """
        with self._lock:
            measured = self._measures.get(what)
            is_new = measured is None
            if measured is None:
                measured = self._measures[what] = concurrent.futures.Future()
        if not is_new:
            return cast(M, measured.result())
        try:
            value = measure()
        except BaseException as e:
            with self._lock:
                self._measures.pop(what, None)
            measured.set_exception(e)
            raise
        measured.set_result(value)
        return value

    def forget_measure(self) -> bool:
        """
        Forget what was measured first, and return whether there was
        anything to forget.
        """
        with self._lock:
            for what, measured in self._measures.items():
                if measured.done():
                    del self._measures[what]
                    return True
        return False

    def nbytes(self) -> int:
        """
        Return the bytes that they take, with what was measured of them.
        """
        with self._lock:
            measures = [
                measured.result() for measured in self._measures.values()
                if measured.done() and measured.exception() is None]
        return sum(
            cube.array.nbytes
            for kinds in self.items.values() for cube in kinds.values()
        ) + sum(map(_nbytes, measures))


def _nbytes(measure: Measure) -> int:
    """Return the bytes of what was measured."""
    if isinstance(measure, np.ndarray):
        return measure.nbytes
    return sum(array.nbytes for array in measure.values())
