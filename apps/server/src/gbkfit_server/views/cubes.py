"""
The cubes from which views are cut (see cut), e.g. the cubes of a data
file or of a model. Each cube keeps the measurements that were made on
it.
"""

import concurrent.futures
import dataclasses
import hashlib
import threading
from collections.abc import Callable, Hashable, Iterator, Mapping
from typing import Annotated, Any, Literal, get_args

import numpy as np
from pydantic import Field

from gbkfit.io import ErrorKind
from gbkfit_server.errors import Invalid
from gbkfit_server.files.states import NO_FILES, FileStates
from gbkfit_server.model import Unit
from gbkfit_server.scene.axes import SpectralAxis
from gbkfit_server.scene.lines import CubeLine


__all__ = [
    'ARRAY_KINDS',
    'ArrayKind',
    'Cube',
    'Cubes',
    'Measures'
]


_Kind = Literal['data', 'error', 'model', 'mock', 'residual', 'wresidual']

ARRAY_KINDS: tuple[str, ...] = get_args(_Kind)

type ArrayKind = Annotated[
    _Kind, Field(description=(
        "`mock` is the model with the noise of the observation. `residual` "
        "is the data minus the model. `wresidual` is the residual divided "
        "by the errors of the data."))]


class Measures:
    """
    The measurements of a cube, e.g. the mask of its signal. Each is
    made once, even if several threads ask for it at the same time, and
    is then kept until it is forgotten (see forget). A cube that is sent
    to another process loses its measurements.

    Attributes
    ----------
    cube_id : object
        An object that identifies the cube. It is part of the names of
        measurements that are made on other cubes with this cube, e.g.
        with its mask.
    """

    def __init__(self) -> None:
        self.cube_id = object()
        # The oldest measurement comes first
        self._found: dict[Hashable, concurrent.futures.Future[Any]] = {}
        self._lock = threading.Lock()

    def __reduce__(self) -> tuple[type[Measures], tuple[()]]:
        return Measures, ()

    def get[T](self, what: Hashable, measure: Callable[[], T]) -> T:
        """
        Return a measurement of the cube, made once and then kept.

        Parameters
        ----------
        what : Hashable
            The name of the measurement.
        measure : Callable
            The function that makes the measurement.
        """
        with self._lock:
            found = self._found.get(what)
            is_new = found is None
            if found is None:
                found = self._found[what] = concurrent.futures.Future()
        if not is_new:
            return found.result()
        try:
            value = measure()
        except BaseException as e:
            with self._lock:
                self._found.pop(what, None)
            found.set_exception(e)
            raise
        found.set_result(value)
        return value

    def forget(self) -> bool:
        """
        Forget the oldest measurement. Return whether there was one.
        """
        with self._lock:
            for what, found in self._found.items():
                if found.done():
                    del self._found[what]
                    return True
        return False

    def nbytes(self) -> int:
        """Return the number of bytes of the measured arrays."""
        with self._lock:
            return sum(
                _nbytes(found.result()) for found in self._found.values()
                if found.done() and found.exception() is None)


def _nbytes(value: Any) -> int:
    """
    Return the number of bytes of an array, or of all arrays in a
    mapping. Return 0 for other values.
    """
    if isinstance(value, Mapping):
        return sum(map(_nbytes, value.values()))
    return value.nbytes if isinstance(value, np.ndarray) else 0


@dataclasses.dataclass(eq=False)
class Cube:
    """
    A cube, a map or another array from which views are cut. It has the
    orientation of the arrays of a model.

    Attributes
    ----------
    array : ndarray
        The values, with one to three axes. The last axis is x.
    unit : Unit
        The unit of the values.
    spectral_axis : SpectralAxis or None
        The coordinates of the channels. None if they are not known, or
        if there are no channels.
    error_kind : ErrorKind or None
        The kind of errors that the values are, e.g. variances. None if
        the values are not errors.
    correlation : ndarray or None
        For errors, the correlation of the noise of the pixels (see
        gbkfit.prep.sky_correlation). None if the noise is independent.
    record : Any
        The output of the library that has these values, for a FITS file
        (see gbkfit.outputs.write_fits). None if the values cannot be
        written as a file.
    has_regions : bool
        Whether the last axis of the array counts regions of the sky,
        and not pixels. The array then has the spectra of the regions
        (channels, regions), or a value for each region.
    measures : Measures
        The measurements of the cube.
    """
    array: np.ndarray
    unit: Unit = None
    spectral_axis: SpectralAxis | None = None
    error_kind: ErrorKind | None = None
    correlation: np.ndarray | None = None
    record: Any = None
    has_regions: bool = False
    measures: Measures = dataclasses.field(default_factory=Measures)

    @property
    def values(self) -> np.ndarray:
        """
        The values as a cube (channels, ny, nx). The spectra of regions
        become (channels, 1, regions).
        """
        if self._has_region_spectra:
            return self.array[:, np.newaxis]
        return self.array[(np.newaxis,) * (3 - self.array.ndim)]

    @property
    def planes(self) -> np.ndarray:
        """
        The values as planes to draw (planes, ny, nx): the channels of a
        cube, or one map. The spectra of regions are one plane
        (channels, regions).
        """
        return self.array[np.newaxis] if self._has_region_spectra \
            else self.values

    @property
    def _has_region_spectra(self) -> bool:
        """Whether the array has the spectra of regions."""
        return self.has_regions and self.array.ndim == 2


class Cubes:
    """
    The cubes of a model, a dataset or a data file. Each item has one
    cube for each of its kinds, e.g. data and errors.

    Parameters
    ----------
    of : str
        The model or the data, as they were asked for, in JSON.
    items : Mapping
        The cubes, by item and kind.
    files : FileStates, optional
        The files that the cubes were made from, as they were when they
        were read.
    pixel_scale : float, optional
        The size of the pixels, in arcsec. None if it is not known.
    lines : tuple of CubeLine, optional
        The lines in the cubes. Empty if they are not known.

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

    @property
    def revision(self) -> str:
        """
        A text that is the same as long as the cubes are asked for in
        the same way and no file has changed.
        """
        return hashlib.blake2b(
            repr((self.of, self.files.states)).encode(),
            digest_size=10).hexdigest()

    def item_name(self, asked: str | None) -> str:
        """
        Return the name of an item, after a check that there is such an
        item.

        Parameters
        ----------
        asked : str or None
            The name in the request. None for the first item.

        Raises
        ------
        Invalid
            If there is no item with this name, or no item at all.
        """
        if not self.items:
            raise Invalid("nothing to see in pixels or channels")
        name = next(iter(self.items)) if asked is None else asked
        if name not in self.items:
            raise Invalid(f"no item '{name}', only {', '.join(self.items)}")
        return name

    def forget_measure(self) -> bool:
        """
        Forget a measurement of one of the cubes. Return whether there
        was one.
        """
        return any(cube.measures.forget() for cube in self._all())

    def nbytes(self) -> int:
        """
        Return the number of bytes of the cubes and their measurements.
        """
        return sum(
            cube.array.nbytes + cube.measures.nbytes()
            for cube in self._all())

    def _all(self) -> Iterator[Cube]:
        """Yield the cubes of all items and kinds."""
        for kinds in self.items.values():
            yield from kinds.values()
