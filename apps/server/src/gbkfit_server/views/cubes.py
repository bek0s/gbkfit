"""
What views are cut from (see cut): the cubes of one thing, e.g. of a
file of data or of a model evaluated, each with what was measured of it.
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
    What was measured of a cube (e.g. the mask of its signal), each once
    as long as it is kept (see forget), also by several threads. They
    stay in their process: a cube that is sent to another has none.

    Attributes
    ----------
    cube_id : object
        What tells the cube from any other, for what is measured of
        another with it (e.g. by its mask).
    """

    def __init__(self) -> None:
        self.cube_id = object()
        # The first measured first
        self._found: dict[Hashable, concurrent.futures.Future[Any]] = {}
        self._lock = threading.Lock()

    def __reduce__(self) -> tuple[type[Measures], tuple[()]]:
        return Measures, ()

    def get[T](self, what: Hashable, measure: Callable[[], T]) -> T:
        """
        Return what is measured of the cube.

        Parameters
        ----------
        what : Hashable
            What it is.
        measure : Callable
            What measures it.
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
        Forget what was measured first, and return whether there was
        anything to forget.
        """
        with self._lock:
            for what, found in self._found.items():
                if found.done():
                    del self._found[what]
                    return True
        return False

    def nbytes(self) -> int:
        """Return the bytes of the arrays that were measured."""
        with self._lock:
            return sum(
                _nbytes(found.result()) for found in self._found.values()
                if found.done() and found.exception() is None)


def _nbytes(value: Any) -> int:
    """Return the bytes of an array, or of several by name."""
    if isinstance(value, Mapping):
        return sum(map(_nbytes, value.values()))
    return value.nbytes if isinstance(value, np.ndarray) else 0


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
    cards : Mapping
        Those of its beam in that file, if it has one.
    has_regions : bool
        Whether the last axis of the array counts regions of the sky,
        not pixels: the array has the spectra of regions (channels,
        regions), or a value for each region.
    measures : Measures
        What was measured of it.
    """
    array: np.ndarray
    unit: Unit = None
    spectral_axis: SpectralAxis | None = None
    error_kind: ErrorKind | None = None
    record: Any = None
    cards: Mapping[str, float] = dataclasses.field(default_factory=dict)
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

    @property
    def revision(self) -> str:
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

    def forget_measure(self) -> bool:
        """
        Forget something that was measured of them, and return whether
        there was anything to forget.
        """
        return any(cube.measures.forget() for cube in self._all())

    def nbytes(self) -> int:
        """
        Return the bytes that they take, with what was measured of them.
        """
        return sum(
            cube.array.nbytes + cube.measures.nbytes()
            for cube in self._all())

    def _all(self) -> Iterator[Cube]:
        """Yield every cube."""
        for kinds in self.items.values():
            yield from kinds.values()
