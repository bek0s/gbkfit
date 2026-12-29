"""
Views of the cubes of files of data of the workspace, to look at them: a
channel, the spectrum of a pixel, and their quick moment maps
(see measures). A cube is read once for each reading of its spectral
axis (see Reading), and kept for the next views while it is used (see
CubeStore). Cubes made here (e.g. a render of a galaxy, see Views.put)
are kept the same way, at paths of their own ('@render/1').
"""

import dataclasses
import itertools
import os
import tempfile
import threading
import time
from collections.abc import Callable, Hashable
from typing import Literal, cast

import numpy as np

import gbkfit.outputs
from gbkfit import prep
from gbkfit.analysis import PVDiagram, pv_diagram
from gbkfit_server.errors import Gone, Invalid, input_errors
from gbkfit_server.workspace.workspace import Workspace

from .cube import Cube, Reading, read_cube
from .measures import (
    Profiles,
    channel_range,
    error_of_sum,
    model_moments_of,
    moments_of,
    signal_of,
)


__all__ = [
    'CubeStore',
    'Views'
]


# What is measured of a cube: a mask, or maps by name
type Measure = np.ndarray | dict[str, np.ndarray]


# The start of the paths of the cubes made here
_MADE = '@render/'


@dataclasses.dataclass
class _Kept:
    """
    A cube kept, what was measured of it, by what it is, the latest
    last, and when it was last used.
    """
    cube: Cube
    used: float
    measures: dict[Hashable, Measure] = dataclasses.field(
        default_factory=dict)

    def nbytes(self) -> int:
        """Return the bytes of all of it."""
        return self.cube.values.nbytes + sum(
            map(_nbytes, self.measures.values()))


class CubeStore:
    """
    Cubes kept in memory, by their keys, with what is measured of them
    (e.g. masks and moment maps): the latest used, as many as fit in a
    number of bytes, all told, until they are released (see release).
    The one used longest ago loses what was measured of it first, then
    it goes; the last one stays, whatever its size.

    Parameters
    ----------
    nbytes : int
        The most bytes.

    Attributes
    ----------
    nbytes : int
    """

    def __init__(self, nbytes: int):
        self.nbytes = nbytes
        # In the order they were last used
        self._cubes: dict[Hashable, _Kept] = {}
        # The views ask from threads
        self._lock = threading.Lock()

    def get(self, key: Hashable) -> Cube | None:
        """Return a cube, now the latest used, or None if not kept."""
        with self._lock:
            kept = self._use(key)
        return None if kept is None else kept.cube

    def put(self, key: Hashable, cube: Cube) -> None:
        """Keep a cube."""
        with self._lock:
            self._cubes[key] = _Kept(cube, time.monotonic())
            self._trim()

    def measured[M: Measure](
            self, key: Hashable, what: Hashable, measure: Callable[[], M]
    ) -> M:
        """
        Return what is measured of a cube, by its key: measured once, as
        long as it is kept.
        """
        with self._lock:
            kept = self._use(key)
            if kept is not None and what in kept.measures:
                found = kept.measures[what] = kept.measures.pop(what)
                return cast(M, found)
        value = measure()
        with self._lock:
            if key in self._cubes:
                self._cubes[key].measures[what] = value
                self._trim()
        return value

    def release(self, unused: float) -> None:
        """Drop the cubes that were not used for a time (s)."""
        before = time.monotonic() - unused
        with self._lock:
            self._cubes = {
                key: kept for key, kept in self._cubes.items()
                if kept.used > before}

    def _use(self, key: Hashable) -> _Kept | None:
        """Return a cube, now the latest used; with the lock held."""
        kept = self._cubes.pop(key, None)
        if kept is not None:
            kept.used = time.monotonic()
            self._cubes[key] = kept
        return kept

    def _trim(self) -> None:
        """
        Drop what was used longest ago until the rest fits; with the
        lock held.
        """
        total = sum(kept.nbytes() for kept in self._cubes.values())
        while total > self.nbytes:
            key, oldest = next(iter(self._cubes.items()))
            if oldest.measures:
                first = next(iter(oldest.measures))
                total -= _nbytes(oldest.measures.pop(first))
            elif len(self._cubes) > 1:
                total -= self._cubes.pop(key).nbytes()
            else:
                return


def _nbytes(measure: Measure) -> int:
    """Return the bytes of what was measured of a cube."""
    if isinstance(measure, np.ndarray):
        return measure.nbytes
    return sum(array.nbytes for array in measure.values())


class Views:
    """
    The views of the cubes of a workspace.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    nbytes : int
        The most bytes of the cubes kept, with what is measured of them.
    """

    def __init__(self, workspace: Workspace, nbytes: int):
        self._workspace = workspace
        self._store = CubeStore(nbytes)
        # The numbers of the cubes made here
        self._numbers = itertools.count(1)
        # Held as a cube is read: one at a time, as the page asks for
        # several views of one at once, each of which would read it
        self._reading = threading.Lock()

    def release(self, unused: float) -> None:
        """
        Release the cubes that were not used for a time (s): those of
        files are read again as they are next used; of those made here,
        what asks for them makes them again (see cube).
        """
        self._store.release(unused)

    def put(self, cube: Cube) -> str:
        """
        Keep a cube made here (not of a file) while it is used, and
        return its path, which the views take as that of a file (its
        array 0).
        """
        path = f'{_MADE}{next(self._numbers)}'
        self._store.put(self._key(path, 0), cube)
        return path

    def cube(self, path: str, hdu: int, reading: Reading = Reading()) -> Cube:
        """
        Return a cube: an array of a file of data of the workspace, its
        spectral axis read so (see Reading; of a cube made here, as it
        was made).

        Raises
        ------
        NotFound
            If the file does not exist.
        Gone
            If a cube made here is no longer kept: it was not used for a
            while, or others took its place.
        Invalid
            If the array cannot be read so or is not a cube.
        """
        key = self._key(path, hdu, reading)
        cube = self._store.get(key)
        if cube is not None:
            return cube
        if path.startswith(_MADE):
            raise Gone(
                f"the cube is no longer in memory (room for "
                f"{self._store.nbytes / 2 ** 30:.0f} GB) · try again")
        with self._reading:
            # Read by another while this waited
            cube = self._store.get(key)
            if cube is None:
                cube = read_cube(self._workspace.file(path), hdu, reading)
                self._store.put(key, cube)
        return cube

    def channel(
            self, path: str, hdu: int, channel: int,
            reading: Reading = Reading()
    ) -> np.ndarray:
        """
        Return a channel of a cube (ny, nx), of its channels as read so
        (see cube).

        Raises
        ------
        Invalid
            If the cube has no such channel (or as cube).
        """
        values = self.cube(path, hdu, reading).values
        if not 0 <= channel < values.shape[0]:
            raise Invalid(
                f"the cube has {values.shape[0]} channels; not {channel}")
        return values[channel]

    def spectrum(
            self, path: str, hdu: int, x: int | None = None,
            y: int | None = None,
            region: tuple[int, int, int, int] | None = None,
            reading: Reading = Reading(), errors: str | None = None
    ) -> np.ndarray:
        """
        Return the spectrum of a pixel (x, y) of a cube (its channels,
        as read so, see cube), or, without one, its total spectrum: the
        sum of the values of its pixels in each channel (NaN left out;
        NaN where all are), of all its pixels or of those of a region
        (x0, x1, y0, y1, inclusive); of a cube of errors of a kind
        (errors: 'sigma', 'variance' or 'inverse_variance'), the error
        of that sum, of the same kind (see error_of_sum).

        Raises
        ------
        Invalid
            If the pixel or the region is not in the cube (or as cube).
        """
        values = self.cube(path, hdu, reading).values
        _, ny, nx = values.shape
        if x is not None or y is not None:
            if x is None or y is None or not (0 <= x < nx and 0 <= y < ny):
                raise Invalid(
                    f"the cube has {nx} x {ny} pixels; not ({x}, {y})")
            return values[:, y, x]
        x0, x1, y0, y1 = (0, nx - 1, 0, ny - 1) if region is None else region
        if not (0 <= x0 <= x1 < nx and 0 <= y0 <= y1 < ny):
            raise Invalid(
                f"the cube has {nx} x {ny} pixels; not the region "
                f"({x0}-{x1}, {y0}-{y1})")
        pixels = values[:, y0:y1 + 1, x0:x1 + 1]
        # Channel by channel: a sum of all of a cube at once takes the
        # memory of another
        if errors is not None:
            return np.array([
                error_of_sum(channel, errors) for channel in pixels])
        return np.array([
            np.nan if np.isnan(channel).all() else np.nansum(channel)
            for channel in pixels])

    def pv(
            self, path: str, hdu: int, pa: float,
            centre: tuple[float, float] | None = None, width: int = 1,
            reading: Reading = Reading()
    ) -> PVDiagram:
        """
        Return the position-velocity diagram of a cube along a slit
        (see gbkfit.analysis.pv_diagram), on its pixels: through the
        centre (x, y; by default that of the cube) at the position angle
        pa (degrees, as the posa of the models), of the width (pixels),
        every pixel. Its positions are in pixels from the centre, and
        its velocities the coordinates of the channels, as read so
        (see cube; or their indices without them).

        Raises
        ------
        Invalid
            If the width is less than 1 (or as cube).
        """
        cube = self.cube(path, hdu, reading)
        nchannels, ny, nx = cube.values.shape
        if centre is None:
            centre = ((nx - 1) / 2, (ny - 1) / 2)
        spectral = np.arange(nchannels, dtype=float) \
            if cube.spectral is None else cube.spectral
        with input_errors(str):
            return pv_diagram(cube.values, spectral, centre, pa, width)

    def signal(
            self, path: str, hdu: int, snr: float,
            reading: Reading = Reading(), error: str | None = None
    ) -> np.ndarray:
        """
        Return the mask of the signal of a cube (True where kept;
        see signal_of), of its channels as read so (see cube), of the
        errors of the cube at the path error, if given (its array 0).

        Raises
        ------
        Invalid
            If the cube of the errors is not of its shape (or as cube).
        """
        cube = self.cube(path, hdu, reading)
        errors = None if error is None else self.cube(error, 0).values
        if errors is not None and errors.shape != cube.values.shape:
            raise Invalid(
                f"the cube of the errors, {error}, is of the shape "
                f"{errors.shape}, not that of '{path}', "
                f"{cube.values.shape}")
        return self._store.measured(
            self._key(path, hdu, reading), ('signal', snr, error),
            lambda: signal_of(cube.values, snr, errors))

    def moments(
            self, path: str, hdu: int, snr: float,
            method: Literal['moments', 'gauss_hermite'] = 'moments',
            reading: Reading = Reading(), data: str | None = None,
            line: str | None = None, error: str | None = None,
            channels: tuple[int, int] | None = None
    ) -> dict[str, np.ndarray]:
        """
        Return the quick moment maps of a cube, by name (see
        moments_of), of the voxels of the mask of its signal of a
        signal-to-noise ratio (see signal; 0: of all of them); or, of
        the model of data (the cube of its shape at the path data, its
        array 0, as read so), measured as they are (see
        model_moments_of); of the errors of the cube at the path error,
        if given; of its channels as read so (see cube: those of
        wavelengths or frequencies are velocities of the rest given): of
        all of them, of a range (the first and the last, inclusive), or
        of those of one of its lines (see CubeLine), by its name, if
        given.

        Raises
        ------
        Invalid
            If its channels are not of velocities, as read so, or the
            cube of the data is not of its shape, or it has no such line
            or channels (or as cube).
        """
        return self._store.measured(
            self._key(path, hdu, reading),
            ('moments', snr, method, data, line, error, channels),
            lambda: self._moments(
                path, hdu, snr, method, reading, data, line, error,
                channels))

    def _moments(
            self, path: str, hdu: int, snr: float,
            method: Literal['moments', 'gauss_hermite'], reading: Reading,
            data: str | None, line: str | None, error: str | None,
            channels: tuple[int, int] | None
    ) -> dict[str, np.ndarray]:
        """Measure the moment maps of a cube (see moments)."""
        cube = self.cube(path, hdu, reading)
        velocities = cube.velocities()
        if velocities is None:
            raise Invalid(
                f"the channels of '{path}' are not of velocities: its "
                f"moments need them (of wavelengths or frequencies, the "
                f"rest of a line)")
        part = channel_range(cube.values.shape[0], channels)
        velocities = velocities[part]
        if line is not None:
            about = next((x for x in cube.lines if x.name == line), None)
            if about is None:
                raise Invalid(f"the cube '{path}' has no line {line}")
            part, velocities = about.channels, about.velocities
        values = cube.values[part]
        if snr == 0:
            return moments_of(
                values, velocities, np.ones(values.shape, bool), method)
        if data is None:
            signal = self.signal(path, hdu, snr, reading, error)
            return moments_of(values, velocities, signal[part], method)
        signal = self.signal(data, 0, snr, reading, error)
        if signal.shape != cube.values.shape:
            raise Invalid(
                f"the cube of the data, {data}, is of the shape "
                f"{signal.shape}, not that of '{path}', "
                f"{cube.values.shape}")
        noise = prep.noise_errors(self.cube(data, 0, reading).values) \
            if error is None else self.cube(error, 0).values
        return model_moments_of(
            values, velocities, signal[part], noise[part], method)

    def profiles(
            self, data: str, model: str, error: str | None, snr: float
    ) -> Profiles:
        """
        Return the global profiles of the data of an observation and its
        model, and the error of that of the data, if given
        (see Profiles): cubes of one shape, each at its path (its array
        0), over the footprint of the signal of the data (the pixels of
        its mask of that signal-to-noise ratio in any channel,
        see signal), the values that are not missing (NaN) of each.

        Raises
        ------
        Invalid
            If the cubes are not of one shape (or as cube).
        """
        cubes = [self.cube(path, 0) for path in (data, model, error) if path]
        if len({c.values.shape for c in cubes}) != 1:
            raise Invalid(
                f"the cubes are not of one shape: "
                f"{[c.values.shape for c in cubes]}")
        footprint = self.signal(data, 0, snr, error=error).any(axis=0)
        sums = [
            np.nansum(c.values[:, footprint], axis=1)
            for c in cubes[:2]]
        errors = None if len(cubes) < 3 else np.sqrt(np.nansum(
            np.square(cubes[2].values[:, footprint], dtype=np.float64),
            axis=1))
        return Profiles(
            sums[0], sums[1], errors, int(np.count_nonzero(footprint)),
            cubes[0].spectral, cubes[0].unit)

    def fits(self, path: str, kind: str) -> bytes:
        """
        Return a cube made here of an array of an observation (e.g. the
        model of a setup observed) as a FITS file, as the observation
        records it, with its world coordinates (see gbkfit.outputs.
        write_fits), the provenance of a product of a kind
        (e.g. 'model').

        Raises
        ------
        Invalid
            If the cube is not of an array of an observation (or as
            cube).
        """
        cube = self.cube(path, 0)
        if cube.record is None:
            raise Invalid(
                f"the cube {path} is not of an observation: it has no world "
                f"coordinates to write")
        with tempfile.TemporaryDirectory() as directory:
            filename = os.path.join(directory, 'cube.fits')
            gbkfit.outputs.write_fits(
                filename, cube.record,
                cards=gbkfit.outputs.provenance_cards('view', kind))
            with open(filename, 'rb') as file:
                return file.read()

    def _key(
            self, path: str, hdu: int, reading: Reading = Reading()
    ) -> Hashable:
        """
        Return the key of a cube: its file and array, when the file
        changed (a file written again is read again), and how it is read
        (see Reading); of a cube made here, its path.
        """
        if path.startswith(_MADE):
            return path, hdu
        filename = self._workspace.file(path)
        return filename, hdu, os.stat(filename).st_mtime_ns, reading
