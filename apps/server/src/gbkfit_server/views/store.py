"""
Views of the cubes of files of data of the workspace, to look at them: a
channel, the spectrum of a pixel, and their quick moment maps
(see measures). A cube is read once for each reading of its spectral
axis (see Reading), and kept for the next views while it is used (see
KeptCubes). Cubes made here (e.g. a render of a galaxy, see Views.put)
are kept the same way, at paths of their own ('@render/1').
"""

import collections
import os
import tempfile
import threading
import time
from collections.abc import Iterable
from typing import Any, Literal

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
    'MADE_PREFIX',
    'KeptCubes',
    'Views'
]


# The most bytes of the cubes kept of files, and of those made here
# (e.g. of 300 x 300 pixels and 100 channels, those of 11 results of
# fits)
_KEPT_BYTES = 2 ** 31

# The start of the paths of the cubes made here
MADE_PREFIX = '@render/'


class KeptCubes:
    """
    Cubes kept in memory, by their keys: the latest used, as many as fit
    in a number of bytes (at least the last one), until they are
    released (see release).

    Parameters
    ----------
    nbytes : int
        The most bytes of their values.
    """

    def __init__(self, nbytes: int):
        self._nbytes = nbytes
        # Each with when it was last used, in that order
        self._cubes: collections.OrderedDict[Any, tuple[Cube, float]] = \
            collections.OrderedDict()

    def __contains__(self, key: Any) -> bool:
        return key in self._cubes

    def get(self, key: Any) -> Cube | None:
        """Return a cube, now the latest used, or None if not kept."""
        if key not in self._cubes:
            return None
        cube, _ = self._cubes.pop(key)
        self._cubes[key] = cube, time.monotonic()
        return cube

    def put(self, key: Any, cube: Cube) -> list[Any]:
        """
        Keep a cube, and return the keys of those dropped for it, the
        ones not used for longest.
        """
        self._cubes[key] = cube, time.monotonic()
        total = sum(c.values.nbytes for c, _ in self._cubes.values())
        dropped = []
        while total > self._nbytes and len(self._cubes) > 1:
            old, (cube, _) = self._cubes.popitem(last=False)
            total -= cube.values.nbytes
            dropped.append(old)
        return dropped

    def release(self, unused: float) -> list[Any]:
        """
        Drop the cubes that were not used for a time (s), and return
        their keys.
        """
        before = time.monotonic() - unused
        dropped = [
            key for key, (_, used) in self._cubes.items() if used <= before]
        for key in dropped:
            del self._cubes[key]
        return dropped


class Views:
    """
    The views of the cubes of a workspace.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    """

    def __init__(self, workspace: Workspace):
        self._workspace = workspace
        # The cubes of files, and those made here, by their paths, and
        # how many were made
        self._files = KeptCubes(_KEPT_BYTES)
        self._made = KeptCubes(_KEPT_BYTES)
        self._count = 0
        # The moment maps of the cubes kept, by their signal-to-noise
        # ratios, methods, the cubes of their masks and of the errors of
        # these, their lines and channels; and the masks of their
        # signal, by their signal-to-noise ratios and errors
        self._moments: dict[
            tuple, dict[tuple, dict[str, np.ndarray]]] = {}
        self._masks: dict[tuple, dict[tuple, np.ndarray]] = {}
        self._lock = threading.Lock()
        # Held as a cube is read: one at a time, as the page asks for
        # several views of one at once, each of which would read it
        self._reading = threading.Lock()

    def release(self, unused: float) -> None:
        """
        Release the cubes that were not used for a time (s): those of
        files are read again as they are next used; of those made here,
        what asks for them makes them again (see cube).
        """
        with self._lock:
            files = self._files.release(unused)
            made = self._made.release(unused)
            self._forget([*files, *((path, 0, 0) for path in made)])

    def put(self, cube: Cube) -> str:
        """
        Keep a cube made here (not of a file) while it is used, and
        return its path, which the views take as that of a file (its
        array 0).
        """
        with self._lock:
            self._count += 1
            path = f'{MADE_PREFIX}{self._count}'
            self._forget(
                (old, 0, 0) for old in self._made.put(path, cube))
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
        if path.startswith(MADE_PREFIX):
            with self._lock:
                cube = self._made.get(path) if hdu == 0 else None
            if cube is None:
                raise Gone(
                    f"the cube is no longer in memory (room for "
                    f"{_KEPT_BYTES / 2 ** 30:.0f} GB) · try again")
            return cube
        key = self._key(path, hdu, reading)
        with self._lock:
            cube = self._files.get(key)
        if cube is not None:
            return cube
        with self._reading:
            # Read by another while this waited
            with self._lock:
                cube = self._files.get(key)
            if cube is None:
                cube = read_cube(self._workspace.file(path), hdu, reading)
                with self._lock:
                    self._forget(self._files.put(key, cube))
        return cube

    def _forget(self, keys: Iterable[tuple]) -> None:
        """
        Drop what is kept of cubes no longer kept (their moment maps and
        the masks of their signal), by their keys; with the lock held.
        """
        for key in keys:
            self._moments.pop(key, None)
            self._masks.pop(key, None)

    def _kept(self, key: tuple) -> bool:
        """
        Return whether a cube is kept, by its key (what is made of it
        can be kept with it); with the lock held.
        """
        return key in self._files or key[0] in self._made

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
        key = self._key(path, hdu, reading)
        with self._lock:
            if (snr, error) in self._masks.get(key, {}):
                return self._masks[key][snr, error]
        mask = signal_of(cube.values, snr, errors)
        with self._lock:
            if self._kept(key):
                self._masks.setdefault(key, {})[snr, error] = mask
        return mask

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
        cube = self.cube(path, hdu, reading)
        key = self._key(path, hdu, reading)
        kept = (snr, method, data, line, error, channels)
        with self._lock:
            if kept in self._moments.get(key, {}):
                return self._moments[key][kept]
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
            result = moments_of(values, velocities, None, method)
        elif data is None:
            signal = self.signal(path, hdu, snr, reading, error)
            result = moments_of(values, velocities, signal[part], method)
        else:
            signal = self.signal(data, 0, snr, reading, error)
            if signal.shape != cube.values.shape:
                raise Invalid(
                    f"the cube of the data, {data}, is of the shape "
                    f"{signal.shape}, not that of '{path}', "
                    f"{cube.values.shape}")
            noise = prep.noise_errors(self.cube(data, 0, reading).values) \
                if error is None else self.cube(error, 0).values
            result = model_moments_of(
                values, velocities, signal[part], noise[part], method)
        with self._lock:
            if self._kept(key):
                self._moments.setdefault(key, {})[kept] = result
        return result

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

    def _key(self, path: str, hdu: int, reading: Reading) -> tuple:
        """
        Return the key of a cube: its file and array, when the file
        changed (a file written again is read again), and how it is read
        (see Reading); of a cube made here, its path.
        """
        if path.startswith(MADE_PREFIX):
            return path, hdu, 0
        filename = self._workspace.file(path)
        return filename, hdu, os.stat(filename).st_mtime_ns, reading
