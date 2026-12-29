"""
Views of the cubes of files of data of the workspace, to look at them: a
channel, the spectrum of a pixel, and their quick moment maps, by the
tools of the library (read_oriented, prep.signal_mask,
moments.moment_maps). A cube is read once for each reading of its
spectral axis (see Reading), in the orientation of the model, and kept
for the next views while it is used (see KeptCubes). Its spectral axis
is read as a dataset of it reads it, of what is given of it, in a unit
to read (km/s, GHz or micron): a cube of wavelengths is seen before it
is made one of velocities, with a rest. Cubes made here (e.g. a render
of a galaxy, see Views.put) are kept the same way, at paths of their own
('@render/1').
"""

import collections
import contextlib
import dataclasses
import os
import tempfile
import threading
import time
import warnings
from collections.abc import Iterable
from typing import Any, Literal

import astropy.units as u
import astropy.wcs
import numpy as np

import gbkfit.moments
import gbkfit.outputs
from gbkfit import prep
from gbkfit.analysis import PVDiagram, pv_diagram
from gbkfit.config import ConfigError, user_problems
from gbkfit.io import (
    SpectralReading,
    log_velocity_axis,
    read_oriented,
    spectral_points,
)

from .errors import Gone, Invalid, input_errors
from .workspace import Workspace


__all__ = [
    'MADE_PREFIX',
    'Cube',
    'CubeLine',
    'KeptCubes',
    'Profiles',
    'Reading',
    'Views',
    'channel_range',
    'is_signal_alone',
    'model_moments_of',
    'moments_of',
    'signal_of'
]


# The most bytes of the cubes kept of files, and of those made here
# (e.g. of 300 x 300 pixels and 100 channels, those of 11 results of
# fits)
_KEPT_BYTES = 2 ** 31

# The start of the paths of the cubes made here
MADE_PREFIX = '@render/'

# The units of the spectral axes shown, by the kind of their coordinates
# (the first four letters of their type)
_SPECTRAL_UNITS = dict(
    VELO='km/s',
    VRAD='km/s',
    VOPT='km/s',
    FELO='km/s',
    FREQ='GHz',
    WAVE='micron',
    AWAV='micron')

# The signal-to-noise ratio to which the mask of the moments grows from
# its seeds, as a fraction of that of the seeds, and the smallest region
# of the mask kept, as a fraction of the largest (see prep.signal_mask)
_GROW = 0.5
_REGIONS = 0.1

# The most of the voxels of the pixels and channels of data that a mask
# of their light leaves (e.g. that of SoFiA), as a fraction; one that
# leaves more (e.g. of bad pixels, or without outliers) is not one
# (see is_signal_alone)
_LIGHT_FRACTION = 0.5

# The values sampled for the range of the colours of a cube, and the
# percentiles of the range: from the median (of the noise, in a cube of
# lines; below it, the colour of the background), up to its brightest
_SAMPLES = 1_000_000
_PERCENTILES = (50, 99.9)


@dataclasses.dataclass(frozen=True)
class Reading:
    """
    How a cube of a file is read, as a dataset of it reads it
    (see read_oriented): its spectral axis where its header does not
    say (see SpectralReading), the unit of its values, which replaces
    that of its header (BUNIT; None: as its header says), and of an
    array of several images, which of them (see DataFile; None: the
    array is one).
    """
    spectral: SpectralReading = SpectralReading()
    unit: str | None = None
    plane: int | None = None


@dataclasses.dataclass(frozen=True)
class CubeLine:
    """
    One of the lines of a cube: its name, the channels about it, where
    its light is rather than that of the others, and their velocities as
    of its own rest (km/s).
    """
    name: str
    channels: slice
    velocities: np.ndarray


@dataclasses.dataclass(frozen=True)
class Cube:
    """
    A cube in the orientation of the model: its values (channels, ny,
    nx), the coordinates of its channels along its spectral axis and
    their unit (see _SPECTRAL_UNITS; None if its header does not give
    them), the range of its values for colours (percentiles of its
    finite values, see cube_range), the least and the greatest of its
    finite values (None if it has none; see cube_extent); and of a cube
    rendered of a galaxy, the size of its pixels (arcsec; None of a
    file); and of an array of an observation, the value the observation
    gives of it (e.g. GridData, with its world coordinates), to write it
    as the observation records it (see Views.fits; None if none), and
    the lines in it, if they are known.
    """
    values: np.ndarray
    spectral: np.ndarray | None
    unit: str | None
    range: tuple[float, float]
    extent: tuple[float, float] | None
    step: float | None = None
    record: Any = None
    lines: tuple[CubeLine, ...] = ()

    @classmethod
    def of(
            cls,
            values: np.ndarray,
            spectral: np.ndarray | None = None,
            unit: str | None = None,
            step: float | None = None,
            record: Any = None,
            lines: tuple[CubeLine, ...] = ()
    ) -> Cube:
        """
        Return the cube of values (with the coordinates of channels, of
        a galaxy rendered, the size of its pixels, and of an array of an
        observation, the value it gives of it and the lines in it).
        """
        return cls(
            values, spectral, unit, cube_range(values), cube_extent(values),
            step, record, lines)

    def velocities(self) -> np.ndarray | None:
        """Return the velocities of its channels (km/s), if they are."""
        return self.spectral if self.unit == 'km/s' else None


@dataclasses.dataclass(frozen=True)
class Profiles:
    """
    The global profiles of the data of an observation and of its model
    (see Views.profiles): in each channel, the sum of each over the
    pixels of the footprint of the signal of the data (npixels of them),
    and the error of the sum of the data (the root of the sum of the
    squares of their errors; None without errors); with the coordinates
    of the channels and their unit (see Cube).
    """
    data: np.ndarray
    model: np.ndarray
    error: np.ndarray | None
    npixels: int
    spectral: np.ndarray | None
    unit: str | None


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
                cube = _read(self._workspace.file(path), hdu, reading)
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
        of that sum, of the same kind (see _error_of_sum).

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
                _error_of_sum(channel, errors) for channel in pixels])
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


def _error_of_sum(errors: np.ndarray, kind: str) -> float:
    """
    Return the error of the sum of the pixels of a channel, of their
    errors of a kind (a power of their standard deviations), as
    independent ones: the root of the sum of the squares of the standard
    deviations. Those not known (NaN, or not above 0) are left out; NaN
    where none is.
    """
    power = dict(sigma=1, variance=2, inverse_variance=-2)[kind]
    known = errors[np.isfinite(errors) & (errors > 0)].astype(float)
    if known.size == 0:
        return np.nan
    return float(np.sum(known ** (2 / power)) ** (power / 2))


def signal_of(
        values: np.ndarray, snr: float, errors: np.ndarray | None = None
) -> np.ndarray:
    """
    Return the mask of the signal of a cube of values (True where kept):
    of values of its signal alone (see is_signal_alone), all of them;
    else the voxels grown from seeds of a signal-to-noise ratio
    (see prep.signal_mask), of their errors, if given, or else of the
    noise measured from them.
    """
    if is_signal_alone(values, errors):
        return np.isfinite(values)
    return prep.signal_mask(values, snr, _GROW * snr, _REGIONS, errors)


def is_signal_alone(
        values: np.ndarray, errors: np.ndarray | None = None
) -> bool:
    """
    Check whether a cube of values (NaN where left out) has its signal
    alone: its mask is that of its light, voxel by voxel (e.g. of
    SoFiA), as it leaves out most of the voxels of the pixels and
    channels that have any left; or, without errors, no value is
    negative, of which the noise would be measured (e.g. cut to the
    brightest, or a simulation without noise).
    """
    left = np.isfinite(values)
    if errors is None and not (values < 0).any():
        return True
    box = np.count_nonzero(left.any(axis=0)) \
        * np.count_nonzero(left.any(axis=(1, 2)))
    return bool(np.count_nonzero(left) < _LIGHT_FRACTION * box)


def moments_of(
        values: np.ndarray,
        velocities: np.ndarray,
        signal: np.ndarray | None,
        method: Literal['moments', 'gauss_hermite'] = 'moments'
) -> dict[str, np.ndarray]:
    """
    Return the moment maps of a cube of values at velocities (km/s), by
    name, of the voxels of a mask (None: of all of them): measured as
    moments, its flux, velocity, dispersion, skewness and kurtosis; or
    of a Gauss-Hermite series fitted to each spectrum (slower), its h3
    and h4 (see gbkfit.moments.moment_maps); NaN in the pixels with no
    voxel of the mask.
    """
    if signal is not None:
        # A voxel left out has no flux: a missing value (NaN) would mask
        # the moments of its whole spectrum
        values = np.where(signal, values, 0)
    maps = gbkfit.moments.moment_maps(
        values, velocities, orders=(0, 1, 2, 3, 4), method=method)
    result = dict(
        flux=maps.data['moment0'], velocity=maps.data['moment1'],
        dispersion=maps.data['moment2'], skewness=maps.skewness(),
        kurtosis=maps.kurtosis()) if method == 'moments' \
        else dict(h3=maps.data['h3'], h4=maps.data['h4'])
    if signal is None:
        return result
    blank = ~signal.any(axis=0)
    return {
        name: np.where(blank, np.nan, map_) for name, map_ in result.items()}


def model_moments_of(
        values: np.ndarray,
        velocities: np.ndarray,
        signal: np.ndarray,
        noise: np.ndarray,
        method: Literal['moments', 'gauss_hermite'] = 'moments'
) -> dict[str, np.ndarray]:
    """
    Return the moment maps of a cube of values of a model (see
    moments_of), to compare with those of its data: in the pixels where
    the data have signal, of its voxels (the mask signal), and of those
    where the model is brighter than the noise of the data (NaN where it
    is not known). In the mask of the data alone, the light of a wrong
    model would be cut to where that of the data is, and look like it.
    Where the model has less light than the noise of these voxels, its
    maps other than its flux are NaN: they would be those of the mask.
    """
    known = noise[np.isfinite(noise)]
    if known.size:
        # That of the voxels left out of the data is not known
        noise = np.where(np.isfinite(noise), noise, np.median(known))
    seen = signal.any(axis=0) & (signal | (values > noise))
    maps = moments_of(values, velocities, seen, method)
    light = np.sum(values, axis=0, where=seen)
    faint = light < np.sqrt(np.sum(np.square(noise), axis=0, where=seen))
    return {
        name: map_ if name == 'flux' else np.where(faint, np.nan, map_)
        for name, map_ in maps.items()}


def channel_range(
        nchannels: int, channels: tuple[int, int] | None
) -> slice:
    """
    Return the slice of a range of the channels of a cube (the first and
    the last, inclusive; None: of all of them).

    Raises
    ------
    Invalid
        If the cube has no such channels.
    """
    first, last = channels or (0, nchannels - 1)
    if not 0 <= first <= last < nchannels:
        raise Invalid(
            f"the cube has {nchannels} channels; not {first} to {last}")
    return slice(first, last + 1)


def _read(filename: str, hdu: int, reading: Reading) -> Cube:
    """
    Read a cube: an array of a FITS file, as read_oriented reads it, its
    spectral axis read so (see Reading), with the coordinates of its
    channels if its header gives them; a map (e.g. a moment map) is read
    as a cube of one channel, without them.

    Raises
    ------
    Invalid
        If the file cannot be read, or not so, or the array is neither a
        cube nor a map.
    """
    try:
        values, wcs = read_oriented(
            (filename, hdu) if reading.plane is None
            else (filename, hdu, reading.plane),
            spectral=reading.spectral, unit=reading.unit)
    except ValueError as e:
        # Of what the header says, or the reading: as the library says
        # it, e.g. "CUNIT3 'km s-1' not of AWAV"; each of several
        problems = user_problems(e) or []
        raise Invalid('; '.join(
            p.message.removeprefix(f"{filename}: ") for p in problems)
            or str(e)) from e
    except (OSError, IndexError, ConfigError) as e:
        raise Invalid(f"cannot read the array {hdu} of {filename}: {e}") \
            from e
    if values.ndim not in (2, 3):
        raise Invalid(
            f"the array {hdu} of {filename} is neither a cube nor a map: "
            f"its shape is {values.shape}")
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 2:
        return Cube.of(values[np.newaxis])
    spectral, unit = _spectral(filename, wcs, values.shape[0])
    return Cube.of(values, spectral, unit)


def _spectral(
        filename: str, wcs: astropy.wcs.WCS | None, nchannels: int
) -> tuple[np.ndarray | None, str | None]:
    """
    Return the coordinates of the channels of the cube of a file along
    its spectral axis, and their unit (see _SPECTRAL_UNITS), if its
    world coordinates give them: velocities, of logarithmic wavelengths
    with a rest, as a dataset takes them (see log_velocity_axis).
    """
    if wcs is None or wcs.wcs.spec < 0:
        return None, None
    with contextlib.suppress(ValueError):
        # Without a rest, wavelengths
        wcs = log_velocity_axis(filename, wcs)[0]
    unit = _SPECTRAL_UNITS.get(str(wcs.wcs.ctype[wcs.wcs.spec])[:4])
    if unit is None:
        return None, None
    points = spectral_points(wcs, nchannels)
    if points is None:
        return None, None
    try:
        return points.to(unit).value, unit
    except (ValueError, u.UnitsError):
        return None, None


def cube_range(values: np.ndarray) -> tuple[float, float]:
    """
    Return the range of the values of a cube for colours: percentiles of
    a sample of its finite values ((0, 1) if it has none).
    """
    sample = values.ravel()[::max(1, values.size // _SAMPLES)]
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        return 0.0, 1.0
    low, high = np.percentile(sample, _PERCENTILES)
    return float(low), float(high)


def cube_extent(values: np.ndarray) -> tuple[float, float] | None:
    """
    Return the least and the greatest of the finite values of a cube
    (None if it has none).
    """
    with warnings.catch_warnings():
        # Of no values: NaN
        warnings.simplefilter('ignore', RuntimeWarning)
        low, high = np.nanmin(values), np.nanmax(values)
    if not (np.isfinite(low) and np.isfinite(high)):
        # No values, or infinities among them: of the finite ones
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return None
        low, high = finite.min(), finite.max()
    return float(low), float(high)
