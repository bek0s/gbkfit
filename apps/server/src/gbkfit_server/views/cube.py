"""
A cube to look at (see Cube), and how it is read from a file of data
(see Reading): in the orientation of the model, its spectral axis as a
dataset of it reads it, of what is given of it, in a unit to read (km/s,
GHz or micron): a cube of wavelengths is seen before it is made one of
velocities, with a rest.
"""

import contextlib
import dataclasses
import warnings
from typing import Any

import astropy.units as u
import astropy.wcs
import numpy as np

from gbkfit.config import ConfigError, user_problems
from gbkfit.io import (
    SpectralReading,
    log_velocity_axis,
    read_oriented,
    spectral_points,
)
from gbkfit_server.errors import Invalid, refusal
from gbkfit_server.scene.lines import CubeLine


__all__ = [
    'Cube',
    'Reading',
    'cube_extent',
    'cube_range',
    'read_cube'
]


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


def read_cube(filename: str, hdu: int, reading: Reading) -> Cube:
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
        raise refusal(
            e, f"cannot read the array {hdu} of {filename}: {e}") from e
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
