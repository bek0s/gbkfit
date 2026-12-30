"""
What is measured of cubes to look at them, by the tools of the library
(prep.signal_mask, moments.moment_maps): their signal, their quick
moment maps, the sums of their pixels, and the range of their values.
"""

import warnings
from typing import Literal

import numpy as np

import gbkfit.moments
from gbkfit import prep
from gbkfit.io import ErrorKind
from gbkfit_server.errors import Invalid


__all__ = [
    'GROW',
    'MomentMethod',
    'channel_range',
    'cube_extent',
    'cube_range',
    'error_of_sum',
    'grown_signal',
    'is_signal_alone',
    'model_moments_of',
    'moments_of',
    'noise_of_spectra',
    'sum_of'
]


# The signal-to-noise ratio to which the mask of the moments grows from
# its seeds, as a fraction of that of the seeds, and the smallest region
# of the mask kept, as a fraction of the largest (see prep.signal_mask)
GROW = 0.5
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

# How moments are measured (see gbkfit.moments.moment_maps)
type MomentMethod = Literal['moments', 'gauss_hermite']


def sum_of(pixels: np.ndarray) -> np.ndarray:
    """
    Return the sum of the values of some pixels in each channel, NaN
    where none has a value.
    """
    # Channel by channel: a sum of all of a cube at once takes the
    # memory of another
    return np.array([
        np.nan if np.isnan(channel).all() else np.nansum(channel)
        for channel in pixels])


def error_of_sum(errors: np.ndarray, kind: ErrorKind) -> float:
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


def grown_signal(
        values: np.ndarray, snr: float, errors: np.ndarray | None = None
) -> np.ndarray:
    """
    Return the voxels of a cube that are grown from seeds of a
    signal-to-noise ratio (see prep.signal_mask), of their errors, if
    given, or else of the noise measured from them.
    """
    return prep.signal_mask(values, snr, GROW * snr, _REGIONS, errors)


def noise_of_spectra(values: np.ndarray, model: np.ndarray) -> np.ndarray:
    """
    Return the noise of each voxel of a cube, of which the model without
    noise is known. The noise of a spectrum is the root mean square of
    its differences from the model, the same in all channels.
    """
    difference = np.subtract(values, model, dtype=float)
    noise = np.sqrt(np.nanmean(np.square(difference), axis=0))
    return np.broadcast_to(noise, values.shape)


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
        signal: np.ndarray,
        method: MomentMethod = 'moments'
) -> dict[str, np.ndarray]:
    """
    Return the moment maps of a cube of values at velocities (km/s), by
    name, of the voxels of a mask that have a value: measured as
    moments, moment0 to moment2, skewness and excess_kurtosis; or of a
    Gauss-Hermite series fitted to each spectrum (slower), h3 and h4
    (see gbkfit.moments.moment_maps); NaN in the pixels with no such
    voxel.
    """
    signal = signal & np.isfinite(values)
    # A voxel left out has no flux: a missing value (NaN) would mask the
    # moments of its whole spectrum
    maps = gbkfit.moments.moment_maps(
        np.where(signal, values, 0), velocities, orders=(0, 1, 2, 3, 4),
        method=method)
    names, others = (('h3', 'h4'), {}) if method == 'gauss_hermite' else (
        ('moment0', 'moment1', 'moment2'),
        dict(skewness=maps.skewness(), excess_kurtosis=maps.kurtosis()))
    result = {name: maps.data[name] for name in names} | others
    blank = ~signal.any(axis=0)
    return {
        name: np.where(blank, np.nan, map_) for name, map_ in result.items()}


def model_moments_of(
        values: np.ndarray,
        velocities: np.ndarray,
        signal: np.ndarray,
        noise: np.ndarray,
        method: MomentMethod = 'moments'
) -> dict[str, np.ndarray]:
    """
    Return the moment maps of a cube of values of a model (see
    moments_of), to compare with those of its data: in the pixels where
    the data have signal, of its voxels (the mask signal), and of those
    where the model is brighter than the noise of the data (NaN where it
    is not known). In the mask of the data alone, the light of a wrong
    model would be cut to where that of the data is, and look like it.
    Where the model has less light than the noise of these voxels, its
    maps other than moment0 are NaN: they would be those of the mask.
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
        name: map_ if name == 'moment0' else np.where(faint, np.nan, map_)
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


def cube_range(values: np.ndarray) -> tuple[float, float] | None:
    """
    Return the range of the values of a cube for colours: percentiles of
    a sample of its finite values (None if it has none).
    """
    sample = values.ravel()[::max(1, values.size // _SAMPLES)]
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        return None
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
