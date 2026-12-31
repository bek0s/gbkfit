"""
The measurements that views need: the signal of a cube, quick moment
maps, sums of pixels, and ranges of values. The signal and the moments
are measured with the library (see gbkfit.prep.signal_mask and
gbkfit.moments.moment_maps).
"""

import warnings
from typing import Literal

import numpy as np

import gbkfit.moments
from gbkfit import prep
from gbkfit.dataset import Dataset, DatasetGrid
from gbkfit.io import ErrorKind
from gbkfit_server.errors import Invalid


__all__ = [
    'GROW',
    'MomentMethod',
    'channel_range',
    'correlation_of',
    'cube_extent',
    'cube_range',
    'errors_of_sums',
    'grown_signal',
    'is_signal_alone',
    'model_moments_of',
    'moments_of',
    'noise_of_spectra',
    'sum_of'
]


# For the mask of the signal (see prep.signal_mask). GROW is the lowest
# signal-to-noise ratio in the mask, as a fraction of the ratio of the
# seeds. _REGIONS is the size of the smallest region that is kept, as a
# fraction of the size of the largest region.
GROW = 0.5
_REGIONS = 0.1

# For is_signal_alone. If data were cut to their light, e.g. with a mask
# from SoFiA, fewer than this fraction of the voxels have a value. Other
# masks, e.g. of bad pixels or of outliers, leave more voxels.
_LIGHT_FRACTION = 0.5

# For the range of the colours of a cube: about how many values are
# sampled, and the percentiles at the ends of the range. The lower end
# is the median. In a cube of lines this is the middle of the noise, so
# all values below it have the colour of the background.
_SAMPLES = 1_000_000
_PERCENTILES = (50, 99.9)

# The method that measures moments (see gbkfit.moments.moment_maps)
type MomentMethod = Literal['moments', 'gauss_hermite']


def sum_of(pixels: np.ndarray) -> np.ndarray:
    """
    Return the sum of the pixels in each channel. The sum is NaN for a
    channel without values.
    """
    # Each channel is summed on its own, because numpy needs the memory
    # of a second cube to sum all channels at once
    return np.array([
        np.nan if np.isnan(channel).all() else np.nansum(channel)
        for channel in pixels])


def correlation_of(dataset: Dataset, item: str) -> np.ndarray | None:
    """
    Return the correlation of the noise of the pixels of an item of a
    dataset (see Cube). Return None if the noise is independent, or if
    the dataset has no pixels on the sky.
    """
    if not isinstance(dataset, DatasetGrid) or not dataset.sky_pixels:
        return None
    data = dataset[item]
    return prep.sky_correlation(
        dataset.grid().coords, data.beam(), data.spatial_correlation())


def errors_of_sums(
        errors: np.ndarray, kind: ErrorKind,
        correlation: np.ndarray | None = None,
        footprint: np.ndarray | None = None
) -> np.ndarray:
    """
    Return the error of the sum of the pixels in each channel (see
    gbkfit.prep.errors_of_sums).

    Parameters
    ----------
    errors : ndarray
        The errors of the pixels, of the shape (channels, ny, nx).
        Errors that are NaN, 0 or negative are left out.
    kind : ErrorKind
        The kind of the errors, e.g. variances.
    correlation : ndarray, optional
        The correlation of the noise of the pixels (see Cube).
    footprint : ndarray, optional
        The pixels that are summed, of the shape (ny, nx). By default,
        all.

    Returns
    -------
    ndarray
        The errors of the sums, of the same kind. NaN for a channel in
        which no pixel has a valid error.
    """
    if kind == 'sigma':
        return prep.errors_of_sums(errors, correlation, footprint)
    power = dict(variance=0.5, inverse_variance=-0.5)[kind]
    with np.errstate(divide='ignore', invalid='ignore'):
        sigmas = errors.astype(float) ** power
    return prep.errors_of_sums(
        sigmas, correlation, footprint) ** (1 / power)


def grown_signal(
        values: np.ndarray, snr: float, errors: np.ndarray | None = None
) -> np.ndarray:
    """
    Return the mask of the signal of a cube. The mask grows from seeds
    of a high signal-to-noise ratio (see prep.signal_mask).

    Parameters
    ----------
    values : ndarray
        The values of the cube.
    snr : float
        The signal-to-noise ratio of the seeds.
    errors : ndarray, optional
        The errors of the values. By default, the noise is measured from
        the values.
    """
    return prep.signal_mask(values, snr, GROW * snr, _REGIONS, errors)


def noise_of_spectra(values: np.ndarray, model: np.ndarray) -> np.ndarray:
    """
    Return the noise of each voxel of a cube, measured with a model that
    has no noise. The noise of a spectrum is the root mean square of the
    differences between the spectrum and the model, and is the same in
    all channels.
    """
    difference = np.subtract(values, model, dtype=float)
    noise = np.sqrt(np.nanmean(np.square(difference), axis=0))
    return np.broadcast_to(noise, values.shape)


def is_signal_alone(
        values: np.ndarray, errors: np.ndarray | None = None
) -> bool:
    """
    Return whether a cube has nothing but signal, so that its signal
    needs no search. There are two such cases:

    - Most voxels are NaN because the cube was cut to its light, e.g.
      with a mask from SoFiA. Only the pixels and the channels that have
      any value count here (see _LIGHT_FRACTION).
    - The cube has no negative value, e.g. because it is a simulation
      without noise. The noise cannot be measured then. This case only
      matters if there are no errors.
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
    Return the moment maps of a cube, by name.

    Parameters
    ----------
    values : ndarray
        The values of the cube.
    velocities : ndarray
        The velocities of the channels, in km/s.
    signal : ndarray
        The mask: True for the voxels that are used. Voxels without a
        value are never used.
    method : MomentMethod, optional
        With 'moments', the maps are moment0, moment1, moment2, skewness
        and excess_kurtosis. With 'gauss_hermite', they are h3 and h4,
        from a fit to each spectrum, which is slower (see
        gbkfit.moments.moment_maps).

    Returns
    -------
    dict of str to ndarray
        The maps. They are NaN in pixels where no voxel is used.
    """
    signal = signal & np.isfinite(values)
    # Voxels that are not used are set to 0. With a NaN, the moments of
    # the whole spectrum would be NaN.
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
    Return the moment maps of a model, for a comparison with the maps of
    the data (see moments_of).

    The maps have the pixels where the data have signal. In these
    pixels, they use the voxels with signal in the data, and also the
    voxels where the model is brighter than the noise of the data. With
    the signal of the data alone, a wrong model would be cut to the
    voxels of the data, and would look like the data.

    If a pixel of the model has less light than the noise of its voxels,
    all maps except moment0 are NaN there. They would show the shape of
    the mask, and not the model.

    Parameters
    ----------
    values : ndarray
        The values of the model.
    velocities : ndarray
        The velocities of the channels, in km/s.
    signal : ndarray
        The mask of the signal of the data.
    noise : ndarray
        The noise of the data at each voxel. NaN where it is not known.
    method : MomentMethod, optional
        The method of the moments.
    """
    known = noise[np.isfinite(noise)]
    if known.size:
        # The noise is not known where the data have no value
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
    Return a range of channels as a slice.

    Parameters
    ----------
    nchannels : int
        The number of channels of the cube.
    channels : tuple of int or None
        The first and the last channel, both included. None for all
        channels.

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
    Return the range of the colours of a cube, from percentiles of a
    sample of its finite values. Return None if the sample has no finite
    value.
    """
    sample = values.ravel()[::max(1, values.size // _SAMPLES)]
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        return None
    low, high = np.percentile(sample, _PERCENTILES)
    return float(low), float(high)


def cube_extent(values: np.ndarray) -> tuple[float, float] | None:
    """
    Return the lowest and the highest finite value of a cube. Return
    None if the cube has no finite value.
    """
    with warnings.catch_warnings():
        # A cube without values gives a warning and NaN
        warnings.simplefilter('ignore', RuntimeWarning)
        low, high = np.nanmin(values), np.nanmax(values)
    if not (np.isfinite(low) and np.isfinite(high)):
        # The cube has infinities or no values. Finite values are
        # selected only in this case, because this copies the cube.
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return None
        low, high = finite.min(), finite.max()
    return float(low), float(high)
