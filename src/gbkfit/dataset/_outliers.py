"""
The cleaning of data: the screening of outliers, values far from the
median of their neighbours (see Dataset.screen_outliers), and the
masking of whole spectra (see Dataset.mask_whole_spectra).
"""

import numbers
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import scipy.spatial

from gbkfit.utils.numutils import MAD_TO_STD
from ._grids import axis_sizes

if TYPE_CHECKING:
    from .base import Dataset
    from .data import Data


# The fewest neighbours with values that a value is judged by: one with
# fewer is kept
_MIN_NEIGHBOURS = 3

# The most values of the windows of a grid copied at once
_CHUNK = 2 ** 22

# What the screening of outliers and the masking of whole spectra are,
# in the log of the values they mask (see Dataset.with_values)
OUTLIERS_MASKED = "outliers masked in the data"
WHOLE_SPECTRA_MASKED = "values masked with whole spectra"


def check_nsigma(nsigma: float) -> float:
    """
    Return nsigma; raise ValueError unless it is a positive number.
    """
    if not (isinstance(nsigma, numbers.Real) and not isinstance(nsigma, bool)
            and nsigma > 0):
        raise ValueError(
            f"nsigma of the outliers is a positive number; it is {nsigma!r}")
    return float(nsigma)


def neighbour_stats(
        neighbours: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return the median of the neighbours (n, k; NaN for those without
    values) of n values, their robust scatter (1.4826 times their median
    absolute deviation from their median), and their number.
    """
    with warnings.catch_warnings():
        # The values with no neighbours, which are kept
        warnings.simplefilter('ignore', RuntimeWarning)
        median = np.nanmedian(neighbours, axis=1)
        scatter = MAD_TO_STD * np.nanmedian(
            np.abs(neighbours - median[:, None]), axis=1)
    return median, scatter, np.count_nonzero(np.isfinite(neighbours), axis=1)


def outliers(
        values: np.ndarray,
        median: np.ndarray,
        scatter: np.ndarray,
        count: np.ndarray,
        nsigma: float
) -> np.ndarray:
    """
    Return where values are outliers of their neighbours, of their
    median, robust scatter and number (see neighbour_stats): further
    from the median than nsigma times the larger of their scatter and
    that of all the values, 1.4826 times the median of |x - m|. (The
    neighbours of a value are few, and their scatter, by itself, too
    often small by chance.) A value with fewer than _MIN_NEIGHBOURS
    neighbours is not one.
    """
    judged = (count >= _MIN_NEIGHBOURS) & np.isfinite(values)
    if not judged.any():
        return judged
    deviation = np.abs(values - median)
    overall = MAD_TO_STD * np.median(deviation[judged])
    return judged & (deviation > nsigma * np.maximum(scatter, overall))


def grid_outliers(
        values: np.ndarray, size: tuple[int, ...], nsigma: float
) -> np.ndarray:
    """
    Return where the values of a grid (NaN where it has none) are
    outliers of their neighbours: the other values in a window of a size
    (numpy order) centred on them (see outliers).
    """
    padded = np.pad(
        values, [(n // 2, n // 2) for n in size], constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, size)
    nwindow = int(np.prod(size))
    nslab = int(np.prod(values.shape[1:]))
    median, scatter = np.empty(values.size), np.empty(values.size)
    count = np.empty(values.size, dtype=int)
    # In slabs along the first axis, to bound the copies of the
    # windows
    step = max(1, _CHUNK // (nwindow * nslab))
    for start in range(0, len(values), step):
        neighbours = np.delete(
            windows[start:start + step].reshape(-1, nwindow), nwindow // 2,
            axis=1)
        flat = slice(start * nslab, start * nslab + len(neighbours))
        median[flat], scatter[flat], count[flat] = neighbour_stats(neighbours)
    return outliers(
        values.ravel(), median, scatter, count, nsigma).reshape(values.shape)


def region_size(
        size: Sequence[float], nregions: int, channels: bool
) -> tuple[int, int]:
    """
    Return the number of nearest regions and the size of the window of
    channels (1 without channels) of the options. Raise ValueError
    unless the first is a positive integer below the number of regions,
    and the second, with channels, an odd positive integer.
    """
    size = tuple(size)
    shape = ("the number of nearest regions, and an odd size of the window "
             "of channels") if channels else "the number of nearest regions"
    integers = all(
        isinstance(n, numbers.Integral) and not isinstance(n, bool)
        and n >= 1 for n in size)
    if (len(size) != 1 + channels or not integers or size[0] >= nregions
            or (channels and size[1] % 2 == 0)):
        raise ValueError(
            f"the size of the neighbourhoods of these data is {shape}, "
            f"positive integers (fewer regions than the {nregions}); it is "
            f"{list(size)}")
    return size[0], size[1] if channels else 1


def region_outliers(
        values: np.ndarray,
        centres: np.ndarray,
        nnearest: int,
        window: int,
        nsigma: float
) -> np.ndarray:
    """
    Return where the values of regions (nchannels, nregions) are
    outliers of their neighbours (see outliers): the values of the
    region and of its nearest regions, by their centres (nregions, 2),
    in a window of channels centred on the value, but itself.
    """
    nchannels, nregions = values.shape
    # Each region and its nearest regions, itself first
    _, nearest = scipy.spatial.cKDTree(centres).query(centres, nnearest + 1)
    regions = np.array([
        [i, *row[row != i][:nnearest]] for i, row in enumerate(nearest)])
    half = window // 2
    padded = np.pad(values, [(half, half), (0, 0)], constant_values=np.nan)
    nneighbourhood = window * (nnearest + 1)
    median, scatter = np.empty(values.size), np.empty(values.size)
    count = np.empty(values.size, dtype=int)
    # In slabs of channels, to bound the copies of the neighbourhoods
    step = max(1, _CHUNK // (nneighbourhood * nregions))
    for start in range(0, nchannels, step):
        channels = (
            np.arange(start, min(start + step, nchannels))[:, None]
            + np.arange(window))
        neighbours = padded[
            channels[:, None, :, None], regions[None, :, None, :]]
        neighbours = np.delete(
            neighbours.reshape(-1, nneighbourhood), half * (nnearest + 1),
            axis=1)
        flat = slice(start * nregions, start * nregions + len(neighbours))
        median[flat], scatter[flat], count[flat] = neighbour_stats(neighbours)
    return outliers(
        values.ravel(), median, scatter, count, nsigma).reshape(values.shape)


def screen_grid(
        dataset: Dataset,
        size: Sequence[float],
        axes: Sequence[str],
        nsigma: float
) -> Dataset:
    """
    Return a copy of a dataset of items on a grid with the outliers of
    each item masked, in windows of a size along its axes
    (see axis_sizes and Dataset.screen_outliers).
    """
    window = axis_sizes(size, axes, 'windows', odd=True)
    nsigma = check_nsigma(nsigma)
    return dataset.with_values(
        lambda key, item: np.where(
            grid_outliers(item.data(), window, nsigma), np.nan, item.data()),
        OUTLIERS_MASKED)


def screen_regions(
        dataset: Dataset,
        size: Sequence[float],
        nsigma: float,
        centres: np.ndarray,
        channels: bool
) -> Dataset:
    """
    Return a copy of a dataset of the values of regions, of their
    centres (nregions, 2), with the outliers of each item masked: of the
    values of the region and of its nearest regions, and of channels
    about each, if they have them (see region_size, region_outliers and
    Dataset.screen_outliers).
    """
    nnearest, window = region_size(size, len(centres), channels)
    nsigma = check_nsigma(nsigma)

    def screened(key: str, item: Data) -> np.ndarray:
        # Values without channels as those of one channel
        values = item.data().reshape(-1, len(centres))
        found = region_outliers(values, centres, nnearest, window, nsigma)
        return np.where(found.reshape(item.shape()), np.nan, item.data())
    return dataset.with_values(screened, OUTLIERS_MASKED)


def whole_spectra(item: Data) -> np.ndarray:
    """
    Return the values of a data item of spectra (its channels the first
    axis) with each spectrum masked whole (NaN) where it masks any of
    its channels, but for the channels it masks in every spectrum
    (see Dataset.mask_whole_spectra).
    """
    kept = item.mask() != 0
    channels = np.any(kept.reshape(kept.shape[0], -1), axis=1)
    whole = np.all(kept[channels], axis=0)
    return np.where(whole, item.data(), np.nan)
