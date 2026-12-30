"""
The value and the error to quote for each quantity of a fit: for its
parameters, for the values derived from them, and for the masses. The
samples to measure them on are chosen here too.
"""

from typing import Literal, NamedTuple

import numpy as np
from astropy.table import Table

from gbkfit_server.model import Model, finite


__all__ = [
    'Estimate',
    'EstimateKind',
    'FitError',
    'covariance_error',
    'drawn_evenly',
    'estimate_of'
]


# An error and its unscaled value count as the same if they differ by
# less than this fraction
_SAME_ERROR = 0.05

# The value of a quantity is that of the best solution, or the median of
# the samples
type EstimateKind = Literal['best_fit', 'median']


class FitError(Model):
    """The error of a quantity of a fit."""
    kind: Literal['covariance', 'posterior', 'bootstrap']
    below: float
    above: float
    level: float = 0.68
    """
    The probability that the quantity is between the value minus `below`
    and the value plus `above`.
    """
    counts_beam: bool
    """
    Whether the pixels in a beam count as one measurement. If they do
    not, the error is too small.
    """
    is_scaled: bool
    """
    Whether the error is multiplied by the square root of the reduced
    chi-square.
    """
    unscaled: float | None
    """
    The error for independent pixels, if the errors of the data are
    right; null if it is about the same as the error, or not known.
    """


class Estimate(NamedTuple):
    """
    A quantity of a fit.

    Attributes
    ----------
    value : float or None
        The value; None if it is not finite.
    kind : {'best_fit', 'median'}
        What the value is.
    error : FitError or None
        The error; None if there is none.
    """
    value: float | None
    kind: EstimateKind
    error: FitError | None


def estimate_of(
        value: float | None,
        spread: float | None,
        percentiles: tuple[float | None, float | None, float | None] | None,
        covariance: FitError | None
) -> Estimate:
    """
    Return the value and the best error of a quantity of a fit.

    The error of a bootstrap comes first, then that of a posterior, and
    then that of the covariance. With the error of a posterior, the
    value is the median of the samples.

    Parameters
    ----------
    value : float or None
        The value in the best solution.
    spread : float or None
        The scatter of the value over the refits of a bootstrap.
    percentiles : tuple of float or None
        The 16th, 50th and 84th percentiles of the samples of a
        posterior.
    covariance : FitError or None
        The error from the covariance (see covariance_error).
    """
    value = finite(value)
    if (spread := finite(spread)) is not None:
        return Estimate(value, 'best_fit', FitError(
            kind='bootstrap', below=spread, above=spread, counts_beam=True,
            is_scaled=False, unscaled=None))
    low, median, high = map(finite, percentiles or (None, None, None))
    if low is not None and median is not None and high is not None:
        return Estimate(median, 'median', FitError(
            kind='posterior', below=median - low, above=high - median,
            counts_beam=False, is_scaled=False, unscaled=None))
    return Estimate(value, 'best_fit', covariance)


def covariance_error(
        std: float | None, unscaled: float | None, counts_beam: bool,
        is_scaled: bool
) -> FitError | None:
    """
    Return the error of a quantity from the covariance; None if the
    error is infinite, because the data do not constrain the quantity.

    Parameters
    ----------
    std : float or None
        The standard deviation.
    unscaled : float or None
        The standard deviation for independent pixels.
    counts_beam, is_scaled : bool
        See FitError.
    """
    if (std := finite(std)) is None:
        return None
    unscaled = finite(unscaled)
    if unscaled is not None and abs(std - unscaled) < _SAME_ERROR * unscaled:
        unscaled = None
    return FitError(
        kind='covariance', below=std, above=std, counts_beam=counts_beam,
        is_scaled=is_scaled, unscaled=unscaled)


def drawn_evenly(samples: Table, count: int) -> np.ndarray:
    """
    Choose samples of a fit, in proportion to their weights.

    The samples are taken at even steps of the cumulative weight. A
    sample with a large weight can be taken several times, and one with
    a small weight not at all.

    Parameters
    ----------
    samples : Table
        The samples. Without a column 'weight', all have the same
        weight.
    count : int
        The number of samples to choose.

    Returns
    -------
    np.ndarray
        The rows of the chosen samples.
    """
    weights = np.asarray(samples['weight'], float) \
        if 'weight' in samples.colnames else np.ones(len(samples))
    before = np.cumsum(weights)
    steps = (np.arange(count) + 0.5) / count * before[-1]
    return np.minimum(np.searchsorted(before, steps), len(samples) - 1)
