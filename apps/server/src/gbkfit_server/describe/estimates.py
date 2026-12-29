"""
The one value, and the one error, that a quantity of a fit is quoted by:
of its parameters, of what is derived of them, and of the masses.
"""

from typing import Literal, NamedTuple

from gbkfit_server.model import Model, finite


__all__ = [
    'Estimate',
    'EstimateKind',
    'FitError',
    'covariance_error',
    'estimate_of'
]


# How near an error is to that of independent pixels, relative, where
# the two are not told apart
_SAME_ERROR = 0.05

# The value in the best solution, or the median of the samples
type EstimateKind = Literal['best_fit', 'median']


class FitError(Model):
    """The error of a quantity of a fit."""
    kind: Literal['covariance', 'posterior', 'bootstrap']
    below: float
    above: float
    level: float = 0.68
    """The probability between the two."""
    counts_beam: bool
    """
    Whether the pixels of a beam count as the one measurement that they
    are; without it, the error is too small.
    """
    is_scaled: bool
    """Whether it is scaled by the root of the reduced chi-square."""
    unscaled: float | None
    """
    What it would be were every pixel independent and the errors of the
    data right; null: about the same, or not known.
    """


class Estimate(NamedTuple):
    """
    A quantity of a fit: its value (None: it is not finite), which one
    it is, and its error (None: it has none).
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
    Return a quantity of a fit, with the best of the errors there are:
    that of a bootstrap, else that of a posterior, whose value is the
    median, else that of the covariance.

    Parameters
    ----------
    value : float or None
        Its value in the best solution.
    spread : float or None
        How much it spreads over the refits of a bootstrap.
    percentiles : tuple of float or None
        The 16th, the 50th and the 84th of its samples of a posterior.
    covariance : FitError or None
        Its error of the covariance (see covariance_error).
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
    Return an error of a covariance; None if it is infinite: the data do
    not constrain the quantity.
    """
    if (std := finite(std)) is None:
        return None
    unscaled = finite(unscaled)
    if unscaled is not None and abs(std - unscaled) < _SAME_ERROR * unscaled:
        unscaled = None
    return FitError(
        kind='covariance', below=std, above=std, counts_beam=counts_beam,
        is_scaled=is_scaled, unscaled=unscaled)
