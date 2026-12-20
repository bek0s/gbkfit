"""
The information that a fit gains on a parameter: the Kullback-Leibler
divergence of its posterior from its prior.
"""

import numpy as np
import numpy.typing as npt
import scipy.stats

from gbkfit.params import Prior


__all__ = [
    'information_gain'
]


def information_gain(
        samples: npt.ArrayLike,
        prior: Prior,
        weights: npt.ArrayLike | None = None
) -> float:
    """
    Return the information gained on a parameter, the Kullback-Leibler
    divergence of its posterior p from its prior pi (nats; bits: divided
    by ln 2):

        D(posterior || prior) = E_posterior[ln p(x) - ln pi(x)]

    0 if the data teach nothing; roughly ln(range / width) of a
    posterior of a width much narrower than the range of its prior. The
    posterior density p is a Gaussian kernel density estimate of the
    samples (of the bandwidth of Scott 1992; it rounds sharp edges, e.g.
    a posterior against the bound of a uniform prior).

    Parameters
    ----------
    samples : ArrayLike
        The posterior samples of the parameter.
    prior : Prior
        Its prior.
    weights : ArrayLike, optional
        The weights of the samples (of nested samplers).

    Returns
    -------
    float
        The information gain (nats).

    Raises
    ------
    ValueError
        If there are fewer than two samples, or they do not vary.

    References
    ----------
    Kullback, S., & Leibler, R. A. 1951, Ann. Math. Stat., 22, 79
    Scott, D. W. 1992, Multivariate Density Estimation (New York:
        Wiley)
    """
    samples = np.asarray(samples, dtype=float).ravel()
    weights = None if weights is None else np.asarray(weights, float).ravel()
    if len(samples) < 2 or np.ptp(samples) == 0:
        raise ValueError(
            "the information gain needs at least two different samples")
    density = scipy.stats.gaussian_kde(samples, weights=weights)
    gain = np.log(density(samples)) - np.asarray(
        prior.log_pdf(samples), dtype=float)
    return float(np.average(gain, weights=weights))
