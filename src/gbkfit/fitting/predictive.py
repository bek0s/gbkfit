"""
Predictive checks of models. Prior predictive checks: data that the
models give at parameters drawn from their priors, against the data,
before a fit. The predictive accuracy of fits, for comparing models:
the expected log predictive density of new data, estimated from the
log-likelihood of each data point under posterior samples, by
leave-one-out cross validation with Pareto-smoothed importance sampling
(PSIS-LOO; Vehtari, Gelman & Gabry 2017) or by WAIC (Watanabe 2010).
"""

import dataclasses
import typing

import numpy as np
import numpy.typing as npt
import scipy.special

from gbkfit.params import EvaluationError

if typing.TYPE_CHECKING:
    from gbkfit.objective import Objective
    from gbkfit.params import ParamSpace


__all__ = [
    'PredictiveScore',
    'PriorPredictive',
    'compare',
    'loo',
    'pointwise_log_likelihoods',
    'prior_predictive',
    'waic',
]



@dataclasses.dataclass(frozen=True)
class PriorPredictive:
    """
    A prior predictive check (see prior_predictive).

    Attributes
    ----------
    chi2 : np.ndarray
        The chi-square of the models at each draw (inf where the
        parameters cannot be evaluated, or the model or a solve fails,
        as a fit takes such a point: see EvaluationError).
    bands : list of dict of str to np.ndarray
        Of each observation with data (see Objective.observations), by
        data item: the 5th, 50th and 95th percentiles of the data the
        draws predict at each value (3, *the shape of the data).
    coverage : list of dict of str to float
        Of each observation with data, by data item: the share of the
        values of the data within the 5-95 band (low: the priors do not
        reach the data).
    """
    chi2: np.ndarray
    bands: list[dict[str, np.ndarray]]
    coverage: list[dict[str, float]]



@dataclasses.dataclass(frozen=True)
class PredictiveScore:
    """
    The expected log predictive density of a fit (see loo and waic).

    Attributes
    ----------
    elpd : float
        The expected log predictive density of all points (higher:
        better predictions).
    elpd_error : float
        Its standard error.
    p_eff : float
        The effective number of parameters (lppd - elpd).
    pointwise : np.ndarray
        The elpd of each point (or block of points).
    pareto_k : np.ndarray or None
        Of PSIS-LOO, the shape of the Pareto tail of the importance
        ratios of each point: its elpd is reliable below
        min(1 - 1 / log10(S), 0.7) of S samples (Vehtari et al. 2024).
    """
    elpd: float
    elpd_error: float
    p_eff: float
    pointwise: np.ndarray
    pareto_k: np.ndarray | None = None



def prior_predictive(
        objective: Objective,
        params: ParamSpace,
        ndraws: int = 100,
        seed: int | None = None
) -> PriorPredictive:
    """
    Return a prior predictive check of a fit before it runs: the models
    at ndraws values of the free elements drawn from their priors (as
    samplers read them: see FreeElement.proper_prior), each with noise
    of the errors of the data (none without errors), as data they
    predict; their percentiles at each value of the data, and the share
    of the data within them. The noise is independent and Gaussian, of
    the errors alone: the fitted noise, the correlation and the upper
    limits of the likelihood are not drawn. A draw where the parameters
    or the model fail is left out (its chi-square is inf). The solved
    elements (see Solve) are solved at each draw, as the fit solves them
    (the models and the chi-square are of those values): the check is of
    the priors of the free elements, which a nuisance value drawn far
    from the data (e.g. a flux scale) must not condemn.

    Parameters
    ----------
    objective : Objective
        The objective of the fit (its data, and the models of its
        observations).
    params : ParamSpace
        Its parameters, each free element with a prior (or min and max).
    ndraws : int, optional
        The number of draws.
    seed : int, optional
        The seed of the random numbers.

    Returns
    -------
    PriorPredictive
        The check.

    Raises
    ------
    ValueError
        If a free element has no prior and a bound is missing, or no
        draw can be evaluated (see EvaluationError).
    """
    priors = [element.proper_prior()
              for element in params.free_elements().values()]
    rng = np.random.default_rng(seed)
    datasets = objective.datasets()
    observed = objective.observations()
    chi2 = np.full(ndraws, np.inf)
    predicted: list[dict[str, list[np.ndarray]]] = [{} for _ in datasets]
    for k in range(ndraws):
        x = np.array([float(p.ppf(rng.uniform())) for p in priors])
        try:
            # The models at the solved values that the chi-square
            # takes
            evaluation = objective.evaluate(params.evaluate(x))
            models = objective.model_h(params.evaluate(x, evaluation.solved))
        except EvaluationError:
            continue
        chi2[k] = evaluation.merits.chi2
        for i, (dataset, index) in enumerate(zip(datasets, observed)):
            for key, item in models[index].items():
                error = dataset[key].error()
                noise = (
                    0.0 if error is None
                    else error * rng.standard_normal(error.shape))
                predicted[i].setdefault(key, []).append(item.data + noise)
    if not np.isfinite(chi2).any():
        raise ValueError("the parameters cannot be evaluated at any draw")
    bands, coverage = [], []
    for dataset, items in zip(datasets, predicted):
        bands.append({
            key: np.nanpercentile(draws, [5, 50, 95], axis=0)
            for key, draws in items.items()})
        coverage.append({
            key: _coverage(dataset[key].data(), band)
            for key, band in bands[-1].items()})
    return PriorPredictive(chi2=chi2, bands=bands, coverage=coverage)



def pointwise_log_likelihoods(
        objective: Objective,
        params: ParamSpace,
        samples: npt.ArrayLike
) -> np.ndarray:
    """
    Return the log-likelihood of each data point under each posterior
    sample (samples, points; see Objective.pointwise_log_likelihood):
    one evaluation of the models per sample.

    Parameters
    ----------
    objective : Objective
        The objective of the fit.
    params : ParamSpace
        Its parameters.
    samples : ArrayLike
        The free values of the samples, one per row (of equal weight:
        resample those of nested samplers by their weights).

    Returns
    -------
    np.ndarray
        The log-likelihoods.

    Raises
    ------
    ValueError
        If the fit solves values (e.g. flux scales), whose terms are not
        of single points: LOO and WAIC do not apply.
    NotImplementedError
        If an observation fits its noise.
    EvaluationError
        If the parameters or the models cannot be evaluated at a sample.
    """
    return np.array([
        objective.pointwise_log_likelihood(params.evaluate(x))
        for x in np.atleast_2d(np.asarray(samples, dtype=float))])



def waic(
        log_likelihoods: npt.ArrayLike,
        blocks: npt.ArrayLike | None = None
) -> PredictiveScore:
    """
    Return the WAIC estimate of the expected log predictive density of a
    fit: of each point, log of the mean of its likelihood over the
    samples, less the variance of its log-likelihood.

    Parameters
    ----------
    log_likelihoods : ArrayLike
        The log-likelihood of each point under each sample (samples,
        points; see pointwise_log_likelihoods).
    blocks : ArrayLike, optional
        The block of each point (any integers, e.g. labels): the points
        of a block count as one (e.g. pixels that a PSF correlates).

    Returns
    -------
    PredictiveScore
        The score.

    Raises
    ------
    ValueError
        If the blocks are not one for each point.

    References
    ----------
    Watanabe, S. 2010, JMLR, 11, 3571
    """
    ll = _blocked(log_likelihoods, blocks)
    lppd = _lppd(ll)
    pointwise = lppd - np.var(ll, axis=0, ddof=1)
    return _score(pointwise, lppd, None)



def loo(
        log_likelihoods: npt.ArrayLike,
        blocks: npt.ArrayLike | None = None
) -> PredictiveScore:
    """
    Return the PSIS-LOO estimate of the expected log predictive density
    of a fit (Vehtari, Gelman & Gabry 2017): of each point, its
    likelihood averaged over the samples with the importance ratios that
    leave it out, 1 / p(y_i | theta), whose largest values (the smaller
    of 20% and 3 sqrt(S) of the S samples) are replaced by the order
    statistics of the generalised Pareto distribution fitted to them
    (Zhang & Stephens 2009, with the weak prior of Vehtari et al.), none
    above the largest ratio. The shape k of each fit tells how reliable
    the estimate of the point is (see PredictiveScore). The samples are
    taken as independent: the tail of autocorrelated draws of MCMC is
    3 sqrt(S / r_eff) of their relative effective size r_eff, so thin
    them first.

    Parameters
    ----------
    log_likelihoods : ArrayLike
        The log-likelihood of each point under each sample (samples,
        points; see pointwise_log_likelihoods).
    blocks : ArrayLike, optional
        The block of each point (see waic): blocks are left out whole.

    Returns
    -------
    PredictiveScore
        The score.

    Raises
    ------
    ValueError
        If the blocks are not one for each point.

    References
    ----------
    Vehtari, A., Gelman, A., & Gabry, J. 2017, Stat. Comput., 27,
        1413
    Zhang, J., & Stephens, M. A. 2009, Technometrics, 51, 316
    Vehtari, A., Simpson, D., Gelman, A., Yao, Y., & Gabry, J. 2024,
        JMLR, 25, 72
    """
    ll = _blocked(log_likelihoods, blocks)
    nsamples = len(ll)
    lppd = _lppd(ll)
    tail = int(np.ceil(min(0.2 * nsamples, 3 * np.sqrt(nsamples))))
    pointwise = np.empty(ll.shape[1])
    pareto_k = np.empty(ll.shape[1])
    for i in range(ll.shape[1]):
        log_weights, pareto_k[i] = _smoothed_log_weights(-ll[:, i], tail)
        pointwise[i] = scipy.special.logsumexp(log_weights + ll[:, i])
    return _score(pointwise, lppd, pareto_k)



def compare(a: PredictiveScore, b: PredictiveScore) -> tuple[float, float]:
    """
    Return the difference of the elpd of two fits of the same data
    points (a - b; positive: a predicts better), and its standard error,
    from the differences of their points.

    Parameters
    ----------
    a, b : PredictiveScore
        The scores of the two fits.

    Returns
    -------
    float
        The difference of their elpd.
    float
        Its standard error.

    Raises
    ------
    ValueError
        If the fits are of different numbers of points.

    References
    ----------
    Vehtari, A., Gelman, A., & Gabry, J. 2017, Stat. Comput., 27,
        1413
    """
    if a.pointwise.shape != b.pointwise.shape:
        raise ValueError("the fits must be of the same data points")
    difference = a.pointwise - b.pointwise
    return float(difference.sum()), _error(difference)



def _coverage(data: np.ndarray, band: np.ndarray) -> float:
    """Return the share of the finite data within the 5-95 band."""
    good = np.isfinite(data) & np.isfinite(band[0]) & np.isfinite(band[2])
    inside = (data[good] >= band[0][good]) & (data[good] <= band[2][good])
    return float(inside.mean()) if good.any() else float('nan')



def _blocked(
        log_likelihoods: npt.ArrayLike,
        blocks: npt.ArrayLike | None
) -> np.ndarray:
    """
    Return the log-likelihoods (samples, points), summed over the points
    of each block (if any; in the order of the numbers of the blocks).
    """
    ll = np.atleast_2d(np.asarray(log_likelihoods, dtype=float))
    if blocks is None:
        return ll
    blocks = np.asarray(blocks, dtype=int)
    if blocks.shape != ll.shape[1:]:
        raise ValueError(
            f"there must be a block for each of the {ll.shape[1]} points; "
            f"the blocks have shape {blocks.shape}")
    # Numbered from 0 without gaps: an unused number is not a point
    numbers, index = np.unique(blocks, return_inverse=True)
    summed = np.zeros((len(ll), len(numbers)))
    np.add.at(summed, (slice(None), index), ll)
    return summed



def _lppd(ll: np.ndarray) -> np.ndarray:
    """
    Return the log of the mean likelihood of each point over the
    samples of log-likelihoods (samples, points).
    """
    return scipy.special.logsumexp(ll, axis=0) - np.log(len(ll))



def _score(
        pointwise: np.ndarray,
        lppd: np.ndarray,
        pareto_k: np.ndarray | None
) -> PredictiveScore:
    """Return the score of the elpd and the lppd of each point."""
    return PredictiveScore(
        elpd=float(pointwise.sum()), elpd_error=_error(pointwise),
        p_eff=float(np.sum(lppd - pointwise)), pointwise=pointwise,
        pareto_k=pareto_k)



def _error(pointwise: np.ndarray) -> float:
    """Return the standard error of the sum of values of points."""
    return float(np.sqrt(len(pointwise) * np.var(pointwise, ddof=1)))



def _smoothed_log_weights(
        log_ratios: np.ndarray, tail: int
) -> tuple[np.ndarray, float]:
    """
    Return the Pareto-smoothed log importance weights of log ratios
    (normalised; see loo), and the shape k of the fit of their tail (inf
    if the tail is too short to fit).
    """
    log_ratios = log_ratios - log_ratios.max()
    order = np.argsort(log_ratios)
    cutoff = max(log_ratios[order[-tail - 1]], np.log(np.finfo(float).tiny))
    in_tail = np.flatnonzero(log_ratios > cutoff)
    k = np.inf
    if len(in_tail) > 4:
        in_tail = in_tail[np.argsort(log_ratios[in_tail])]
        exceedances = np.exp(log_ratios[in_tail]) - np.exp(cutoff)
        k, sigma = _fit_generalised_pareto(exceedances)
        if np.isfinite(k):
            p = (np.arange(len(in_tail)) + 0.5) / len(in_tail)
            if k != 0:
                quantiles = sigma * np.expm1(-k * np.log1p(-p)) / k
            else:
                quantiles = -sigma * np.log1p(-p)
            log_ratios[in_tail] = np.log(quantiles + np.exp(cutoff))
            # None above the largest ratio
            log_ratios = np.minimum(log_ratios, 0)
    return log_ratios - scipy.special.logsumexp(log_ratios), float(k)



def _fit_generalised_pareto(x: np.ndarray) -> tuple[float, float]:
    """
    Return the shape k and the scale sigma of the generalised Pareto
    distribution of the sorted positive values x, by the empirical Bayes
    estimate of Zhang & Stephens (2009), with k shrunk towards 0.5 as by
    a prior of 10 values (Vehtari et al. 2017).
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = 30 + int(np.sqrt(n))
    b = 1 - np.sqrt(m / (np.arange(1, m + 1) - 0.5))
    b = b / (3 * x[int(n / 4 + 0.5) - 1]) + 1 / x[-1]
    k = np.mean(np.log1p(-b[:, None] * x), axis=1)
    log_likelihood = n * (np.log(-b / k) - k - 1)
    weights = 1 / np.sum(
        np.exp(log_likelihood[None, :] - log_likelihood[:, None]), axis=1)
    weights /= weights.sum()
    b_post = np.sum(b * weights)
    k_post = np.mean(np.log1p(-b_post * x))
    sigma = -k_post / b_post
    return (n * k_post + 10 * 0.5) / (n + 10), float(sigma)
