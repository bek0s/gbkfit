"""
Tests for the diagnostics of fits (gbkfit.fitting): the information
that a fit gains on a parameter, and the predictive accuracy of fits
(PSIS-LOO, WAIC), on Gaussian posteriors of known answers.
"""

import numpy as np
import pytest

from gbkfit.fitting import compare, information_gain, loo, waic


def test_the_information_gain_of_a_gaussian_posterior():
    # D(N(0, 1) || prior): of a Gaussian prior of 10, ln 10 + 1 / 200 -
    # 1 / 2; of a uniform prior over [-10, 10], ln 20 - ln(2 pi e) / 2
    from gbkfit.params import PriorGauss, PriorUniform
    samples = np.random.default_rng(7).normal(size=20000)
    assert information_gain(samples, PriorGauss(0, 10)) == pytest.approx(
        np.log(10) + 1 / 200 - 0.5, abs=0.03)
    assert information_gain(samples, PriorUniform(-10, 10)) == pytest.approx(
        np.log(20) - 0.5 * np.log(2 * np.pi * np.e), abs=0.03)


def test_loo_and_waic_of_a_gaussian_mean():
    # Data N(mu, 1) of a flat prior on mu: its posterior is N(mean, 1 /
    # n), which predicts y_i by N(mean, 1 + 1 / n), and leaving y_i out
    # by N(mean_-i, 1 + 1 / (n - 1))
    rng = np.random.default_rng(8)
    y = rng.normal(0.3, 1, 40)
    n = len(y)
    mu = rng.normal(y.mean(), 1 / np.sqrt(n), 4000)
    ll = -0.5 * (y - mu[:, None]) ** 2 - 0.5 * np.log(2 * np.pi)
    others = (y.sum() - y) / (n - 1)
    variance = 1 + 1 / (n - 1)
    exact = np.sum(-0.5 * (y - others) ** 2 / variance
                   - 0.5 * np.log(2 * np.pi * variance))
    lppd = np.sum(-0.5 * (y - y.mean()) ** 2 / (1 + 1 / n)
                  - 0.5 * np.log(2 * np.pi * (1 + 1 / n)))
    found = loo(ll)
    assert found.elpd == pytest.approx(exact, abs=0.1)
    assert np.all(found.pareto_k < 0.7)
    assert found.p_eff == pytest.approx(lppd - exact, abs=0.1)
    assert waic(ll).elpd == pytest.approx(exact, abs=0.2)
    assert loo(ll, blocks=np.arange(n)).elpd == pytest.approx(found.elpd)
    assert compare(found, found) == (0, 0)



# Code review 2026-12 (analysis pass)


def gaussian_log_likelihoods(n=40, samples=4000):
    """
    The log-likelihoods (samples, n) of data N(0.3, 1) under the
    posterior of their mean.
    """
    rng = np.random.default_rng(8)
    y = rng.normal(0.3, 1, n)
    mu = rng.normal(y.mean(), 1 / np.sqrt(n), samples)
    return -0.5 * (y - mu[:, None]) ** 2 - 0.5 * np.log(2 * np.pi)


def test_block_ids_with_gaps_score_as_contiguous_ones():
    # Blocks 0, 2, 4, ... are the same blocks as 0, 1, 2, ...
    ll = gaussian_log_likelihoods()
    contiguous = np.repeat(np.arange(20), 2)
    for score in (loo, waic):
        found = score(ll, blocks=2 * contiguous)
        expected = score(ll, blocks=contiguous)
        assert len(found.pointwise) == 20
        assert found.elpd_error == pytest.approx(expected.elpd_error)


def test_blocks_must_cover_the_points():
    ll = gaussian_log_likelihoods()
    with pytest.raises(ValueError, match="a block for each of the 40"):
        loo(ll, blocks=np.arange(39))
