"""
Tests for the priors of free elements, and for what their options mean
to each fitter.
"""

import math

import numpy as np
import pytest
import scipy.integrate
import scipy.stats

from gbkfit.config import ConfigError
from gbkfit.fitting import FitParamBounded, FitParamPrior
from gbkfit.fitting.fitparams import FitParamLeastSquares, FitParamWalkers
from gbkfit.fitting.fitters.cmaes import FitParamCMAES
from gbkfit.fitting.fitters.grid import FitParamGrid
from gbkfit.params import (
    FreeElement, ParamScalarDesc, ParamSpace, PriorGauss, PriorGaussTrunc,
    PriorHalfCauchy, PriorHalfGauss, PriorLogUniform, PriorScipy, PriorSine,
    PriorTruncated, PriorUniform, prior_parser)


@pytest.mark.parametrize('prior', [
    PriorUniform(-1, 3), PriorLogUniform(0.1, 10), PriorGauss(1, 2),
    PriorGaussTrunc(1, 2, 0, 2), PriorSine(20, 85), PriorHalfGauss(2),
    PriorHalfCauchy(0.5), PriorScipy('lognorm', dict(s=0.5, scale=2)),
    PriorScipy('beta', dict(a=2, b=5)),
    PriorTruncated(PriorGauss(1, 2), 0, math.inf),
    PriorTruncated(PriorSine(0, 90), 30, 60)])
def test_priors_are_normalised_and_ppf_inverts_their_cdf(prior):
    # Over the whole support: the half-Cauchy has 1% of its mass beyond
    # 60 scales
    lo, hi = prior.support()
    total, _ = scipy.integrate.quad(
        lambda x: math.exp(prior.log_pdf(x)), lo, hi)
    assert total == pytest.approx(1, rel=1e-6)
    # The probability below ppf(u) is u
    for u in (0.1, 0.5, 0.9):
        below, _ = scipy.integrate.quad(
            lambda x: math.exp(prior.log_pdf(x)), lo, float(prior.ppf(u)))
        assert below == pytest.approx(u, rel=1e-6)
        assert prior.cdf(prior.ppf(u)) == pytest.approx(u, rel=1e-9)
    assert prior.log_pdf(lo - 1) == -np.inf or lo == -np.inf


def test_the_residual_of_the_sine_prior_is_smooth_through_edge_on():
    # Its square is the chi-square, and it changes sign at 90 degrees
    # without a corner, as least squares need
    prior = PriorSine(0, 180)
    x = np.array([30, 89.9, 90, 90.1, 150])
    np.testing.assert_allclose(prior.residual(x) ** 2, prior.chi2(x))
    slopes = np.diff(prior.residual([89.8, 89.9, 90, 90.1, 90.2])) / 0.1
    np.testing.assert_allclose(slopes, np.radians(1), rtol=1e-4)


@pytest.mark.parametrize('prior, slope', [
    (PriorHalfGauss(2), 0.5), (PriorHalfCauchy(0.5), math.sqrt(2) / 0.5)])
def test_the_residuals_of_half_priors_have_a_slope_at_0(prior, slope):
    # Their squares are the chi-square, and they leave 0 with a finite
    # slope, as least squares need; that of a log-uniform prior would be
    # infinite
    x = np.array([0, 0.3, 1, 5, 50])
    np.testing.assert_allclose(prior.residual(x) ** 2, prior.chi2(x))
    assert prior.residual(1e-6) / 1e-6 == pytest.approx(slope, rel=1e-6)
    assert prior.chi2(-1) == np.inf


def test_priors_load_from_their_configs_and_round_trip():
    element = FreeElement.load(dict(
        prior=dict(type='gauss_trunc', mean=0, std=1, min=-1, max=2),
        value=0.5))
    assert isinstance(element.prior(), PriorGaussTrunc)
    assert (element.minimum(), element.maximum(), element.value()) == (
        -1, 2, 0.5)
    for info in (dict(type='gauss_trunc', mean=0, std=1, min=-1, max=2),
                 dict(type='half_gauss', std=2.0),
                 dict(type='half_cauchy', scale=0.5)):
        assert prior_parser.dump(prior_parser.load(info)) == info


def test_priors_of_scipy_distributions():
    # A log-normal prior on a mass of 10^10.5 Msun, to 0.2 dex: its
    # chi-square is 0 at its most probable value, scale exp(-s^2)
    s, scale = 0.2 * math.log(10), 10 ** 10.5
    prior = PriorScipy('lognorm', dict(s=s, scale=scale))
    x = np.array([1e10, 10 ** 10.5, 1e11])
    np.testing.assert_allclose(
        prior.log_pdf(x), scipy.stats.lognorm(s, scale=scale).logpdf(x))
    assert prior.chi2(scale * math.exp(-s ** 2)) == pytest.approx(
        0, abs=1e-9)
    assert prior.support() == (0, np.inf)
    assert not prior.has_residual()
    info = dict(type='scipy', distribution='lognorm',
                params=dict(s=s, scale=scale))
    assert prior_parser.dump(prior_parser.load(info)) == info
    with pytest.raises(ValueError, match="continuous distribution"):
        PriorScipy('poisson', dict(mu=3))
    with pytest.raises(ValueError, match="are not valid"):
        PriorScipy('lognorm', dict(s=-1))
    with pytest.raises(ValueError, match="are not valid"):
        PriorScipy('lognorm', dict(shape=1))


def test_free_elements_mean_the_same_for_every_fitter():
    # Bounds without a prior: flat for optimizers, uniform for samplers
    bounded = FreeElement.load(dict(min=-2, max=5, value=1))
    assert FitParamBounded.of(bounded, {}).prior() is None
    prior = FitParamPrior.of(bounded, {}).prior()
    assert isinstance(prior, PriorUniform)
    assert prior.support() == (-2, 5)
    # A prior with bounds is cut to them, for both
    cut = FreeElement.load(dict(
        prior=dict(type='gauss', mean=0, std=1), min=-2, max=5, value=1))
    for param in (FitParamBounded.of(cut, {}), FitParamPrior.of(cut, {})):
        assert isinstance(param.prior(), PriorTruncated)
        assert (param.minimum(), param.maximum()) == (-2, 5)
    with pytest.raises(ValueError, match="needs option 'max', or a prior"):
        FitParamPrior.of(FreeElement.load(dict(min=0, value=1)), {})
    with pytest.raises(ValueError, match="needs option 'value'"):
        FitParamBounded.of(FreeElement.load(dict(min=0, max=1)), {})


def test_the_tuning_of_an_element_or_else_of_its_fitter():
    # Each fitter reads its own; the others ignore it
    element = FreeElement.load(dict(value=1, min=0, max=4, sigma=0.3))
    assert FitParamCMAES.of(element, dict(sigma=1)).sigma() == 0.3
    assert FitParamGrid.of(element, dict(n=5)).values().size == 5
    with pytest.raises(ValueError, match="a grid needs option 'n'"):
        FitParamGrid.of(element, {})
    # The width of the walkers of the fitter, for the elements with a
    # value only: the others start from their prior
    unstarted = FreeElement.load(dict(min=0, max=4))
    assert FitParamWalkers.of(element, dict(width=0.5)).width() == 0.5
    assert FitParamWalkers.of(unstarted, dict(width=0.5)).width() is None
    stepped = FreeElement.load(dict(value=1, step=0.01))
    assert FitParamLeastSquares.of(stepped, dict(step=0.1)).step() == 0.01
    assert FitParamLeastSquares.of(element, dict(step=0.1)).step() == 0.1
    assert FitParamLeastSquares.of(element, {}).step() is None
    with pytest.raises(ValueError, match="step: must be finite and pos"):
        FreeElement.load(dict(value=1, step=0))
    # (typed in the unit of the value)
    with pytest.raises(ValueError, match="'step' is a fraction of the val"):
        FitParamLeastSquares.of(
            FreeElement.load(dict(value=300, step=10)), {})
    # A property of another fitter is known; a typo is not
    with pytest.raises(
            ConfigError, match=r"'sigmaa' \(did you mean 'sigma'\?\)"):
        ParamSpace.from_properties(
            dict(a=ParamScalarDesc()), dict(a=dict(value=1, n=5, sigmaa=1)))
