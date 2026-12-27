"""
Tests for the fitting core (priors, the options of the free elements,
the uncertainty) and the fitters, on a mock image with known parameters.
"""

import importlib
import inspect
import logging
import math
import os
import signal
import threading
import time
import types

import numpy as np
from astropy.table import Table
import pytest
import scipy.integrate
import scipy.stats

from gbkfit.config import ConfigError, InputErrors
from gbkfit.control import StopControl, Stopped
from gbkfit.dataset import (
    Data, DatasetPixelBrightness, DatasetPixelSpectra)
from gbkfit.driver import DriverHost
from gbkfit.fitting import (
    EvaluationLog, FitParamBounded, FitParamPrior, FitProblem, SubFitLog,
    UncertaintyOptions, read_chain, read_evaluations)
from gbkfit.grid import SpectralAxis
from gbkfit.instrument import ImageInstrument, PSFGauss
from gbkfit.model import galaxy_parser
from gbkfit.objective import (
    FittedNoise, LikelihoodGauss, LikelihoodUser, Likelihoods, Merits,
    Objective)
from gbkfit.parallel import WorkersProcesses, WorkersThreads
from gbkfit.observation import ObservationGroup, ObservationPixelBrightness
from gbkfit.params import (
    FreeElement, ParamEvaluationError, ParamScalarDesc, ParamSpace,
    ParamVectorDesc, PriorGauss, PriorGaussTrunc, PriorHalfCauchy,
    PriorHalfGauss, PriorLogUniform, PriorScipy, PriorSine, PriorTruncated,
    PriorUniform)


# A disk of rings out to beyond the image
GALAXY = dict(components=[dict(
    type='continuum_thin_disk', loose=False, tilted=False,
    rnodes=list(range(0, 30)),
    rptraits=dict(type='exponential'))])

TRUE = dict(xpos=0.7, ypos=-0.4, posa=40.0, incl=55.0, rpt_a=1.0, rpt_s=4.0)

START = dict(
    xpos=(0.0, -4, 4), ypos=(0.0, -4, 4), posa=(30.0, 0, 90),
    incl=(45.0, 20, 80), rpt_a=(0.7, 0.1, 5), rpt_s=(3.0, 1, 10))


def mock_objective(
        driver, seed=1, error_scale=1.0, likelihood=None, name=None,
        flux_scale=None):
    """
    An objective of a mock image, seen through a PSF (without one, the
    cusp of the exponential disk makes the chi-square kink at the centre
    of a pixel), with noise of 1% of its peak, and errors of error_scale
    times it, under a likelihood, of an observation of a name and a flux
    scale (with nothing solved).
    """
    def group(dataset, flux_scale=None):
        observation = ObservationPixelBrightness.from_data(
            dataset, instrument=ImageInstrument(psf=PSFGauss(1.5)),
            flux_scale=flux_scale, name=name)
        return ObservationGroup(
            galaxy_parser.load(GALAXY), observation).plan(driver)
    shape = (32, 32)
    image = group(DatasetPixelBrightness(Data(np.zeros(shape))))
    model = image.model_h(
        ParamSpace.from_properties(image.group().pdescs(), TRUE).evaluate())[0]
    model = model['brightness'].data
    sigma = 0.01 * model.max()
    noise = np.random.default_rng(seed).normal(0, sigma, shape)
    dataset = DatasetPixelBrightness(
        Data(model + noise, error=np.full(shape, error_scale * sigma)))
    plan = group(dataset, flux_scale)
    return Objective(plan, Likelihoods(plan.group(), [dataset], likelihood))


def bounded_properties():
    return {
        name: dict(value=value, min=lo, max=hi)
        for name, (value, lo, hi) in START.items()}


def test_fitter_configs_round_trip():
    # The fitters whose libraries are installed
    from gbkfit.fitting import fitter_parser
    for type_ in fitter_parser.registered_classes():
        info = dict(type=type_)
        if type_ == 'multistart':
            info['local'] = dict(type='scipy.least_squares')
        dumped = fitter_parser.dump(fitter_parser.load(info))
        assert fitter_parser.dump(fitter_parser.load(dumped)) == dumped


def test_fitters_say_what_they_are_give_and_need():
    # Asked of their classes; the properties they read are those of
    # free elements, and their fits check what they need
    from gbkfit.fitting import FitterInfo, fitter_parser
    known = set(inspect.signature(FreeElement).parameters)
    for cls in fitter_parser.registered_classes().values():
        assert isinstance(cls.info, FitterInfo)
        if cls.info.fit_param_class is not None:
            assert set(cls.info.fit_param_class.properties) <= known
    evidence = sorted(
        type_ for type_, cls in fitter_parser.registered_classes().items()
        if 'evidence' in cls.info.gives)
    assert evidence == [
        'dnest4', 'dynesty.dynamic', 'dynesty.static', 'nautilus',
        'ultranest']
    objective = mock_objective(DriverHost())
    one_free = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties() | dict(
            xpos=0, ypos=0, posa=40, incl=55, rpt_a=1))
    with pytest.raises(ValueError, match="at least 2 free elements"):
        fitter_parser.load(dict(type='nautilus')).load_fit_params(one_free)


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
    from gbkfit.params import prior_parser
    for info in (dict(type='gauss_trunc', mean=0, std=1, min=-1, max=2),
                 dict(type='half_gauss', std=2.0),
                 dict(type='half_cauchy', scale=0.5)):
        assert prior_parser.dump(prior_parser.load(info)) == info


def test_priors_of_scipy_distributions():
    # A log-normal prior on a mass of 10^10.5 Msun, to 0.2 dex: its
    # chi-square is 0 at its most probable value, scale exp(-s^2)
    from gbkfit.params import prior_parser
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
    from gbkfit.fitting.fitters.cmaes import FitParamCMAES
    from gbkfit.fitting.fitters.grid import FitParamGrid
    element = FreeElement.load(dict(value=1, min=0, max=4, sigma=0.3))
    assert FitParamCMAES.of(element, dict(sigma=1)).sigma() == 0.3
    assert FitParamGrid.of(element, dict(n=5)).values().size == 5
    with pytest.raises(ValueError, match="a grid needs option 'n'"):
        FitParamGrid.of(element, {})
    # The width of the walkers of the fitter, for the elements with a
    # value only: the others start from their prior
    from gbkfit.fitting.fitparams import FitParamWalkers
    unstarted = FreeElement.load(dict(min=0, max=4))
    assert FitParamWalkers.of(element, dict(width=0.5)).width() == 0.5
    assert FitParamWalkers.of(unstarted, dict(width=0.5)).width() is None
    from gbkfit.fitting.fitparams import FitParamLeastSquares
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


def test_lmfit_recovers_the_parameters_and_their_errors(driver):
    pytest.importorskip('lmfit')
    from gbkfit.fitting.fitters.lmfit import FitterLMFitLeastSquares
    objective = mock_objective(driver)
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    result = FitterLMFitLeastSquares().fit(objective, params)
    best = result.best()
    assert result.success
    assert best.reduced_chi2 == pytest.approx(1, abs=0.15)
    for name, value in TRUE.items():
        assert abs(best.free[name] - value) < 4 * best.covariance.std[name]
    # The covariance predicts how the chi-square grows away from the
    # best fit: by (dx)^2 times the diagonal of the inverse covariance,
    # along each free element at fixed others
    x = np.array(list(best.free.values()))
    hessian = np.linalg.inv(best.covariance.matrix)
    i = list(best.free).index('posa')
    x[i] += 0.1
    growth = objective.chi2(params.evaluate(x)) - best.chi2
    assert growth == pytest.approx(0.01 * hessian[i, i], rel=0.05)


def test_least_squares_fit_the_scale_of_the_errors(driver):
    # Errors of half the noise: the fitted scale is about 2 (to
    # 1/sqrt(2N) of it, of N values), and the reduced chi-square, of the
    # data alone, N / dof (at the best scale the data have a chi-square
    # of N; to the tolerance of the fit), not about 7 (with the noise
    # residual, N log (2 / 0.1)^2)
    from gbkfit.fitting.fitters.scipy import FitterScipyLeastSquares
    likelihood = LikelihoodGauss(
        fitted_noise=dict(
            brightness=FittedNoise(scale=True, scale_min=0.1)))
    objective = mock_objective(
        driver, error_scale=0.5, likelihood=likelihood, name='mock')
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties() | dict(
            mock_noise_scale_brightness=dict(value=1.0, min=0.1, max=10)))
    best = FitterScipyLeastSquares().fit(objective, params).best()
    n = 32 * 32
    assert best.free['mock_noise_scale_brightness'] == pytest.approx(
        2, abs=4 * 2 / np.sqrt(2 * n))
    assert best.reduced_chi2 == pytest.approx(n / best.dof, rel=1e-2)


def test_a_point_where_the_model_fails_does_not_end_the_fit(monkeypatch):
    # E.g. a solve that does not converge there: it is a point that
    # cannot be evaluated, counted, and the fit goes on
    from gbkfit.fitting import fitter_parser
    from gbkfit.params import ModelEvaluationError
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    merits = objective.merits

    def failing(values):
        if values['incl'] > 60:
            raise ModelEvaluationError("no model here")
        return merits(values)
    monkeypatch.setattr(objective, 'merits', failing)
    result = fitter_parser.load(dict(
        type='cmaes', maxfevals=300, seed=1,
        uncertainty=dict(covariance=False))).fit(objective, params)
    assert result.diagnostics['failed_nevals'] > 0
    assert result.best().free['incl'] <= 60


@pytest.mark.parametrize('fitter', [
    dict(type='scipy.least_squares', method='trf'),
    dict(type='lmfit.least_squares', method='least_squares')])
def test_least_squares_step_around_points_where_the_model_fails(
        monkeypatch, fitter):
    # The model fails just above the start: the Jacobian there takes the
    # difference below it, and the fit goes on, its failures counted
    if fitter['type'].startswith('lmfit'):
        pytest.importorskip('lmfit')
    from gbkfit.fitting import fitter_parser
    from gbkfit.params import ModelEvaluationError
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    residuals_and_merits = objective.residuals_and_merits

    def failing(values, out_extra=None, counted_only=False):
        if 45 < values['incl'] < 46:
            raise ModelEvaluationError("no model here")
        return residuals_and_merits(values, out_extra, counted_only)
    monkeypatch.setattr(objective, 'residuals_and_merits', failing)
    result = fitter_parser.load(fitter).fit(objective, params)
    best = result.best()
    assert result.diagnostics['failed_nevals'] > 0
    assert best.free['incl'] == pytest.approx(
        TRUE['incl'], abs=5 * best.covariance.std['incl'])


def test_the_jacobian_steps_to_the_side_the_function_takes():
    from gbkfit.fitting.uncertainty import jacobian
    from gbkfit.params import ModelEvaluationError

    def function(xs):
        # Not defined above x0 = 1
        return [np.array([x[0] ** 2, 3 * x[1]]) if x[0] <= 1
                else np.full(2, np.inf) for x in xs]
    x, steps = np.array([1.0, 0.0]), np.array([1e-4, 1e-4])
    lower, upper = np.full(2, -10.0), np.full(2, 10.0)
    for scheme in ('central', 'forward'):
        np.testing.assert_allclose(
            jacobian(function, x, steps, lower, upper, scheme),
            [[2, 0], [0, 3]], rtol=1e-3)

    def nowhere(xs):
        return [np.zeros(2) if x[0] == 1 else np.full(2, np.inf) for x in xs]
    with pytest.raises(ModelEvaluationError, match="either side"):
        jacobian(nowhere, x, steps, lower, upper, 'central')


def test_values_move_off_their_bounds_quietly():
    # A step off a bound, the middle of bounds closer than two steps,
    # and no warning for a value without bounds (-inf + inf)
    import warnings
    from gbkfit.fitting.fitters._detail import inside_bounds
    lower = np.array([0.0, 0.0, -np.inf, -np.inf])
    upper = np.array([1.0, 0.1, np.inf, 5.0])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        x = inside_bounds(np.array([0.0, 0.0, 3.0, 5.0]), lower, upper,
                          np.full(4, 0.1))
    np.testing.assert_allclose(x, [0.1, 0.05, 3.0, 4.9])


def test_minpack_refuses_points_the_objective_cannot_evaluate():
    # It cannot take residuals that are not finite
    from gbkfit.fitting.fitters._detail import LeastSquaresFunctions
    from gbkfit.params import ModelEvaluationError
    functions = LeastSquaresFunctions(
        lambda xs: [np.full(3, np.inf) for _ in xs], np.full(1, -1.0),
        np.full(1, 1.0), np.ones(1), 'forward', 1e-3, ['x'],
        takes_bad_points=False)
    with pytest.raises(ModelEvaluationError, match="use scipy's 'trf'"):
        functions.residuals(np.zeros(1))


def test_the_jacobian_warns_of_values_the_residuals_do_not_change_with(
        caplog):
    # Once each: b changes them at 100 times its step (1e-4), whose
    # change its rounding hides, and c not at all
    from gbkfit.fitting.fitters._detail import LeastSquaresFunctions
    functions = LeastSquaresFunctions(
        lambda xs: [np.array([x[0], np.round(x[1], 3)]) for x in xs],
        np.full(3, -1.0), np.full(3, 1.0), np.ones(3), 'forward', 1e-4,
        ['a', 'b', 'c'])
    with caplog.at_level(logging.WARNING):
        functions.jacobian(np.full(3, 0.5))
        functions.jacobian(np.full(3, 0.25))
    assert [r.getMessage() for r in caplog.records] == [
        "the residuals do not change with b here at its step of the "
        "finite differences, but do at 100 times it: give it a larger step",
        "the residuals do not change with c here at its step of the "
        "finite differences, nor at 100 times it: it cannot move from "
        "here"]


def test_a_fit_that_cannot_move_from_its_start_is_an_error():
    # The residuals change with no value at its start
    from gbkfit.fitting.base import NoSolutionError
    from gbkfit.fitting.fitters._detail import LeastSquaresFunctions
    for rounding, fix in ((3, 'larger step'), (0, 'cannot move')):
        functions = LeastSquaresFunctions(
            lambda xs, n=rounding: [np.round(x, n) for x in xs],
            np.full(2, -1.0), np.full(2, 1.0), np.ones(2), 'forward', 1e-4,
            ['a', 'b'])
        with pytest.raises(NoSolutionError, match=fix):
            functions.jacobian(np.full(2, 0.25))


def test_lm_steps_values_with_one_bound_by_their_scale(monkeypatch):
    # 'lm' works on internal values: those of values with one bound
    # have their units, and take their scale (here the bound, 2); those
    # of values with both bounds are angles
    import gbkfit.fitting.fitters.scipy as module
    from gbkfit.fitting import fitter_parser
    scales = []
    functions = module.LeastSquaresFunctions

    def recording(func_batch, lower, upper, s, *args, **kwargs):
        scales.append(s)
        return functions(func_batch, lower, upper, s, *args, **kwargs)
    monkeypatch.setattr(module, 'LeastSquaresFunctions', recording)
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(),
        bounded_properties() | dict(rpt_s=dict(value=3.0, min=2)))
    fitter = fitter_parser.load(
        dict(type='scipy.least_squares', method='lm', max_nfev=2))
    fitter.fit(objective, params)
    assert sorted(scales[0]) == [1, 1, 1, 1, 1, 2]


def test_a_prior_chosen_by_the_aicp_needs_fits_of_the_aicp():
    # A fit of the chi-square would minimise a mix of both
    from gbkfit.fitting import fitter_parser
    mocked = mock_objective(
        DriverHost(), name='obs', flux_scale='one')
    plan = mocked.group_plan()
    params = ParamSpace.from_properties(
        plan.group().pdescs(), bounded_properties() | dict(
            obs_flux_scale=dict(solve=dict(
            type='gauss', mean=1, std_aicp=[0.1, 10], min=0,
            likelihood='profiled'))))
    objective = Objective(plan, mocked.likelihoods(), params.solves())
    with pytest.raises(ValueError, match="minimises the aicp"):
        fitter_parser.load(dict(type='cmaes')).fit(objective, params)
    result = fitter_parser.load(dict(
        type='cmaes', merit='aicp', maxfevals=100)).fit(objective, params)
    assert result.best().aicp < np.inf


def test_the_reduced_chi2_is_of_the_data_alone():
    # A solved flux scale under a prior far from what the data say (the
    # brightness fixed at its truth, so the scale is 1): the residual of
    # its prior is in the chi-square, but not of the data, and the
    # degrees of freedom leave its value out (nnuisance)
    from gbkfit.fitting.fitters.scipy import FitterScipyLeastSquares
    mocked = mock_objective(
        DriverHost(), name='obs', flux_scale='one')
    plan = mocked.group_plan()
    params = ParamSpace.from_properties(
        plan.group().pdescs(), bounded_properties() | dict(
            rpt_a=TRUE['rpt_a'], obs_flux_scale=dict(solve=dict(
            type='gauss', mean=1.5, std=0.05, min=0))))
    objective = Objective(plan, mocked.likelihoods(), params.solves())
    best = FitterScipyLeastSquares().fit(objective, params).best()
    residuals = objective.residuals(params.evaluate(list(best.free.values())))
    data_chi2 = float(np.sum(residuals[:objective.nresiduals()] ** 2))
    assert best.chi2 - data_chi2 > 50
    assert best.reduced_chi2 == pytest.approx(data_chi2 / best.dof, rel=1e-6)


def test_a_fit_of_solved_values_has_a_covariance():
    # The solved elements are NaN in the samples, which made the errors
    # of the elements (and so the whole covariance) fail; they have NaN
    # errors, and the other elements theirs
    from gbkfit.fitting.fitters.scipy import FitterScipyLeastSquares
    mocked = mock_objective(
        DriverHost(), name='obs', flux_scale='one')
    plan = mocked.group_plan()
    params = ParamSpace.from_properties(
        plan.group().pdescs(), bounded_properties() | dict(
            rpt_a=TRUE['rpt_a'], obs_flux_scale=dict(solve=dict(
            type='gauss', mean=1, std=1e8, min=0))))
    objective = Objective(plan, mocked.likelihoods(), params.solves())
    result = FitterScipyLeastSquares().fit(objective, params)
    best = result.best()
    assert 'uncertainty_errors' not in result.diagnostics
    std = best.covariance.element_std
    assert math.isnan(std['obs_flux_scale'])
    assert std['rpt_a'] == 0
    assert all(0 < best.covariance.std[name] < math.inf for name in best.free)
    assert best.laplace is not None


def test_lmfit_says_why_leastsq_stopped():
    # lmfit reported every MINPACK convergence as 'Fit succeeded.' (also
    # when no step was accepted), and a run stopped by max_nfev as
    # 'Tolerance seems to be too small.'
    pytest.importorskip('lmfit')
    from gbkfit.fitting.fitters.lmfit import FitterLMFitLeastSquares
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    converged = FitterLMFitLeastSquares().fit(objective, params)
    assert converged.success
    assert 'relative' in converged.message or 'cosine' in converged.message
    stopped = FitterLMFitLeastSquares(max_nfev=3).fit(objective, params)
    assert not stopped.success
    assert stopped.message == \
        'Fit aborted: number of function evaluations > 3'


def test_cmaes_finds_the_minimum_of_lmfit(driver):
    pytest.importorskip('cma')
    pytest.importorskip('lmfit')
    from gbkfit.fitting.fitters.cmaes import FitterCMAES
    from gbkfit.fitting.fitters.lmfit import FitterLMFitLeastSquares
    objective = mock_objective(driver)
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    local = FitterLMFitLeastSquares().fit(objective, params).best()
    best = FitterCMAES().fit(objective, params).best()
    assert best.chi2 == pytest.approx(local.chi2, rel=1e-6)


@pytest.mark.parametrize('fitter', [
    dict(type='lmfit.least_squares'), dict(type='cmaes')])
def test_optimizers_with_a_gaussian_prior_find_the_maximum_a_posteriori(
        fitter):
    # The data give incl = x +- s; a Gaussian prior as wide, two errors
    # above, moves it halfway, with an error of s / sqrt(2). The chi2 of
    # the solution is that of the data.
    pytest.importorskip('cma')
    pytest.importorskip('lmfit')
    from gbkfit.fitting import fitter_parser
    from gbkfit.fitting.fitters.lmfit import FitterLMFitLeastSquares
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    alone = FitterLMFitLeastSquares().fit(objective, params).best()
    x, s = alone.free['incl'], alone.covariance.std['incl']
    properties = bounded_properties()
    properties['incl']['prior'] = dict(type='gauss', mean=x + 2 * s, std=s)
    best = fitter_parser.load(fitter).fit(
        objective, ParamSpace.from_properties(
            objective.pdescs(), properties)).best()
    assert best.free['incl'] == pytest.approx(x + s, abs=0.1 * s)
    assert best.covariance.std['incl'] == pytest.approx(
        s / np.sqrt(2), rel=0.05)
    assert best.chi2 > alone.chi2 and best.log_prior is not None


@pytest.mark.parametrize('expr, derived', [
    ('incl', None), ('i', dict(i='incl'))])
@pytest.mark.parametrize('fitter', [
    dict(type='lmfit.least_squares'), dict(type='cmaes')])
def test_a_prior_on_an_expression_acts_as_the_prior_of_an_element(
        fitter, expr, derived):
    # A Gaussian prior on the expression 'incl', as the prior of incl
    # in the test above: it moves incl halfway, with an error s /
    # sqrt(2); the same on a derived value of it
    pytest.importorskip('cma')
    pytest.importorskip('lmfit')
    from gbkfit.fitting import fitter_parser
    from gbkfit.fitting.fitters.lmfit import FitterLMFitLeastSquares
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    alone = FitterLMFitLeastSquares().fit(objective, params).best()
    x, s = alone.free['incl'], alone.covariance.std['incl']
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties(),
        priors=[dict(type='gauss', expr=expr, mean=x + 2 * s, std=s)],
        derived=derived)
    best = fitter_parser.load(fitter).fit(objective, params).best()
    assert best.free['incl'] == pytest.approx(x + s, abs=0.1 * s)
    assert best.covariance.std['incl'] == pytest.approx(
        s / np.sqrt(2), rel=0.05)


def test_points_where_a_prior_cannot_be_evaluated_are_rejected():
    # Where the derived value that a prior reads is NaN (xpos < 0), the
    # cost is inf, and the log-prior and what nested samplers integrate
    # are -inf; least squares get the error
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties(),
        priors=[dict(type='gauss', expr='w', mean=1, std=0.5)],
        derived=dict(w='xpos if xpos > 0 else np.nan'))
    problem = FitProblem(objective, params, [
        PriorUniform(lo, hi) for _, lo, hi in START.values()])
    inside = np.array([TRUE[name] for name in START])
    outside = inside.copy()
    outside[list(START).index('xpos')] = -0.5
    assert problem.joint_prior_log_density(inside) == pytest.approx(
        -0.5 * ((TRUE['xpos'] - 1) / 0.5) ** 2)
    assert math.isfinite(problem.cost(inside))
    assert problem.cost(outside) == math.inf
    assert problem.log_prior(outside) == -math.inf
    assert problem.nested_log_likelihood(outside) == -math.inf
    assert problem.joint_prior_log_density(outside) == -math.inf
    with pytest.raises(ParamEvaluationError, match="'w' is nan"):
        problem.residuals(outside)


def failing_params(objective):
    """
    Parameters whose tie fails where xpos < 0 (posa), and whose prior
    on a derived value fails where xpos < 0.5 (w), with the free
    elements other than posa.
    """
    params = ParamSpace.from_properties(
        objective.pdescs(),
        bounded_properties() | dict(posa='40 + np.log(xpos)'),
        priors=[dict(type='gauss', expr='w', mean=1, std=0.5)],
        derived=dict(w='xpos if xpos > 0.5 else np.nan'))
    return params, [name for name in START if name != 'posa']


def test_least_squares_take_points_they_cannot_evaluate_as_bad_steps():
    # After the start: infinities as many as the residuals of a point
    # with those of the priors, where the tie fails (xpos < 0) and where
    # the prior on several parameters does (0 < xpos < 0.5), counted
    objective = mock_objective(DriverHost())
    params, free = failing_params(objective)
    problem = FitProblem(objective, params, [
        PriorGauss(START[name][0], 1.0) for name in free])
    x = np.array([TRUE[name] for name in free])
    residuals = problem.residuals(x)
    for xpos in (0.3, -0.5):
        x[free.index('xpos')] = xpos
        bad = problem.residuals(x)
        assert bad.shape == residuals.shape and np.all(np.isinf(bad))
    assert problem.failed_nevals() == 2


def test_residuals_that_are_not_numbers_count_as_chi_squares_do(
        monkeypatch):
    # Counted as not numbers, and not as evaluations, by both
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    problem = FitProblem(objective, params)
    x = np.array([TRUE[name] for name in START])
    problem.residuals(x)
    nan = Merits(math.nan, math.nan, math.nan)
    monkeypatch.setattr(
        objective, 'residuals_and_merits',
        lambda values, counted_only=False: (np.full(3, math.nan), nan))
    monkeypatch.setattr(objective, 'merits', lambda values: nan)
    problem.residuals(x)
    problem.chi2(x)
    assert (problem.nevals(), problem.nan_nevals()) == (1, 2)


def test_a_covariance_steps_to_the_side_the_parameters_take():
    # At xpos just above 0, the tie fails a step below: the difference
    # is one-sided there, not the end of the covariance
    from gbkfit.fitting import covariance, fitter_parser
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(),
        bounded_properties() | dict(posa='40 + np.log(xpos)'))
    free = [name for name in START if name != 'posa']
    problem = FitProblem(objective, params)
    fit_params = fitter_parser.load(
        dict(type='scipy.least_squares')).load_fit_params(params).values()
    x = np.array([TRUE[name] for name in free])
    x[free.index('xpos')] = 1e-4
    cov, _ = covariance(
        problem, x, np.array([p.minimum() for p in fit_params]),
        np.array([p.maximum() for p in fit_params]),
        np.array([p.scale() for p in fit_params]),
        UncertaintyOptions(), 1.0)
    assert all(np.isfinite(error) for error in cov.std.values())


class StopAfter(StopControl):
    """A control that stops a fit after n evaluations."""

    def __init__(self, n):
        super().__init__()
        self._n = n

    def stopped(self):
        self._n -= 1
        return self._n < 0


@pytest.mark.parametrize('fitter', [
    dict(type='lmfit.least_squares'), dict(type='cmaes')])
def test_a_stopped_fit_ends_with_its_best_point(fitter):
    # Evaluated once, without its covariance
    pytest.importorskip('cma')
    pytest.importorskip('lmfit')
    from gbkfit.fitting import fitter_parser
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    result = fitter_parser.load(fitter).fit(
        objective, params, control=StopAfter(30))
    assert not result.success and 'stopped' in result.message
    assert result.nevals == 30
    assert result.best().covariance is None
    assert result.diagnostics['uncertainty_nevals'] == 1


def test_a_fit_stopped_in_its_uncertainty_ends_without_it():
    pytest.importorskip('lmfit')
    from gbkfit.fitting import fitter_parser
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    control = StopControl()

    def observer(progress):
        if progress.stage == 'uncertainty':
            control.stop()
    result = fitter_parser.load(dict(type='lmfit.least_squares')).fit(
        objective, params, [observer], control=control)
    assert result.success
    assert result.best().covariance is None
    assert result.diagnostics['uncertainty_nevals'] == 1
    assert result.diagnostics['uncertainty_errors'] == [
        "no covariance: the fit was asked to stop"]


def test_a_fit_resumed_from_its_log_is_the_fit_that_did_not_stop(tmp_path):
    pytest.importorskip('cma')
    from gbkfit.fitting.fitters.cmaes import FitterCMAES
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    whole = FitterCMAES().fit(objective, params).best()
    filename = str(tmp_path / 'evaluations.bin')
    FitterCMAES().fit(
        objective, params, control=StopAfter(500),
        log=EvaluationLog(filename))
    log = EvaluationLog.resume(filename)
    resumed = FitterCMAES().fit(objective, params, log=log).best()
    assert log.nreplayed() == 500
    assert resumed.free == whole.free
    assert resumed.chi2 == pytest.approx(whole.chi2, rel=1e-12)
    # Not a fit of other data, whose merits it does not have
    other = [
        dataset.with_data({key: 2 * dataset[key].data() for key in dataset})
        for dataset in objective.datasets()]
    with objective.with_datasets(other) as changed:
        with pytest.raises(ValueError, match="other data"):
            FitterCMAES().fit(
                changed, params, log=EvaluationLog.resume(filename))


def test_a_least_squares_fit_logs_its_evaluations_and_resumes_anew(
        tmp_path):
    # Without their residuals: a fit that resumes starts again, and
    # writes the log anew
    from gbkfit.fitting import fitter_parser
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    fitter = fitter_parser.load(dict(type='scipy.least_squares'))
    filename = str(tmp_path / 'evaluations.bin')
    fitter.fit(
        objective, params, control=StopAfter(20), log=EvaluationLog(filename))
    stopped = read_evaluations(filename)
    assert len(stopped.chi2) == 20
    result = fitter.fit(objective, params, log=EvaluationLog.resume(filename))
    evaluations = read_evaluations(filename)
    assert len(evaluations.chi2) == result.nevals
    np.testing.assert_array_equal(evaluations.values[:20], stopped.values)
    assert evaluations.chi2.min() == pytest.approx(
        result.best().chi2, rel=1e-12)


def two_workers(kind, driver):
    """Return two workers of a kind on a driver."""
    return WorkersThreads([driver, driver]) if kind == 'threads' \
        else WorkersProcesses(drivers=[driver, driver])


@pytest.mark.parametrize('kind', ['threads', 'processes'])
def test_workers_evaluate_batches_as_the_objective_does(driver, kind):
    # Copies on one device: the chi-squares differ at rounding, their
    # sums being in the order of the threads of each copy
    objective = mock_objective(driver)
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    xs = np.random.default_rng(2).uniform(
        [-1, -1, 30, 45, 0.8, 3], [1, 1, 50, 65, 1.2, 5], (5, 6))
    alone = FitProblem(objective, params)
    with two_workers(kind, driver).start(objective) as pool:
        pooled = FitProblem(objective, params, pool=pool)
        np.testing.assert_allclose(
            pooled.chi2_batch(xs), alone.chi2_batch(xs), rtol=1e-12)
        for got, want in zip(
                pooled.residuals_batch(xs), alone.residuals_batch(xs)):
            np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
    assert pooled.nevals() == alone.nevals() == 10
    assert pooled.best()[1] == pytest.approx(alone.best()[1], rel=1e-12)


def test_workers_take_placements_of_their_copies(driver):
    # One of other drivers of its observation, by its name, gives the
    # same values
    objective = mock_objective(driver, name='image')
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    xs = np.random.default_rng(3).uniform(
        [-1, -1, 30, 45, 0.8, 3], [1, 1, 50, 65, 1.2, 5], (4, 6))
    workers = WorkersThreads([(driver, {}), (driver, dict(image=DriverHost()))])
    with workers.start(objective) as pool:
        np.testing.assert_allclose(
            FitProblem(objective, params, pool=pool).chi2_batch(xs),
            FitProblem(objective, params).chi2_batch(xs), rtol=1e-5)
    with pytest.raises(ValueError, match="unknown galaxies or observations"):
        WorkersThreads([(driver, dict(hi=driver))]).start(objective)


@pytest.mark.parametrize('kind', ['threads', 'processes'])
@pytest.mark.parametrize('fitter', [
    dict(type='lmfit.least_squares'), dict(type='cmaes')])
def test_a_fit_with_workers_is_the_fit_without(driver, fitter, kind):
    pytest.importorskip('cma')
    pytest.importorskip('lmfit')
    from gbkfit.fitting import fitter_parser
    objective = mock_objective(driver)
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    alone = fitter_parser.load(fitter).fit(objective, params)
    with two_workers(kind, driver).start(objective) as pool:
        pooled = fitter_parser.load(fitter).fit(objective, params, pool=pool)
    assert pooled.best().free == pytest.approx(alone.best().free, rel=1e-12)
    assert pooled.best().covariance.std == pytest.approx(
        alone.best().covariance.std, rel=1e-12)
    assert pooled.nevals == alone.nevals


def test_a_fit_with_workers_logs_its_evaluations_in_order(tmp_path):
    # A fit that resumes from its log without workers replays all of
    # it
    pytest.importorskip('cma')
    from gbkfit.fitting.fitters.cmaes import FitterCMAES
    driver = DriverHost()
    objective = mock_objective(driver)
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    filename = str(tmp_path / 'evaluations.bin')
    with WorkersThreads([driver, driver]).start(objective) as pool:
        pooled = FitterCMAES().fit(
            objective, params, log=EvaluationLog(filename), pool=pool)
    log = EvaluationLog.resume(filename)
    resumed = FitterCMAES().fit(objective, params, log=log)
    assert log.nreplayed() == pooled.nevals
    assert resumed.best().free == pooled.best().free


def test_logs_are_read_as_the_fit_writes_them(tmp_path):
    # The evaluations from a given one, and the steps of a chain of four
    # walkers; a record cut short (being written) is left out
    filename = str(tmp_path / 'evaluations.bin')
    chain_filename = str(tmp_path / 'evaluations-chain.bin')
    log = EvaluationLog(filename)
    log.begin(['a', 'b'])
    for i in range(3):
        log.append(np.array([i, -i]), Merits(10.0 * i, -5.0 * i, 20.0 * i))
    for i in range(2):
        log.record_chain(np.full((4, 2), float(i)), np.arange(4.0) - i)
    log.close()
    for name in (filename, chain_filename):
        with open(name, 'ab') as file:
            file.write(np.zeros(3).tobytes())
    evaluations = read_evaluations(filename, start=1)
    assert evaluations.names == ('a', 'b')
    np.testing.assert_array_equal(evaluations.values, [[1, -1], [2, -2]])
    np.testing.assert_array_equal(evaluations.chi2, [10, 20])
    np.testing.assert_array_equal(evaluations.log_likelihood, [-5, -10])
    np.testing.assert_array_equal(evaluations.aicp, [20, 40])
    assert len(read_evaluations(filename, start=5).chi2) == 0
    chain = read_chain(chain_filename)
    assert chain.positions.shape == (2, 4, 2)
    np.testing.assert_array_equal(chain.log_probs[1], [-1, 0, 1, 2])
    with pytest.raises(ValueError, match="not a log of a chain"):
        read_chain(filename)


@pytest.mark.parametrize('sampler', ['emcee', 'zeus'])
def test_a_finished_chain_discards_all_its_burn_in(sampler):
    # A burn-in of more than half the chain (15 of 20 steps of 16
    # walkers): the posterior is of the 5 steps after it
    pytest.importorskip(sampler)
    from gbkfit.fitting import fitter_parser
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), prior_properties(10))
    fitter = fitter_parser.load(
        dict(type=sampler, nwalkers=16, nsteps=20, burnin=15))
    result = fitter.fit(objective, params)
    assert len(result.posterior.samples) == 16 * 5


def test_evaluations_that_are_not_numbers_are_outside(tmp_path, caplog):
    # A chi-square that is not a number (of a likelihood that is NaN
    # where cut > 0) is that of parameters that cannot be evaluated, for
    # every fitter (emcee refused it): counted, and the first logged
    pytest.importorskip('emcee')
    from gbkfit.fitting import fitter_parser
    (tmp_path / 'like.py').write_text(
        "import numpy as np\n"
        "def log_like(item, data, model, error, mask, params):\n"
        "    if params['cut'] > 0:\n"
        "        return np.nan\n"
        "    return -0.5 * np.sum(((model - data) / error) ** 2)\n")
    likelihood = LikelihoodUser.from_file(
        str(tmp_path / 'like.py'), 'log_like', 'log_likelihood', ['cut'])
    objective = mock_objective(
        DriverHost(), likelihood=likelihood, name='mock')
    params = ParamSpace.from_properties(
        objective.pdescs(), prior_properties(10) | dict(
            mock_cut=dict(min=-1, max=1)))
    problem = FitProblem(objective, params)
    xs = [[TRUE[name] for name in problem.names()[:-1]] + [cut]
          for cut in (-0.5, 0.5)]
    assert np.isfinite(problem.cost_batch(xs)[0])
    assert problem.cost_batch(xs)[1] == np.inf
    assert problem.log_likelihood_batch(xs)[1] == -np.inf
    assert problem.nan_nevals() == 3
    # Without residuals, a fit has no covariance by default, and one
    # asked for is refused before the fit, not after it
    fitter = dict(type='emcee', nwalkers=16, nsteps=20, burnin=10)
    with pytest.raises(ValueError, match="has no residuals"):
        fitter_parser.load(fitter | dict(
            uncertainty=dict(covariance=True))).fit(objective, params)
    result = fitter_parser.load(fitter).fit(objective, params)
    assert result.best().covariance is None
    assert result.diagnostics['nan_nevals'] > 0
    assert result.best().free['mock_cut'] <= 0
    logged = [record for record in caplog.records
              if 'not a number' in record.message]
    assert len(logged) == 2


def test_a_stopped_emcee_keeps_its_chain_so_far(tmp_path):
    # The steps go to the log as the chain runs (16 walkers, 6 elements
    # and the log-probability)
    pytest.importorskip('emcee')
    from gbkfit.fitting import fitter_parser
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), prior_properties(10))
    fitter = fitter_parser.load(dict(type='emcee', nwalkers=16, nsteps=100))
    result = fitter.fit(
        objective, params, control=StopAfter(16 * 21),
        log=EvaluationLog(str(tmp_path / 'evaluations.bin')))
    nsteps = result.diagnostics['nsteps']
    assert not result.success and 0 < nsteps < 100
    assert result.posterior is not None
    with open(tmp_path / 'evaluations-chain.bin', 'rb') as file:
        file.readline()
        file.readline()
        chain = np.frombuffer(file.read()).reshape(-1, 16, 6 + 1)
    assert len(chain) == nsteps


def test_a_stopped_zeus_keeps_its_chain_so_far(tmp_path):
    # The steps go to the log as the chain runs (16 walkers, 6 elements
    # and the log-probability)
    pytest.importorskip('zeus')
    from gbkfit.fitting import fitter_parser
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), prior_properties(10))
    fitter = fitter_parser.load(dict(type='zeus', nwalkers=16, nsteps=100))
    result = fitter.fit(
        objective, params, control=StopAfter(16 * 40),
        log=EvaluationLog(str(tmp_path / 'evaluations.bin')))
    nsteps = result.diagnostics['nsteps']
    assert not result.success and 0 < nsteps < 100
    assert result.posterior is not None
    with open(tmp_path / 'evaluations-chain.bin', 'rb') as file:
        file.readline()
        file.readline()
        chain = np.frombuffer(file.read()).reshape(-1, 16, 6 + 1)
    assert len(chain) == nsteps


def test_zeus_is_seeded_and_leaves_the_global_random_numbers_alone():
    # zeus draws the global random numbers of NumPy and of random
    pytest.importorskip('zeus')
    import random
    from gbkfit.fitting.fitters.zeus import FitterZeus
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), prior_properties(10))
    np.random.seed(7)
    random.seed(7)
    numpy_state = np.random.get_state()[1].copy()
    random_state = random.getstate()
    chains = [
        FitterZeus(nwalkers=16, nsteps=6, seed=3).fit(
            objective, params).posterior.samples
        for _ in range(2)]
    np.testing.assert_array_equal(chains[0], chains[1])
    np.testing.assert_array_equal(np.random.get_state()[1], numpy_state)
    assert random.getstate() == random_state
    with pytest.raises(ValueError, match="must be even"):
        FitterZeus(nwalkers=15)
    with pytest.raises(ValueError, match="start after a burn-in"):
        FitterZeus(nsteps=10, burnin=0, moves='global')


def test_cmaes_leaves_the_global_random_numbers_alone():
    # pycma seeds NumPy's global random numbers
    pytest.importorskip('cma')
    from gbkfit.fitting.fitters.cmaes import FitterCMAES
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    np.random.seed(7)
    expected = np.random.random()
    np.random.seed(7)
    FitterCMAES(maxfevals=30).fit(objective, params)
    assert np.random.random() == expected


class StopAfterSteps(EvaluationLog):
    """A log of evaluations that stops a fit after n steps."""

    def __init__(self, filename, control, n):
        super().__init__(filename)
        self._control = control
        self._n = n

    def record_chain(self, positions, log_probs):
        super().record_chain(positions, log_probs)
        self._n -= 1
        if not self._n:
            self._control.stop()


def test_a_zeus_stopped_after_its_burn_in_keeps_its_chain(tmp_path):
    # Stopped before the first step of its global move, it keeps the
    # second half of the burn-in, as one stopped within it
    pytest.importorskip('zeus')
    from gbkfit.fitting.fitters.zeus import FitterZeus
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), prior_properties(10))
    control = StopControl()
    fitter = FitterZeus(nwalkers=16, nsteps=40, burnin=20, moves='global')
    result = fitter.fit(
        objective, params, control=control,
        log=StopAfterSteps(str(tmp_path / 'evaluations.bin'), control, 20))
    assert not result.success and result.diagnostics['nsteps'] == 20
    assert len(result.posterior.samples) == 10 * 16


def test_a_stopped_emcee_thins_the_chain_it_kept(tmp_path):
    # Two steps after the burn-in, fewer than thin: thinned to one
    pytest.importorskip('emcee')
    from gbkfit.fitting.fitters.emcee import FitterEmcee
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), prior_properties(10))
    control = StopControl()
    fitter = FitterEmcee(nwalkers=16, nsteps=100, burnin=5, thin=10)
    result = fitter.fit(
        objective, params, control=control,
        log=StopAfterSteps(str(tmp_path / 'evaluations.bin'), control, 7))
    assert not result.success and result.diagnostics['nsteps'] == 7
    assert len(result.posterior.samples) == 16


def test_the_errors_of_a_sampler_are_of_its_samples():
    # No covariance or Laplace samples beside them, unless asked for
    pytest.importorskip('emcee')
    from gbkfit.fitting.fitters.emcee import FitterEmcee
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), prior_properties(10))
    options = dict(nwalkers=16, nsteps=10)
    result = FitterEmcee(**options).fit(objective, params)
    assert result.best().covariance is None
    assert result.best().laplace is None
    header = result.summary().split('\n')[3].split()
    assert header == ['name', 'best', 'posterior', '16/50/84', 'unit']
    asked = FitterEmcee(**options, uncertainty=UncertaintyOptions()).fit(
        objective, params)
    assert asked.best().covariance is not None
    assert ' std ' in asked.summary()


def test_a_grid_maps_the_chi2_of_two_free_elements():
    # The others fixed at the truth, which is on the grid: its lowest
    # point, to the noise
    from gbkfit.fitting.fitters.grid import FitterGrid
    objective = mock_objective(DriverHost())
    properties = TRUE | dict(
        posa=dict(min=36, max=44, n=9), incl=dict(min=50, max=60, n=11))
    params = ParamSpace.from_properties(objective.pdescs(), properties)
    result = FitterGrid(batch=7).fit(objective, params)
    grid = result.diagnostics['grid']
    chi2 = np.array(grid['cost'])
    assert grid['names'] == ['posa', 'incl'] and chi2.shape == (9, 11)
    assert result.success and result.nevals == 9 * 11
    assert result.best().free == dict(posa=40, incl=55)
    i, j = np.unravel_index(np.argmin(chi2), chi2.shape)
    assert (grid['axes'][0][i], grid['axes'][1][j]) == (40, 55)
    assert chi2[2, 3] == pytest.approx(objective.chi2(params.evaluate(
        [grid['axes'][0][2], grid['axes'][1][3]])))


def test_fitters_of_a_fixed_length_say_how_far_they_are():
    # A grid in points, emcee in steps: their ends reported, then the
    # uncertainty without them
    from gbkfit.fitting.fitters.grid import FitterGrid
    objective = mock_objective(DriverHost())
    properties = TRUE | dict(
        posa=dict(min=36, max=44, n=3), incl=dict(min=50, max=60, n=4))
    params = ParamSpace.from_properties(objective.pdescs(), properties)
    reports = []
    FitterGrid(batch=5).fit(objective, params, [reports.append])
    assert (12, 12, 'points') in [(r.done, r.total, r.unit) for r in reports]
    assert all(r.done is None for r in reports if r.stage == 'uncertainty')
    pytest.importorskip('emcee')
    from gbkfit.fitting import fitter_parser
    params = ParamSpace.from_properties(
        objective.pdescs(), prior_properties(10))
    reports = []
    fitter_parser.load(dict(type='emcee', nwalkers=16, nsteps=30)).fit(
        objective, params, [reports.append])
    assert (30, 30, 'steps') in [(r.done, r.total, r.unit) for r in reports]


@pytest.mark.parametrize('config, work', [
    # The model at new values, and one or two for each derivative
    (dict(type='scipy.least_squares'), (7, 'step', None)),
    (dict(type='scipy.least_squares', jac='3-point'), (13, 'step', None)),
    (dict(type='lmfit.least_squares'), (7, 'step', None)),
    (dict(type='emcee', nsteps=100), (32, 'step', 100)),
    (dict(type='dnest4', save_interval=50, max_saves=20), (50, 'save', 20)),
    (dict(type='dynesty.static'), None)])
def test_fitters_say_how_many_models_they_evaluate(config, work):
    from gbkfit.fitting import fitter_parser
    fitter = fitter_parser.load(config)
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(objective.pdescs(), {
        name: dict(value=start, min=low, max=high)
        for name, (start, low, high) in START.items()})
    assert fitter.work(fitter.load_fit_params(params)) == work


def test_a_least_squares_fit_reports_the_models_of_its_steps():
    from gbkfit.fitting import fitter_parser
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(objective.pdescs(), TRUE | dict(
        posa=dict(value=41, min=30, max=50), incl=dict(value=54, min=40,
                                                       max=60)))
    reports = []
    fitter_parser.load(dict(type='scipy.least_squares')).fit(
        objective, params, [reports.append])
    assert {r.step_models for r in reports} == {3}


def test_a_grid_takes_the_priors_on_several_parameters():
    # A tight prior on posa at 36 moves the best point of the grid there
    from gbkfit.fitting.fitters.grid import FitterGrid
    objective = mock_objective(DriverHost())
    properties = TRUE | dict(
        posa=dict(min=36, max=44, n=9), incl=dict(min=50, max=60, n=11))
    params = ParamSpace.from_properties(
        objective.pdescs(), properties, priors=[
            dict(type='gauss', expr='posa', mean=36, std=0.01)])
    result = FitterGrid().fit(objective, params)
    assert result.best().free['posa'] == 36


def test_a_stopped_grid_keeps_the_points_it_evaluated():
    from gbkfit.fitting.fitters.grid import FitterGrid
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(objective.pdescs(), TRUE | dict(
        posa=dict(min=36, max=44, n=9), incl=dict(min=50, max=60, n=6)))
    result = FitterGrid(batch=10).fit(
        objective, params, control=StopAfter(25))
    chi2 = np.array(result.diagnostics['grid']['cost'])
    assert not result.success and result.message.startswith('stopped')
    assert np.count_nonzero(np.isfinite(chi2)) == 20
    # Stopped before its first point: stopped, not without finite costs
    with pytest.raises(Stopped, match="stopped before any point"):
        FitterGrid(batch=10).fit(objective, params, control=StopAfter(0))
    with pytest.raises(ValueError, match="more than max_points"):
        FitterGrid(max_points=50).fit(objective, params)
    from gbkfit.fitting.fitters.grid import FitParamGrid
    with pytest.raises(ValueError, match="at least 2"):
        FitParamGrid(0, 1, 1)


def test_optimizers_of_the_aicp_minimise_it():
    # A flux scale solved under a prior: the AICp is not the chi-square.
    # A grid of merit 'aicp' maps it; its best solution reports it with
    # twice the free element, and has no covariance (the AICp is not a
    # likelihood)
    from gbkfit.fitting.fitters.cmaes import FitterCMAES
    from gbkfit.fitting.fitters.grid import FitterGrid
    from gbkfit.fitting.fitters.multistart import FitterMultiStart
    mocked = mock_objective(
        DriverHost(), name='obs', flux_scale='one')
    plan = mocked.group_plan()
    params = ParamSpace.from_properties(plan.group().pdescs(), TRUE | dict(
        obs_flux_scale=dict(solve=dict(
            type='gauss', mean=1, std=0.1, min=0)),
        posa=dict(min=36, max=44, n=5)))
    objective = Objective(plan, mocked.likelihoods(), params.solves())
    reports = []
    result = FitterGrid(merit='aicp').fit(objective, params, [reports.append])
    # Its progress reports its cost, not a chi-square
    assert reports[-1].merit == 'cost'
    grid = result.diagnostics['grid']
    merits = objective.merits(params.evaluate([grid['axes'][0][1]]))
    assert merits.aicp > merits.chi2 + 1
    assert grid['cost'][1] == pytest.approx(merits.aicp)
    best = result.best()
    assert best.aicp == pytest.approx(
        objective.aicp(params.evaluate(list(best.free.values()))) + 2)
    assert best.covariance is None and best.laplace is None
    assert FitterMultiStart(FitterCMAES(merit='aicp')).merit() == 'aicp'
    with pytest.raises(ValueError, match="not a likelihood"):
        FitterCMAES(merit='aicp', uncertainty=UncertaintyOptions())
    with pytest.raises(ValueError, match="merit: must be one of"):
        FitterGrid(merit='bic')


def test_least_squares_take_priors_with_residuals_only():
    from gbkfit.fitting.fitparams import FitParamLeastSquares
    element = FreeElement.load(dict(
        value=1.0, min=0, max=3, prior=dict(type='gauss', mean=1, std=0.5)))
    assert FitParamLeastSquares.of(element, {}).prior().has_residual()
    with pytest.raises(ValueError, match="least squares cannot take"):
        FitParamLeastSquares.of(FreeElement.load(dict(
            value=2, prior=dict(type='log_uniform', min=1, max=10))), {})


def test_errors_propagate_to_tied_and_fixed_elements():
    pytest.importorskip('lmfit')
    from gbkfit.fitting.fitters.lmfit import FitterLMFitLeastSquares
    objective = mock_objective(DriverHost())
    properties = bounded_properties() | dict(ypos='xpos - 1.1', rpt_s=4.0)
    params = ParamSpace.from_properties(objective.pdescs(), properties)
    best = FitterLMFitLeastSquares().fit(objective, params).best()
    std = best.covariance.element_std
    assert std['ypos'] == pytest.approx(std['xpos'], rel=1e-6)
    assert std['rpt_s'] == 0
    assert best.covariance.at_bounds == ()
    laplace = best.laplace.summary()
    assert laplace['ypos'][1] == pytest.approx(laplace['xpos'][1] - 1.1)


def test_an_element_is_at_a_bound_only_where_it_is_stuck():
    # rpt_s ends at its bounds, which leave its value out; posa in the
    # middle of bounds as narrow as a step of single precision is long
    from gbkfit.fitting import fitter_parser
    objective = mock_objective(DriverHost())
    properties = bounded_properties() | dict(
        rpt_s=dict(value=5, min=4.5, max=80),
        posa=dict(value=40.05, min=39.9, max=40.2))
    params = ParamSpace.from_properties(objective.pdescs(), properties)
    best = fitter_parser.load(
        dict(type='scipy.least_squares')).fit(objective, params).best()
    assert best.covariance.at_bounds == ('rpt_s',)


def judged(free, starts=None, bounds=None, success=True, **covariance):
    """
    The kinds, messages and elements of the warnings of a fit that ended
    at free values (a dict), from starts, within bounds (0 to 100), of
    errors std (0.1) and the rest of its covariance.
    """
    from gbkfit.fitting._judgement import fit_warnings
    from gbkfit.fitting.result import Covariance, FitSolution
    std = dict.fromkeys(free, 0.1) | covariance.pop('std', {})
    solution = FitSolution(
        free=free, values=free, elements=free, derived={}, chi2=10.0,
        nresiduals=12, nfitted=2, dof=10, reduced_chi2=1.0,
        log_likelihood=-5.0, log_prior=None, aic=14.0, bic=15.0, aicp=14.0,
        laplace=None, covariance=Covariance(**dict(
            names=tuple(free), matrix=np.eye(len(free)), std=std,
            element_std=std, derived_std={}, rank=len(free),
            unconstrained=(), at_bounds=(), scaled=False,
            improvable=0.0) | covariance))
    bounds = bounds or [(0, 100)] * len(free)
    return [tuple(warning) for warning in fit_warnings(
        success, 'too many evaluations', solution, None,
        list(starts or [None] * len(free)), *np.transpose(bounds))]


def test_a_fit_that_ended_well_has_no_warnings():
    assert judged(dict(a=5.0, b=7.0)) == []
    # At its starts (e.g. those of its best fit): it is at a minimum
    assert judged(dict(a=5.0), starts=[5.0], improvable=0.05) == []


def test_a_fit_that_ended_wrong_says_what_is_wrong():
    # "Done", in Studio's second trial: a halo of 1e-8 solar masses, a
    # fit that never moved from a chi-square of 7860 a point, speeds at
    # their limits, a galaxy off the field (errors of 6e7 km/s)
    free = dict(a=5.0, b=7.0)
    assert judged(free, success=False) == [(
        'not_converged', 'it did not converge: too many evaluations', ())]
    assert judged(free, starts=[5.0, 7.0], improvable=0.81) == [(
        'not_minimum',
        'no value moved from its start: the chi-square can still fall by '
        'about 81%', ())]
    assert judged(free, starts=[5.0, 6.0], improvable=0.81) == [(
        'not_minimum',
        'it stopped before a minimum: the chi-square can still fall by '
        'about 81%', ())]
    # Of an infinite error, or one wider than all it can be; of no
    # bounds, any error is within them
    assert judged(free, std=dict(a=math.inf)) == [(
        'unconstrained', 'the data do not constrain a', ('a',))]
    assert judged(free, std=dict(b=101.0)) == [(
        'unconstrained', 'the data do not constrain b', ('b',))]
    assert judged(
        free, std=dict(b=101.0), bounds=[(0, 100), (0, math.inf)]) == []
    # At a limit, of two or of one
    assert judged(
        dict(a=0.0, b=100.0, c=0.0), at_bounds=('a', 'b', 'c'),
        bounds=[(0, 100), (0, 100), (0, math.inf)]) == [(
            'limits', 'at a limit: a (min), b (max), c (min)',
            ('a', 'b', 'c'))]
    # All at once, the worst first; a few named
    free = {name: 0.0 for name in 'abcdef'}
    kinds = judged(
        free, success=False, starts=[0.0] * 6, improvable=0.9,
        std=dict(a=math.inf), at_bounds=tuple(free))
    assert [kind for kind, _, _ in kinds] == [
        'not_converged', 'not_minimum', 'unconstrained', 'limits']
    assert kinds[-1][1] == (
        'at a limit: a (min), b (min), c (min), d (min) and 2 more')


def test_a_sampler_at_a_limit_says_so():
    # Of samples piled at a bound, nearer to it than 1/1000 of its range
    from gbkfit.fitting._judgement import fit_warnings
    from gbkfit.fitting.result import Posterior
    samples = np.random.default_rng(1).normal([50, 0.0], [1, 0.01], (500, 2))
    posterior = Posterior(('a', 'b'), np.abs(samples), None, False, {})
    solution = types.SimpleNamespace(
        free=dict(a=50.0, b=0.0), covariance=None)
    (warning,) = fit_warnings(
        True, '', solution, posterior, [None, None],
        np.zeros(2), np.full(2, 100.0))
    assert warning.message == 'at a limit: b (min)'


def test_a_covariance_tells_how_far_from_a_minimum_it_is():
    # The share of the chi-square that a linear step would remove: none
    # at the best fit; most of it at the starts of a fit; and not what a
    # bound that holds an element keeps from it
    from gbkfit.fitting import fitter_parser
    from gbkfit.fitting.uncertainty import covariance
    objective = mock_objective(DriverHost())
    properties = bounded_properties()
    params = ParamSpace.from_properties(objective.pdescs(), properties)
    result = fitter_parser.load(dict(type='scipy.least_squares')).fit(
        objective, params)
    best = result.best()
    assert best.covariance.improvable < 1e-3 and result.warnings == ()
    lower, upper = np.transpose([
        (properties[name]['min'], properties[name]['max'])
        for name in best.free])
    problem = FitProblem(objective, params, [None] * len(best.free))

    def improvable(x, lower=lower):
        return covariance(
            problem, x, lower, upper, np.ones(len(x)),
            UncertaintyOptions(), 1.0)[0].improvable
    starts = np.array([properties[name]['value'] for name in best.free])
    assert 0.3 < improvable(starts) <= 1
    # Off the minimum along one element alone, held there by its bound
    held = np.array(list(best.free.values()))
    i = list(best.free).index('rpt_s')
    held[i] += 1
    assert improvable(held) > 0.3
    bound = lower.copy()
    bound[i] = held[i]
    assert improvable(held, bound) < improvable(held)


def fitted_orientation(properties):
    """
    The best values of a fit of the mock image from START, without
    bounds, but for the given properties, and its result.
    """
    from gbkfit.fitting import fitter_parser
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(objective.pdescs(), {
        name: dict(value=value) for name, (value, _, _) in START.items()
    } | properties)
    result = fitter_parser.load(dict(type='scipy.least_squares')).fit(
        objective, params)
    return result.best().values, result


@pytest.mark.parametrize('posa, incl', [
    # The disk of 40 and 55, from the other sides: of -55 and 220; of
    # -125 (its near side for its far one), a turn less; and of 415
    (210, -45), (210, -140), (210, -500), (30, 400)])
def test_the_inclination_of_a_fit_is_from_0_to_180(posa, incl):
    # It ended at -111.5 or -471.7, given as good answers
    values, result = fitted_orientation(dict(
        posa=dict(value=posa), incl=dict(value=incl)))
    assert values['posa'] % 360 == pytest.approx(40, abs=1)
    assert 0 <= values['posa'] < 360 or posa == 30
    assert values['incl'] == pytest.approx(55, abs=1)
    best = result.best()
    assert best.free['incl'] == values['incl'] and best.reduced_chi2 < 1.2
    assert best.covariance.improvable < 1e-3


def turned(galaxy, properties, observed, orders=None):
    """
    The free values that in_range gives at the starts of the properties
    of a galaxy, whose data are its own model there, without noise.
    """
    from gbkfit.fitting._orientations import in_range
    from gbkfit.observation import observation_parser
    group = ObservationGroup(
        galaxy_parser.load(galaxy), observation_parser.load(observed))
    params = ParamSpace.from_properties(group.pdescs(), properties)
    x = np.array(list(params.free_reference().values()))
    (model,) = group.plan(DriverHost()).model_h(params.evaluate(x))
    (item,) = model
    cube = model[item].data
    data = Data(cube, error=np.full(cube.shape, 0.01 * cube.max()))
    dataset = DatasetPixelBrightness(data) if item == 'brightness' \
        else DatasetPixelSpectra(data, spectral=SpectralAxis(
            step=20, rval=-100, convention='relativistic'))
    plan = ObservationGroup(
        group.galaxies()[0],
        type(group.observations()[0]).from_data(dataset)).plan(DriverHost())
    objective = Objective(plan, Likelihoods(plan.group(), [dataset]))
    problem = FitProblem(objective, params, [None] * len(x))
    return in_range(
        problem, x, np.full(len(x), -90.0), np.full(len(x), 360.0))


def test_tied_orientations_turn_with_theirs_and_rings_together():
    # Two disks of one orientation, by ties, and a disk of rings
    ring = GALAXY['components'][0]
    size = len(ring['rnodes'])
    flat = dict(xpos=0, ypos=0, rpt_a=1, rpt_s=4)
    image = dict(type='pixel_brightness', size=[32, 32])
    two = dict(components=[ring | dict(name='a'), ring | dict(name='b')])
    np.testing.assert_allclose(turned(
        two, {f'{c}_{k}': v for c in 'ab' for k, v in flat.items()} | dict(
            a_posa=dict(value=210), a_incl=dict(value=-55),
            b_posa='a_posa', b_incl='a_incl'), image), [30, 55])
    tilted = dict(components=[ring | dict(tilted=True)])
    np.testing.assert_allclose(turned(
        tilted, flat | dict(
            posa=[dict(value=350)] * size,
            incl=[dict(value=-55)] * (size - 1) + [dict(value=-60)]), image),
        [170] * size + [55] * (size - 1) + [60])


@pytest.mark.parametrize('posa, incl, expected', [
    # Its rotation tells the disk of 30 and 50 from that of 210; not its
    # near side from its far one (230: -130, a turn more)
    (dict(value=210), -50, [30, 50]), (dict(value=210), 230, [30, 50]),
    # Held by a position angle that is not free: nothing is the same
    (210, -50, [-50])])
def test_an_inclination_turns_only_to_that_of_the_same_model(
        posa, incl, expected):
    disk = dict(components=[dict(
        type='line_thin_disk', loose=False, tilted=False,
        rnodes=list(range(10)), rptraits=dict(type='exponential'),
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'))])
    np.testing.assert_allclose(turned(
        disk, dict(
            xpos=0, ypos=0, vsys=0, rpt_a=1, rpt_s=3, vpt_rt=1, vpt_vt=80,
            dpt_a=15, posa=posa, incl=dict(value=incl)),
        dict(type='pixel_spectra', size=[16, 16], spectral=dict(
            size=11, step=20, rval=-100, convention='relativistic'))),
        expected)


def test_unconstrained_elements_have_infinite_errors(tmp_path):
    # A parameter that changes nothing (of a likelihood that does not
    # use it): its error, and that of a value of it, is infinite (not
    # 0), and there are no Laplace samples
    from gbkfit.fitting.fitters.scipy import FitterScipyLeastSquares
    (tmp_path / 'like.py').write_text(
        "def residuals(item, data, model, error, mask, params):\n"
        "    return (model - data) / error\n")
    likelihood = LikelihoodUser.from_file(
        str(tmp_path / 'like.py'), 'residuals', 'residuals', ['unused'])
    objective = mock_objective(
        DriverHost(), likelihood=likelihood, name='mock')
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties() | dict(
            mock_unused=dict(value=0.5, min=0, max=1)),
        derived=dict(d='mock_unused + xpos'))
    result = FitterScipyLeastSquares().fit(objective, params)
    cov = result.best().covariance
    assert cov.unconstrained == ('mock_unused',)
    assert cov.std['mock_unused'] == np.inf
    assert np.isfinite(cov.std['xpos'])
    assert cov.derived_std['d'] == np.inf
    assert result.best().laplace is None
    assert any('no Laplace samples' in message
               for message in result.diagnostics['uncertainty_errors'])


def test_derived_values_get_errors_and_samples():
    # The error of a derived value is propagated from the covariance, as
    # that of a tied element (here of xpos + 2 ypos, with their
    # covariance), and its Laplace samples are its values at theirs
    from gbkfit import outputs
    from gbkfit.fitting import fitter_parser
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties(),
        derived=dict(d='xpos + 2 * ypos', vs='np.array([rpt_a, rpt_s])'))
    result = fitter_parser.load(dict(type='scipy.least_squares')).fit(
        objective, params)
    best = result.best()
    free = best.free
    assert best.derived == pytest.approx({
        'd': free['xpos'] + 2 * free['ypos'], 'vs[0]': free['rpt_a'],
        'vs[1]': free['rpt_s']})
    cov = best.covariance
    i, j = cov.names.index('xpos'), cov.names.index('ypos')
    m = cov.matrix
    assert cov.derived_std['d'] == pytest.approx(
        np.sqrt(m[i, i] + 4 * m[j, j] + 4 * m[i, j]), rel=1e-6)
    assert cov.derived_std['vs[1]'] == pytest.approx(cov.std['rpt_s'], rel=1e-6)
    names = best.laplace.names
    samples = best.laplace.samples
    np.testing.assert_allclose(
        samples[:, names.index('d')],
        samples[:, names.index('xpos')] + 2 * samples[:, names.index('ypos')],
        rtol=1e-12)
    assert any(line.startswith('vs[1] ') for line in result.summary().split(
        '\n'))
    with outputs.create('run', 'fit') as run:
        result.write(run)
    run = outputs.open('run')
    written = run.read(run.product('fit_result'))['solutions']
    assert written[0]['derived'] == best.derived
    assert written[0]['covariance']['derived_std'] == cov.derived_std
    laplace = run.read(run.product('laplace', solution='0'))
    assert laplace.colnames[-3:] == ['d', 'vs[0]', 'vs[1]']


def test_derived_values_that_fail_are_reported():
    from gbkfit.fitting import fitter_parser
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties(),
        derived=dict(bad='np.take(np.array([xpos]), 5)'))
    result = fitter_parser.load(dict(type='scipy.least_squares')).fit(
        objective, params)
    assert result.best().derived == {}
    assert result.best().covariance.derived_std == {}
    assert "derived value 'bad'" in result.diagnostics['derived_errors'][0]


def test_a_bootstrap_refits_the_model_plus_its_residuals_redrawn():
    # Refits of the residuals redrawn in blocks: of white noise, they
    # scatter about as the covariance says; the derived values are those
    # of each refit
    import dataclasses
    from gbkfit import outputs
    from gbkfit.fitting import (
        BootstrapBlocks, BootstrapOptions, fitter_parser, run_bootstrap)
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties(),
        derived=dict(d='xpos + 2 * ypos'))
    fitter = fitter_parser.load(dict(type='scipy.least_squares'))
    result = fitter.fit(objective, params)
    boot = run_bootstrap(
        objective, params, result.best().elements, fitter,
        BootstrapOptions(10, BootstrapBlocks([4, 4])))
    assert boot.samples.shape == (10, 7) and not boot.failures
    x, y, d = (boot.samples[:, boot.names.index(name)]
               for name in ('xpos', 'ypos', 'd'))
    np.testing.assert_allclose(d, x + 2 * y, rtol=1e-12)
    std = result.best().covariance.std
    for name in TRUE:
        assert 0.5 < boot.std()[name] / std[name] < 2
    result = dataclasses.replace(result, bootstrap=boot)
    assert 'bootstrap 16/50/84' in result.summary()
    with outputs.create('run', 'fit') as run:
        result.write(run)
    run = outputs.open('run')
    written = run.read(run.product('fit_result'))['bootstrap']
    assert (written['nsamples'], written['nfailed']) == (10, 0)
    assert written['options']['scheme'] == dict(type='blocks', size=[4, 4])
    assert run.read(run.product('bootstrap')).colnames \
        == list(boot.names) + ['converged']


@pytest.mark.parametrize('kind', ['threads', 'processes'])
def test_a_bootstrap_on_workers_is_the_bootstrap_without(kind):
    # Each refit draws its residuals with a stream of its own: on
    # workers, in any order, it refits the same data
    from gbkfit.fitting import (
        BootstrapBlocks, BootstrapOptions, fitter_parser, run_bootstrap)
    driver = DriverHost()
    objective = mock_objective(driver)
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties(),
        derived=dict(d='xpos + 2 * ypos'))
    fitter = fitter_parser.load(dict(type='scipy.least_squares'))
    start = fitter.fit(objective, params).best().elements
    options = BootstrapOptions(5, BootstrapBlocks([4, 4]))
    alone = run_bootstrap(objective, params, start, fitter, options)
    with two_workers(kind, driver).start(objective) as pool:
        pooled = run_bootstrap(objective, params, start, fitter, options, pool)
    assert pooled.names == alone.names
    np.testing.assert_allclose(pooled.samples, alone.samples, rtol=1e-9)
    assert list(pooled.converged) == list(alone.converged)


class StopAfterOutcomes(SubFitLog):
    """A log of sub-fits that stops a fit once it has n outcomes."""

    def __init__(self, filename, control, n):
        super().__init__(filename)
        self._control = control
        self._n = n

    def append(self, index, outcome):
        super().append(index, outcome)
        if len(self.outcomes()) >= self._n:
            self._control.stop()


def test_a_stopped_bootstrap_resumes_from_its_log(tmp_path):
    # Stopped after two refits, it resumes with them, and ends as the
    # bootstrap that did not stop
    from gbkfit.fitting import (
        BootstrapGauss, BootstrapOptions, fitter_parser, run_bootstrap)
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    fitter = fitter_parser.load(dict(type='scipy.least_squares'))
    start = fitter.fit(objective, params).best().elements
    options = BootstrapOptions(4, BootstrapGauss())
    whole = run_bootstrap(objective, params, start, fitter, options)
    filename = str(tmp_path / 'bootstrap.jsonl')
    control = StopControl()
    log = StopAfterOutcomes(filename, control, 2)
    with pytest.raises(Stopped):
        run_bootstrap(objective, params, start, fitter, options, None, control,
                  log)
    log.close()
    assert sorted(SubFitLog.resume(filename).outcomes()) == [0, 1]
    log = SubFitLog.resume(filename)
    resumed = run_bootstrap(
        objective, params, start, fitter, options, log=log)
    log.close()
    np.testing.assert_array_equal(resumed.samples, whole.samples)


def test_a_bootstrap_resumes_only_from_its_own_log(tmp_path):
    # The refits of the log were taken as those of whatever bootstrap
    # resumed from it; it can resume with more refits, and from a best
    # fit that differs by round-off
    from gbkfit.fitting import (
        BootstrapBlocks, BootstrapGauss, BootstrapOptions, fitter_parser,
        run_bootstrap)
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    fitter = fitter_parser.load(dict(type='scipy.least_squares'))
    start = fitter.fit(objective, params).best().elements
    filename = str(tmp_path / 'bootstrap.jsonl')

    def bootstrap(log, options, start=start, fitter=fitter, params=params):
        try:
            return run_bootstrap(
                objective, params, start, fitter, options, log=log)
        finally:
            log.close()

    first = bootstrap(
        SubFitLog(filename), BootstrapOptions(2, BootstrapGauss()))
    more = bootstrap(
        SubFitLog.resume(filename), BootstrapOptions(3, BootstrapGauss()),
        {name: value * (1 + 1e-9) for name, value in start.items()})
    np.testing.assert_array_equal(more.samples[:2], first.samples)
    same = BootstrapOptions(3, BootstrapGauss())
    for other, changed in (
            ('scheme', dict(options=BootstrapOptions(
                3, BootstrapBlocks([4, 4])))),
            ('seed', dict(options=BootstrapOptions(
                3, BootstrapGauss(), seed=7))),
            ('fitter', dict(options=same, fitter=fitter_parser.load(
                dict(type='scipy.least_squares', max_nfev=3)))),
            ('elements', dict(options=same, params=ParamSpace.from_properties(
                objective.pdescs(), bounded_properties(),
                derived=dict(d='xpos + 2 * ypos')))),
            ('best fit', dict(
                options=same, start=start | dict(xpos=start['xpos'] + 1)))):
        with pytest.raises(ValueError, match=f"of another {other}: delete"):
            bootstrap(SubFitLog.resume(filename), **changed)


def test_a_resumed_log_of_sub_fits_is_appended_to(tmp_path):
    # Its outcomes stay as they were (a line cut short too), the new
    # ones follow on lines of their own; an empty file (a fit killed
    # before its first outcome) is a log without any
    filename = str(tmp_path / 'subfits.jsonl')
    log = SubFitLog(filename)
    log.begin(dict(seed=1))
    log.append(0, dict(a=1))
    log.close()
    with open(filename, 'a', encoding='utf-8') as file:
        file.write('{"index": 1, "outc')
    with open(filename, encoding='utf-8') as file:
        before = file.read()
    log = SubFitLog.resume(filename)
    log.append(2, dict(a=3))
    log.close()
    with open(filename, encoding='utf-8') as file:
        assert file.read().startswith(before)
    assert SubFitLog.resume(filename).outcomes() == {0: dict(a=1), 2: dict(a=3)}
    open(filename, 'w', encoding='utf-8').close()
    log = SubFitLog.resume(filename)
    assert log.outcomes() == {}
    log.begin(dict(seed=1))
    log.append(0, dict(a=1))
    log.close()
    assert SubFitLog.resume(filename).outcomes() == {0: dict(a=1)}


def test_weighted_quantiles_are_those_of_numpy_at_equal_weights():
    # And do not jump off them
    from gbkfit.fitting import weighted_quantiles
    samples = np.array([1.0, 2.0, 3.0, 4.0])
    q = [0.16, 0.5, 0.84]
    equal = weighted_quantiles(samples, q)[:, 0]
    np.testing.assert_allclose(equal, np.quantile(samples, q))
    nearly = weighted_quantiles(samples, q, np.array([1, 1, 1, 1 + 1e-9]))
    np.testing.assert_allclose(nearly[:, 0], equal, rtol=1e-6)
    assert list(weighted_quantiles(np.array([5.0]), q)[:, 0]) == [5.0] * 3


def test_refits_of_one_periodic_value_have_no_spread():
    # E.g. a fixed position angle: 0 on the circle, not NaN
    from gbkfit.fitting import Bootstrap
    bootstrap = Bootstrap(
        names=('posa',), samples=np.full((20, 1), 45.0),
        converged=np.ones(20, dtype=bool), failures=(), options={},
        periods=dict(posa=360.0))
    assert bootstrap.std() == dict(posa=0.0)


def run_until_stopped(objective, item, control):
    """A sub-fit that runs until its control stops it."""
    while not control.stopped():
        time.sleep(0.01)
    raise Stopped("stopped")


@pytest.mark.parametrize('kind', ['threads', 'processes'])
def test_workers_stop_their_sub_fits(kind):
    driver = DriverHost()
    control = StopControl()
    threading.Timer(0.5, control.stop).start()
    with two_workers(kind, driver).start(mock_objective(driver)) as pool:
        begin = time.perf_counter()
        with pytest.raises(Stopped):
            pool.map_lazily(
                run_until_stopped, lambda i: i, 10, control=control)
        # Processes take seconds to start; the sub-fits would never
        # end
        assert time.perf_counter() - begin < 30


def _failing_at_zero(copy, item, control):
    """A sub-fit of a bug at item 0 (for test_a_bug_in_an_item_...)."""
    if item == 0:
        raise ValueError("a bug")
    time.sleep(0.05)
    return item


def test_a_bug_in_an_item_stops_the_other_workers():
    # The other feeders went on with the rest of the items, e.g. ~150
    # refits of a bootstrap of 200: audit 2026-10-31 #80
    driver = DriverHost()
    made = []

    def make(i):
        made.append(i)
        return i
    with two_workers('threads', driver).start(mock_objective(driver)) as pool:
        with pytest.raises(ValueError, match="a bug"):
            pool.map_lazily(_failing_at_zero, make, 40)
    assert len(made) < 5


def test_a_gaussian_bootstrap_draws_the_noise_anew():
    # Refits of the model plus Gaussian noise of the errors: of white
    # noise, they scatter about as the covariance says
    from gbkfit.fitting import (
        BootstrapGauss, BootstrapOptions, fitter_parser, run_bootstrap)
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    fitter = fitter_parser.load(dict(type='scipy.least_squares'))
    result = fitter.fit(objective, params)
    boot = run_bootstrap(
        objective, params, result.best().elements, fitter,
        BootstrapOptions(10, BootstrapGauss()))
    assert boot.samples.shape == (10, 6) and not boot.failures
    std = result.best().covariance.std
    for name in TRUE:
        assert 0.5 < boot.std()[name] / std[name] < 2


def test_a_bootstrap_keeps_refits_that_do_not_converge():
    # Refits stopped by their budget of evaluations are kept, and
    # flagged: leaving them out would bias the samples to the refits
    # easy to fit
    from gbkfit.fitting import (
        BootstrapGauss, BootstrapOptions, fitter_parser, run_bootstrap)
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    result = fitter_parser.load(dict(type='scipy.least_squares')).fit(
        objective, params)
    boot = run_bootstrap(
        objective, params, result.best().elements,
        fitter_parser.load(dict(type='scipy.least_squares', max_nfev=2)),
        BootstrapOptions(3, BootstrapGauss()))
    assert len(boot.samples) == 3 and not boot.failures
    assert not boot.converged.any()
    assert boot.info()['nunconverged'] == 3


def test_a_bootstrap_counts_refits_without_a_solution_and_no_bugs(
        monkeypatch):
    # A refit whose fitter finds no point is a failed refit; any other
    # error (e.g. a bug of the fitter) ends the bootstrap
    from gbkfit.fitting import (
        BootstrapGauss, BootstrapOptions, NoSolutionError, fitter_parser,
        run_bootstrap)
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    fitter = fitter_parser.load(dict(type='scipy.least_squares'))
    best = fitter.fit(objective, params).best().elements

    def run(error):
        def raising(*args, **kwargs):
            raise error
        monkeypatch.setattr(type(fitter), '_run', raising)
        return run_bootstrap(
            objective, params, best, fitter,
            BootstrapOptions(2, BootstrapGauss()))
    boot = run(NoSolutionError("no point"))
    assert boot.failures == ("no point", "no point")
    with pytest.raises(RuntimeError, match="a bug"):
        run(RuntimeError("a bug"))


def test_a_bootstrap_refits_fits_of_solved_values():
    # The refits start at copies of the parameters, whose solves are
    # equal to those of the objective
    from gbkfit.fitting import (
        BootstrapGauss, BootstrapOptions, fitter_parser, run_bootstrap)
    mocked = mock_objective(
        DriverHost(), name='obs', flux_scale='one')
    plan = mocked.group_plan()
    params = ParamSpace.from_properties(
        plan.group().pdescs(), bounded_properties() | dict(
            obs_flux_scale=dict(solve=dict(
            type='gauss', mean=1, std=0.1, min=0))))
    objective = Objective(plan, mocked.likelihoods(), params.solves())
    fitter = fitter_parser.load(dict(type='scipy.least_squares'))
    result = fitter.fit(objective, params)
    boot = run_bootstrap(
        objective, params, result.best().elements, fitter,
        BootstrapOptions(3, BootstrapGauss()))
    assert len(boot.samples) == 3 and not boot.failures


@pytest.mark.parametrize('name, scheme, message', [
    (None, dict(mock=dict(type='blocks', size=[4, 4])), 'have no name'),
    ('mock', dict(other=dict(type='blocks', size=[4, 4])),
     r"names unknown observations \['other'\]"),
    ('mock', {}, r"needs a value for each observation; these have none: "
                 r"\['mock'\]"),
    (None, dict(type='blocks', size=[4, 4, 2]), 'for each of x and y'),
    ('mock', dict(mock=dict(type='blocks', size=[4, 4, 2])),
     'for each of x and y'),
])
def test_bootstrap_options_that_do_not_suit_the_fit_refused(
        name, scheme, message):
    # One scheme for all, or by observation name
    from gbkfit.fitting import BootstrapOptions, fitter_parser, run_bootstrap
    objective = mock_objective(DriverHost(), name=name)
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    fitter = fitter_parser.load(dict(type='scipy.least_squares'))
    with pytest.raises(ValueError, match=message):
        run_bootstrap(objective, params, TRUE, fitter, BootstrapOptions.load(
            dict(nsamples=5, scheme=scheme)))


def test_a_bootstrap_takes_blocks_of_twice_the_resolution_by_default():
    # Of the PSF, a Gaussian of a dispersion of 1.5 arcsec (3.5 at half
    # maximum), on pixels of 1 arcsec; its progress counts the refits
    from gbkfit.fitting import (
        BootstrapBlocks, BootstrapOptions, fitter_parser, run_bootstrap)
    objective = mock_objective(DriverHost())
    options = BootstrapOptions.load(dict(nsamples=3))
    assert BootstrapOptions.load({}).nsamples() == 50
    assert options.dump() == dict(nsamples=3)
    [scheme] = options.schemes(objective.likelihoods()).values()
    assert scheme.size() == (8, 8)
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    fitter = fitter_parser.load(dict(type='scipy.least_squares'))
    start = fitter.fit(objective, params).best().elements
    reports = []
    default = run_bootstrap(
        objective, params, start, fitter, options, observers=[reports.append])
    given = run_bootstrap(
        objective, params, start, fitter,
        BootstrapOptions(3, BootstrapBlocks([8, 8])))
    np.testing.assert_array_equal(default.samples, given.samples)
    assert [(x.stage, x.done, x.total, x.unit) for x in reports] == [
        ('bootstrap', i, 3, 'refits') for i in (1, 2, 3)]


def test_a_result_says_how_many_pixels_a_beam_of_its_data_covers():
    # Whose noise the fit counts as independent
    import dataclasses
    from gbkfit.fitting import fitter_parser
    from gbkfit.io import Beam
    beam = Beam(4.0, 2.0)
    image = Data(np.zeros((8, 8)), beam=beam)
    dataset = DatasetPixelBrightness(image, step=0.5)
    assert dataset.beam_pixels() == pytest.approx(beam.area() / 0.25)
    assert DatasetPixelBrightness(Data(
        np.zeros((8, 8)), beam=beam, spatial_correlation=PSFGauss(3.0))
    ).beam_pixels() is None
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    result = fitter_parser.load(dict(type='scipy.least_squares')).fit(
        objective, params)
    assert result.beam_pixels == (None,)
    assert 'beam' not in result.summary()
    result = dataclasses.replace(result, beam_pixels=(None, 28.3))
    assert 'the errors std count a beam of 28.3 pixels' in result.summary()
    result = dataclasses.replace(result, posterior=result.best().laplace)
    assert 'a beam covers 28.3: about 5.3 times too small' in result.summary()


def test_the_errors_of_a_fit_count_the_beam_and_the_chi_square():
    # Of noise that the pixels of a beam share, fits of mock cubes of
    # beams of 10, 28 and 73 pixels scatter by 3.6, 5.6 and 8.0 times
    # the errors of independent pixels: about the square root of their
    # pixels (3.2, 5.3 and 8.5)
    from gbkfit.fitting.uncertainty import covariance
    from gbkfit.io import Beam
    base = mock_objective(DriverHost())
    group, (dataset,) = base.group_plan().group(), base.datasets()
    item = dataset['brightness']
    image, error = item.data(), item.error()

    def given(beams, scale=True, reduced_chi2=1.0):
        # Of one image for each beam (None: of independent pixels)
        datasets = [DatasetPixelBrightness(
            Data(image, error=error, beam=beam)) for beam in beams]
        plan = ObservationGroup(group.galaxies(), [
            ObservationPixelBrightness.from_data(
                x, instrument=group.observations()[0].instrument())
            for x in datasets]).plan(DriverHost())
        objective = Objective(plan, Likelihoods(plan.group(), datasets))
        params = ParamSpace.from_properties(
            objective.pdescs(), {k: dict(value=v) for k, v in TRUE.items()})
        x = np.array(list(TRUE.values()))
        cov, _ = covariance(
            FitProblem(objective, params, [None] * len(x)), x,
            np.full(len(x), -np.inf), np.full(len(x), np.inf),
            np.ones(len(x)), UncertaintyOptions(scale=scale), reduced_chi2)
        return [np.array(list(std.values())) for std in (
            cov.std, cov.raw_std)] + [cov]
    beam = Beam(4.0, 2.0)
    std, raw, _ = given([None])
    np.testing.assert_allclose(std, raw)
    wide, same, cov = given([beam], reduced_chi2=9.0)
    np.testing.assert_allclose(same, raw)
    np.testing.assert_allclose(wide, 3 * np.sqrt(beam.area()) * raw)
    np.testing.assert_allclose(np.sqrt(np.diag(cov.matrix)), wide)
    np.testing.assert_allclose(
        given([beam], False, 9.0)[0], np.sqrt(beam.area()) * raw)
    # Of two images, one of a beam, each counts as it is: more than half
    # the errors of one alone, less than those of both of the beam
    two, half, _ = given([None, beam])
    np.testing.assert_allclose(half, raw / np.sqrt(2))
    np.testing.assert_allclose(two, raw * np.sqrt(1 + beam.area()) / 2)


def test_bootstrap_blocks_have_sizes_above_0():
    from gbkfit.fitting import BootstrapOptions
    with pytest.raises(
            ConfigError, match=r"scheme.size\[1\]: must be greater than 0"):
        BootstrapOptions.load(
            dict(nsamples=5, scheme=dict(type='blocks', size=[4, 0])))


def test_bootstrap_schemes_by_name_are_of_the_observations_with_data():
    # And those of the observations without data, which it does not
    # refit, are taken as given: e.g. of the fit a mock setup prepares
    from gbkfit.fitting import BootstrapGauss, BootstrapOptions
    likelihoods = mock_objective(DriverHost(), name='mock').likelihoods()
    options = BootstrapOptions.load(dict(nsamples=5, scheme=dict(
        mock=dict(type='gauss'))))
    assert options.schemes(likelihoods) == {
        0: options.schemes(likelihoods)[0]}
    assert isinstance(options.schemes(likelihoods)[0], BootstrapGauss)
    assert options.dump()['scheme'] == dict(mock=dict(type='gauss'))


@pytest.mark.parametrize('fitter', [
    dict(type='scipy.least_squares', method='trf'),
    dict(type='scipy.least_squares', method='lm'),
    dict(type='lmfit.least_squares', method='least_squares')])
def test_least_squares_methods_find_the_minimum_of_lmfit(driver, fitter):
    # xpos and ypos start at 0, where scipy's own finite differences
    # take a step for float64 (1.5e-8), too small for float32 models:
    # they never moved. ('lm' takes no bounds: the fitter maps them, as
    # lmfit does.)
    pytest.importorskip('lmfit')
    from gbkfit.fitting import fitter_parser
    from gbkfit.fitting.fitters.lmfit import FitterLMFitLeastSquares
    objective = mock_objective(driver)
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    local = FitterLMFitLeastSquares().fit(objective, params).best()
    result = fitter_parser.load(fitter).fit(objective, params)
    assert result.success
    assert result.best().chi2 == pytest.approx(local.chi2, rel=1e-6)


def test_multistart_finds_the_four_minima_of_a_thin_disk():
    # The image of a thin disk is the same at posa and posa + 180, and
    # at incl and 180 - incl: in these bounds there are four minima
    pytest.importorskip('lmfit')
    from gbkfit.fitting import fitter_parser
    objective = mock_objective(DriverHost())
    properties = bounded_properties() | dict(
        posa=dict(value=100, min=0, max=360),
        incl=dict(value=90.5, min=10, max=170))
    params = ParamSpace.from_properties(objective.pdescs(), properties)
    fitter = fitter_parser.load(dict(
        type='multistart', local=dict(type='lmfit.least_squares'),
        nstarts=16))
    result = fitter.fit(objective, params)
    best = result.best().chi2
    minima = {
        (round(s.free['posa']), round(s.free['incl']))
        for s in result.solutions if s.chi2 < best * (1 + 1e-6)}
    assert minima == {(40, 55), (220, 55), (40, 125), (220, 125)}


def test_cmaes_gives_the_minimum_of_its_own_run():
    # Two runs on one problem (as multistart makes them): the second, in
    # bounds of posa without a minimum (the minima are at 40 and 220),
    # gives its own best point, within them, not the minimum of the
    # first
    pytest.importorskip('cma')
    from gbkfit.fitting.fitters.cmaes import FitterCMAES
    from gbkfit.fitting.problem import FitProblem
    objective = mock_objective(DriverHost())
    fitter = FitterCMAES(maxfevals=300)
    rng = np.random.default_rng(1)
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    problem = FitProblem(objective, params)
    fitter._run(problem, list(fitter.load_fit_params(params).values()), rng)
    posa = list(problem.names()).index('posa')
    boxed = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties() | dict(
            posa=dict(value=120, min=100, max=150)))
    run = fitter._run(
        problem, list(fitter.load_fit_params(boxed).values()), rng)
    assert 100 <= run.solutions[0][posa] <= 150


@pytest.mark.parametrize('fitter', [
    dict(type='lmfit.least_squares'),
    dict(type='scipy.least_squares', method='lm'),
    dict(type='scipy.least_squares', method='trf')])
def test_least_squares_move_values_from_awkward_starts(fitter):
    # xpos starts near 0, where MINPACK's own step (sqrt(epsfcn) times
    # the value) is below the precision of float32 models; rpt_s starts
    # on its bound, where the map of bounded values of lmfit and 'lm' is
    # flat. Neither moved.
    pytest.importorskip('lmfit')
    from gbkfit.fitting import fitter_parser
    from gbkfit.fitting.fitters.lmfit import FitterLMFitLeastSquares
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    local = FitterLMFitLeastSquares().fit(objective, params).best()
    properties = bounded_properties()
    properties['xpos']['value'] = 1e-3
    properties['rpt_s'] |= dict(value=1, min=1)
    params = ParamSpace.from_properties(objective.pdescs(), properties)
    result = fitter_parser.load(fitter).fit(objective, params)
    # With float64 FFTs, scipy's 'lm' stops 1.4e-5 above the others,
    # where its xtol is met with the default step
    assert result.best().chi2 == pytest.approx(local.chi2, rel=1e-4)


@pytest.mark.parametrize('module, fitter', [
    ('scipy', dict(type='scipy.least_squares', method='trf', max_nfev=2)),
    ('scipy', dict(type='scipy.least_squares', method='lm', max_nfev=2)),
    ('lmfit', dict(type='lmfit.least_squares', max_nfev=2))])
def test_each_value_takes_its_own_step(monkeypatch, module, fitter):
    # Its own, or else that of the fitter, or else that of the precision
    # of the models; also in each start of a multi-start
    pytest.importorskip('lmfit')
    module = importlib.import_module(f'gbkfit.fitting.fitters.{module}')
    from gbkfit.fitting import fitter_parser
    steps = []
    functions = module.LeastSquaresFunctions

    def recording(func_batch, lower, upper, scales, scheme, relative,
                  names, *args, **kwargs):
        steps.append(dict(zip(names, relative, strict=True)))
        return functions(func_batch, lower, upper, scales, scheme,
                         relative, names, *args, **kwargs)
    monkeypatch.setattr(module, 'LeastSquaresFunctions', recording)
    objective = mock_objective(DriverHost())
    properties = bounded_properties()
    properties['posa']['step'] = 0.01
    params = ParamSpace.from_properties(objective.pdescs(), properties)
    for options, others in (
            (fitter, pytest.approx(2 ** -11.5)),
            (fitter | dict(step=0.002), 0.002),
            (dict(type='multistart', local=fitter | dict(step=0.002),
                  nstarts=2), 0.002)):
        steps.clear()
        fitter_parser.load(options).fit(objective, params)
        assert steps
        for taken in steps:
            assert taken == dict.fromkeys(properties, others) | dict(
                posa=0.01)


@pytest.mark.parametrize('fitter', [
    dict(type='scipy.least_squares', method='trf'),
    dict(type='lmfit.least_squares', method='least_squares')])
def test_trf_moves_a_value_that_starts_on_its_bound(fitter):
    # When every free value starts on a bound, TRF's first steps were
    # tiny and it stopped there, reporting success
    pytest.importorskip('lmfit')
    from gbkfit.fitting import fitter_parser
    objective = mock_objective(DriverHost())
    properties = dict(TRUE) | dict(rpt_s=dict(value=1, min=1, max=10))
    params = ParamSpace.from_properties(objective.pdescs(), properties)
    best = fitter_parser.load(fitter).fit(objective, params).best()
    assert best.free['rpt_s'] == pytest.approx(
        TRUE['rpt_s'], abs=5 * best.covariance.std['rpt_s'])


@pytest.mark.filterwarnings('ignore:invalid value:RuntimeWarning')
def test_a_fit_beyond_the_valid_range_of_a_parameter_fails():
    # The bounds of rpt_s reach below its valid range: the fit fails
    # before it starts, instead of trying values where the model is not
    # defined
    from gbkfit.fitting import fitter_parser
    objective = mock_objective(DriverHost())
    pdescs = objective.pdescs() | dict(rpt_s=ParamScalarDesc(min=2))
    params = ParamSpace.from_properties(pdescs, bounded_properties())
    fitter = fitter_parser.load(dict(type='scipy.least_squares'))
    with pytest.raises(ValueError, match=r"'min' \(1\) is outside the valid"):
        fitter.fit(objective, params)


@pytest.mark.parametrize('fitter', [
    dict(type='scipy.least_squares'),
    dict(type='lmfit.least_squares'),
    dict(type='cmaes', sigma=0.5, seed=1)], ids=lambda x: x['type'])
def test_a_fit_without_bounds_stays_in_the_valid_ranges(fitter):
    # The scale length has no bounds but its valid range, (0, inf),
    # whose end is out of it
    from gbkfit.fitting import fitter_parser
    objective = mock_objective(DriverHost())
    assert objective.pdescs()['rpt_s'].valid_range().min_exclusive
    params = ParamSpace.from_properties(
        objective.pdescs(),
        bounded_properties() | dict(rpt_s=dict(value=START['rpt_s'][0])))
    result = fitter_parser.load(fitter).fit(objective, params)
    assert result.best().free['rpt_s'] == pytest.approx(TRUE['rpt_s'], rel=0.05)


def test_each_free_element_that_a_fitter_cannot_take_is_a_problem():
    # At its key and the option it lacks; the elements of a vector once
    from gbkfit.config import error_message
    from gbkfit.fitting import fitter_parser
    pdescs = dict(
        a=ParamScalarDesc(), b=ParamScalarDesc(min=0), c=ParamVectorDesc(3))
    params = ParamSpace.from_properties(pdescs, dict(
        a=dict(value=1, min=0, max=2), b=dict(value=1), c=dict(value=1)))
    with pytest.raises(InputErrors) as error:
        fitter_parser.load(dict(type='grid', n=3)).load_fit_params(params)
    message = "a grid needs option '{}'"
    assert error_message(error.value) == '; '.join([
        f"b.max: {message.format('max')}", f"c.min: {message.format('min')}",
        f"c.max: {message.format('max')}"])


@pytest.mark.parametrize('kind', ['threads', 'processes'])
def test_multistart_on_workers_is_multistart_without(kind):
    # Each start is a fit of its own, with its own random stream
    pytest.importorskip('cma')
    from gbkfit.fitting import fitter_parser
    driver = DriverHost()
    objective = mock_objective(driver)
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    fitter = dict(type='multistart', local=dict(type='cmaes'), nstarts=4)
    alone = fitter_parser.load(fitter).fit(objective, params)
    with two_workers(kind, driver).start(objective) as pool:
        pooled = fitter_parser.load(fitter).fit(objective, params, pool=pool)
    assert pooled.best().free == pytest.approx(alone.best().free, rel=1e-9)
    assert pooled.nevals == alone.nevals


class LogStoppingAfterStarts(EvaluationLog):
    """
    A log of a fit whose log of sub-fits stops it after n outcomes.
    """

    def __init__(self, filename, control, n):
        super().__init__(filename)
        self._stopping = StopAfterOutcomes(
            super().subfits().filename(), control, n)

    def subfits(self):
        return self._stopping

    def close(self):
        super().close()
        self._stopping.close()


def test_a_stopped_multistart_resumes_from_the_starts_of_its_log(tmp_path):
    # Stopped after two starts, it resumes with them, and runs the
    # others
    pytest.importorskip('cma')
    from gbkfit.fitting import fitter_parser
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    fitter = dict(type='multistart', local=dict(type='cmaes'), nstarts=4)
    whole = fitter_parser.load(fitter).fit(objective, params)
    filename = str(tmp_path / 'evaluations.bin')
    control = StopControl()
    log = LogStoppingAfterStarts(filename, control, 2)
    stopped = fitter_parser.load(fitter).fit(
        objective, params, control=control, log=log)
    log.close()
    assert not stopped.success
    log = EvaluationLog.resume(filename)
    assert sorted(log.subfits().outcomes()) == [0, 1]
    resumed = fitter_parser.load(fitter).fit(objective, params, log=log)
    log.close()
    assert resumed.best().free == whole.best().free
    assert resumed.nevals == whole.nevals
    # The starts of another seed are others
    log = EvaluationLog.resume(filename)
    with pytest.raises(ValueError, match="of another seed: delete"):
        fitter_parser.load(fitter | dict(seed=1)).fit(
            objective, params, log=log)
    log.close()


def test_multistart_skips_starts_the_parameters_reject():
    # rpt_s is nan for xpos < 0.6: the starts there fail, and are
    # skipped
    pytest.importorskip('lmfit')
    from gbkfit.fitting import fitter_parser
    objective = mock_objective(DriverHost())
    properties = bounded_properties() | dict(
        xpos=dict(value=0.65, min=-4, max=4),
        rpt_s='np.sqrt(xpos - 0.6) * 0 + 4')
    params = ParamSpace.from_properties(objective.pdescs(), properties)
    result = fitter_parser.load(dict(
        type='multistart', local=dict(type='scipy.least_squares'),
        nstarts=8)).fit(objective, params)
    starts = result.diagnostics['starts']
    assert any('error' in start for start in starts)
    assert result.best().free['xpos'] == pytest.approx(TRUE['xpos'], abs=0.05)


def prior_properties(nsigma):
    # Uniform priors of +-nsigma errors around the truth (see the lmfit
    # test), so that the samplers need few evaluations
    errors = dict(
        xpos=0.01, ypos=0.01, posa=0.25, incl=0.25, rpt_a=0.01, rpt_s=0.03)
    return {
        name: dict(min=TRUE[name] - nsigma * error,
                   max=TRUE[name] + nsigma * error)
        for name, error in errors.items()}


def check_posterior(result):
    # The posterior agrees with the Laplace approximation at the best
    # fit: the medians (a sampler's best is its most likely sample, a
    # fraction of an error from the optimum), and the widths (each
    # roughly, and on average to 7%; emcee's DESnookerMove made them all
    # 12% too narrow)
    posterior = result.posterior.summary()
    laplace = result.best().laplace.summary()
    std = result.best().covariance.std
    ratios = []
    for name in TRUE:
        lo, median, hi = posterior[name]
        assert median == pytest.approx(laplace[name][1], abs=std[name])
        ratios.append((hi - lo) / 2 / std[name])
    assert ratios == pytest.approx(np.ones(len(TRUE)), abs=0.25)
    assert np.mean(ratios) == pytest.approx(1, abs=0.07)


# The samplers run on the host only: they test the fitters, not the
# drivers

@pytest.mark.slow
def test_bootstrap_errors_take_the_noise_the_beam_correlates():
    # Noise correlated by the PSF (as the beam correlates that of radio
    # data), of data that do not say so: the covariance, which takes it
    # as independent, gives errors about 3.5 times smaller than the
    # scatter of the fits over independent mocks; the bootstrap, in
    # blocks of about 2 FWHM of the PSF, about that scatter (0.85 of it
    # on average over 8 mocks, 1/2 in blocks of 2 pixels)
    from gbkfit.fitting import (
        BootstrapBlocks, BootstrapOptions, fitter_parser, run_bootstrap)
    from gbkfit.observation import NoiseGauss, draw_mocks

    def group(dataset, noise=None):
        observation = ObservationPixelBrightness.from_data(
            dataset, instrument=ImageInstrument(psf=PSFGauss(1.5)),
            noise=noise)
        return ObservationGroup(
            galaxy_parser.load(GALAXY), observation).plan(DriverHost())
    blank = DatasetPixelBrightness(Data(np.zeros((48, 48))))
    image = group(blank)
    values = ParamSpace.from_properties(
        image.group().pdescs(), TRUE).evaluate()
    peak = image.model_h(values)[0]['brightness'].data.max()
    noise = NoiseGauss(rms=0.01 * peak, spatial_correlation='instrument')
    fitter = fitter_parser.load(dict(type='scipy.least_squares'))
    fits = []
    for [mock] in draw_mocks(
            group(blank, noise), values, nmocks=41, seed=5):
        # Without the correlation that mocks declare
        dataset = DatasetPixelBrightness(Data(
            mock['brightness'].data(), error=mock['brightness'].error()))
        plan = group(dataset)
        objective = Objective(plan, Likelihoods(plan.group(), [dataset]))
        params = ParamSpace.from_properties(
            objective.pdescs(), bounded_properties())
        fits.append((objective, params, fitter.fit(objective, params)))
    scatter = np.std(
        [[result.best().free[name] for name in TRUE] for *_, result in fits],
        axis=0, ddof=1)
    ratios = []
    for objective, params, result in fits[:4]:
        covariance = np.array(
            [result.best().covariance.std[name] for name in TRUE])
        assert np.all(covariance < 0.5 * scatter)
        boot = run_bootstrap(
            objective, params, result.best().elements, fitter,
            BootstrapOptions(40, BootstrapBlocks([8, 8])))
        ratios.append(np.array([boot.std()[name] for name in TRUE]) / scatter)
    assert 0.7 < np.mean(ratios) < 1.3


@pytest.mark.slow
def test_emcee_posterior_agrees_with_the_covariance():
    pytest.importorskip('emcee')
    from gbkfit.fitting.fitters.emcee import FitterEmcee
    objective = mock_objective(DriverHost())
    properties = prior_properties(10)
    for name in properties:
        properties[name] |= dict(value=TRUE[name], width=1e-3)
    params = ParamSpace.from_properties(objective.pdescs(), properties)
    result = FitterEmcee(
        nwalkers=24, nsteps=1000, burnin=300,
        uncertainty=UncertaintyOptions()
    ).fit(objective, params)
    check_posterior(result)


@pytest.mark.slow
def test_zeus_posterior_agrees_with_the_covariance():
    pytest.importorskip('zeus')
    from gbkfit.fitting.fitters.zeus import FitterZeus
    objective = mock_objective(DriverHost())
    properties = prior_properties(10)
    for name in properties:
        properties[name] |= dict(value=TRUE[name], width=1e-3)
    params = ParamSpace.from_properties(objective.pdescs(), properties)
    result = FitterZeus(
        nwalkers=24, nsteps=400, burnin=100,
        uncertainty=UncertaintyOptions()
    ).fit(objective, params)
    check_posterior(result)


@pytest.mark.slow
def test_nautilus_posterior_agrees_with_the_covariance():
    pytest.importorskip('nautilus')
    from gbkfit.fitting.fitters.nautilus import FitterNautilus
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), prior_properties(10))
    result = FitterNautilus(
        n_live=300, n_eff=2000, uncertainty=UncertaintyOptions()
    ).fit(objective, params)
    check_posterior(result)
    assert math.isfinite(result.evidence.log_z)


@pytest.mark.slow
def test_dnest4_posterior_agrees_with_the_covariance():
    from gbkfit.fitting.fitters.dnest4 import FitterDNest4
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), prior_properties(10))
    result = FitterDNest4(
        new_level_interval=1000, save_interval=100, max_saves=2000,
        uncertainty=UncertaintyOptions()
    ).fit(objective, params)
    check_posterior(result)
    assert math.isfinite(result.evidence.log_z)


@pytest.mark.slow
def test_dynesty_posterior_agrees_with_the_covariance():
    pytest.importorskip('dynesty')
    from gbkfit.fitting.fitters.dynesty import FitterDynestyStatic
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), prior_properties(10))
    result = FitterDynestyStatic(
        nlive=300, uncertainty=UncertaintyOptions()
    ).fit(objective, params)
    check_posterior(result)
    assert result.evidence.log_z_error > 0


def test_a_nested_evidence_of_profiled_solves_says_it_is_not_one(caplog):
    # The likelihood takes their best values, not their integral
    pytest.importorskip('dynesty')
    from gbkfit.fitting.fitters.dynesty import FitterDynestyStatic
    mocked = mock_objective(
        DriverHost(), name='obs', flux_scale='one')
    plan = mocked.group_plan()
    params = ParamSpace.from_properties(plan.group().pdescs(), TRUE | dict(
        incl=dict(prior=dict(type='uniform', min=50, max=60)),
        obs_flux_scale=dict(solve=dict(
            type='gauss', mean=1, std=0.5, min=0,
            likelihood='profiled'))))
    objective = Objective(plan, mocked.likelihoods(), params.solves())
    result = FitterDynestyStatic(nlive=20, dlogz=10).fit(objective, params)
    assert "['obs_flux_scale']" in result.diagnostics['evidence_note']
    assert any('is not one' in r.message for r in caplog.records)


@pytest.mark.slow
def test_nested_evidence_with_a_prior_on_an_expression_is_corrected():
    # A uniform prior on incl times a Gaussian prior on the expression
    # 'incl' is a truncated Gaussian prior on incl: the same evidence,
    # once that of the run with the joint prior is normalised
    pytest.importorskip('dynesty')
    from gbkfit.fitting.fitters.dynesty import FitterDynestyStatic
    objective = mock_objective(DriverHost())
    properties = prior_properties(10)
    lo, hi = properties['incl']['min'], properties['incl']['max']
    mean, std = TRUE['incl'] + 0.5, 0.5
    joint = ParamSpace.from_properties(
        objective.pdescs(), properties,
        priors=[dict(type='gauss', expr='incl', mean=mean, std=std)])
    properties['incl'] = dict(prior=dict(
        type='gauss_trunc', mean=mean, std=std, min=lo, max=hi))
    alone = ParamSpace.from_properties(objective.pdescs(), properties)
    z_joint = FitterDynestyStatic(nlive=300).fit(objective, joint).evidence
    z_alone = FitterDynestyStatic(nlive=300).fit(objective, alone).evidence
    error = math.hypot(z_joint.log_z_error, z_alone.log_z_error)
    assert z_joint.log_z == pytest.approx(z_alone.log_z, abs=3 * error)


@pytest.mark.slow
@pytest.mark.filterwarnings('ignore:invalid value:RuntimeWarning')
def test_samplers_leave_out_points_the_parameters_reject():
    # rpt_s is nan for xpos < 0.6: there the likelihood is -inf, and the
    # points nautilus keeps (with no weight) crashed the posterior
    pytest.importorskip('nautilus')
    from gbkfit.fitting.fitters.nautilus import FitterNautilus
    objective = mock_objective(DriverHost())
    properties = dict(TRUE) | dict(
        xpos=dict(min=0.5, max=0.9), posa=dict(min=35, max=45),
        rpt_s='np.sqrt(xpos - 0.6) * 0 + 4')
    params = ParamSpace.from_properties(objective.pdescs(), properties)
    result = FitterNautilus(n_live=200, n_eff=500).fit(objective, params)
    assert np.all(result.posterior.samples[:, 0] >= 0.6)
    assert result.posterior.summary()['xpos'][1] == pytest.approx(
        TRUE['xpos'], abs=0.05)


@pytest.mark.slow
def test_ultranest_posterior_agrees_with_the_covariance():
    pytest.importorskip('ultranest')
    from gbkfit.fitting.fitters.ultranest import FitterUltraNest
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), prior_properties(10))
    result = FitterUltraNest(
        uncertainty=UncertaintyOptions()).fit(objective, params)
    check_posterior(result)
    assert result.evidence.log_z_error > 0


def test_multistart_needs_what_its_local_fitter_needs(tmp_path):
    # Least squares need the residuals, which a likelihood of the
    # log-likelihood has none of: refused before the starts (audit
    # 2026-10-31 #53a)
    from gbkfit.fitting.fitters.multistart import FitterMultiStart
    from gbkfit.fitting.fitters.scipy import FitterScipyLeastSquares
    (tmp_path / 'like.py').write_text(
        "import numpy as np\n"
        "def log_like(item, data, model, error, mask, params):\n"
        "    return -0.5 * np.sum(((model - data) / error) ** 2)\n")
    likelihood = LikelihoodUser.from_file(
        str(tmp_path / 'like.py'), 'log_like', 'log_likelihood')
    objective = mock_objective(DriverHost(), likelihood=likelihood)
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    fitter = FitterMultiStart(FitterScipyLeastSquares())
    assert fitter.info.needs == ('residuals',)
    with pytest.raises(ValueError, match="function of the log-likelihood"):
        fitter.fit(objective, params)


def test_multistart_runs_any_optimizer_with_its_options():
    # Each start keeps the options of the optimizer (here the sigma of
    # CMA-ES) at another initial value; samplers have no initial value
    pytest.importorskip('cma')
    from gbkfit.fitting import fitter_parser
    from gbkfit.fitting.fitters.cmaes import FitParamCMAES
    multistart = fitter_parser.load(dict(
        type='multistart', local=dict(type='cmaes')))
    assert multistart.fit_param_class() is FitParamCMAES
    start = FitParamCMAES(1, 0, 4, sigma=0.3).with_value(2.5)
    assert (start.value(), start.sigma(), start.maximum()) == (2.5, 0.3, 4)
    pytest.importorskip('dynesty')
    with pytest.raises(ValueError, match="must be an optimizer"):
        fitter_parser.load(dict(
            type='multistart', local=dict(type='dynesty.static')))


def test_fits_report_their_progress():
    # Every stage (the fit, then the uncertainty), at the end a final
    # report; the evaluations grow, the best never worsens; how far the
    # fitter is (the starts of multistart) grows to its end, and is not
    # of the uncertainty
    pytest.importorskip('lmfit')
    from gbkfit.fitting import fitter_parser
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    reports = []
    result = fitter_parser.load(dict(
        type='multistart', local=dict(type='scipy.least_squares'),
        nstarts=2)).fit(objective, params, [reports.append])
    stages = list(dict.fromkeys(report.stage for report in reports))
    assert stages == ['fit', 'uncertainty']
    done = [r.done for r in reports if r.stage == 'fit' and r.done is not None]
    assert done == sorted(done) and done[-1] == 2
    assert {(r.total, r.unit) for r in reports if r.done is not None} == {
        (2, 'starts')}
    assert all(r.done is None for r in reports if r.stage == 'uncertainty')
    assert reports[-1].final and not any(r.final for r in reports[:-1])
    assert reports[-1].nevals == result.nevals
    nevals = [report.nevals for report in reports]
    best = [report.best_chi2 for report in reports]
    assert nevals == sorted(nevals) and best == sorted(best, reverse=True)
    assert set(reports[-1].best) == set(result.best().free)
    # Of least squares without priors: the chi-square
    assert {report.merit for report in reports} == {'chi2'}


def test_observers_that_fail_are_dropped(caplog):
    # The fit goes on, and the other observers receive every report
    pytest.importorskip('lmfit')
    from gbkfit.fitting import fitter_parser
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties())
    reports = []

    def failing(progress):
        raise OSError("no space left on device")
    result = fitter_parser.load(dict(type='scipy.least_squares')).fit(
        objective, params, [failing, reports.append])
    assert result.best().chi2 < np.inf
    assert reports[-1].final
    failures = [record for record in caplog.records
                if 'progress observer failed' in record.message]
    assert len(failures) == 1


def test_summaries_show_the_free_elements_decoded():
    # Of a parameter with a mode (offsets: v[1] = v[0] + 5), the best
    # value of v[1] and its error, as the quantiles beside them, not
    # those of its coded offset
    from gbkfit.fitting.result import Covariance, FitResult, FitSolution
    covariance = Covariance(
        names=('v[0]', 'v[1]'), matrix=np.diag([0.25, 1.0]),
        std={'v[0]': 0.5, 'v[1]': 1.0},
        element_std={'v[0]': 0.5, 'v[1]': 1.25}, derived_std={}, rank=2,
        unconstrained=(), at_bounds=(), scaled=False)
    solution = FitSolution(
        free={'v[0]': 100.0, 'v[1]': 5.0},
        values={'v': np.array([100.0, 105.0])},
        elements={'v[0]': 100.0, 'v[1]': 105.0}, derived={}, chi2=10.0,
        nresiduals=12, nfitted=2, dof=10, reduced_chi2=1.0,
        log_likelihood=-5.0, log_prior=None, aic=14.0, bic=15.0, aicp=14.0,
        covariance=covariance, laplace=None)
    result = FitResult(
        fitter=dict(type='grid'), params=None, versions={},
        solutions=(solution,), posterior=None, evidence=None, nevals=1,
        time=1.0, success=True, message='', diagnostics={},
        units=dict(v='km / s'))
    line = next(line for line in result.summary().split('\n')
                if line.startswith('v[1] '))
    assert line.split()[1:] == ['105', '1.25', 'km', '/', 's']
    # The tables of samples have the units of their columns
    table = result._with_units(Table({'v[0]': [1.0]}))
    assert table['v[0]'].unit == 'km / s'


def test_a_result_reads_back_as_it_was_written(tmp_path):
    # Every part of a result, with an infinite error and a periodic
    # element (audit 2026-10-31 #44)
    from gbkfit import outputs
    from gbkfit.fitting.result import (
        Bootstrap, Covariance, Evidence, FitResult, FitSolution, FitWarning,
        Posterior)
    names = ('v[0]', 'v[1]', 'pa')
    periods = dict(pa=360.0)
    samples = np.random.default_rng(1).normal(size=(6, 3))
    covariance = Covariance(
        names=names, matrix=np.diag([0.25, 1.0, 4.0]),
        std={'v[0]': 0.5, 'v[1]': math.inf, 'pa': 2.0},
        element_std={'v[0]': 0.5, 'v[1]': math.inf, 'pa': 2.0},
        derived_std={'d': 0.1}, rank=2, unconstrained=('v[1]',),
        at_bounds=('pa',), scaled=True, improvable=0.01)
    solution = FitSolution(
        free={'v[0]': 100.0, 'v[1]': 5.0, 'pa': 30.0},
        values={'v': np.array([100.0, 105.0]), 'pa': 30.0},
        elements={'v[0]': 100.0, 'v[1]': 105.0, 'pa': 30.0},
        derived={'d': 1.0}, chi2=10.0, nresiduals=12, nfitted=3, dof=9,
        reduced_chi2=1.1, log_likelihood=-5.0, log_prior=-1.0, aic=16.0,
        bic=17.0, aicp=16.0, covariance=covariance,
        laplace=Posterior(names, samples, None, True, periods))
    result = FitResult(
        fitter=dict(type='emcee'), params=None, versions=dict(gbkfit='1'),
        solutions=(solution,),
        posterior=Posterior(names, samples, np.arange(1.0, 7.0), False,
                            periods),
        evidence=Evidence(-3.0, None), nevals=10, time=1.5, success=True,
        message='done', diagnostics=dict(acceptance=0.3),
        bootstrap=Bootstrap(
            names, samples, np.array([True] * 5 + [False]),
            ('refit 6 failed',), dict(nsamples=7), periods),
        units=dict(v='km / s'), periods=periods,
        warnings=(FitWarning('limits', 'at a limit: pa (max)', ('pa',)),))
    assert 'warning: at a limit: pa (max)' in result.summary()
    with outputs.create(str(tmp_path / 'run'), 'fit') as run:
        result.write(run)
    again = FitResult.read(outputs.open(str(tmp_path / 'run')))
    assert again.info() == result.info()
    assert again.warnings == result.warnings
    best = again.best()
    assert best.values.keys() == {'v', 'pa'}
    np.testing.assert_array_equal(best.values['v'], [100.0, 105.0])
    np.testing.assert_array_equal(best.covariance.matrix, covariance.matrix)
    np.testing.assert_array_equal(
        best.covariance.correlation, covariance.correlation)
    for read in (again.posterior, best.laplace, again.bootstrap):
        assert read.names == names and read.periods == periods
        np.testing.assert_array_equal(read.samples, samples)
    np.testing.assert_array_equal(
        again.posterior.weights, result.posterior.weights)
    np.testing.assert_array_equal(
        again.bootstrap.converged, result.bootstrap.converged)


def test_the_information_criteria_take_solved_values_by_their_likelihood():
    # A flux scale solved under a prior. Integrated: the log-likelihood
    # holds it (its Occam factor) and it does not count (the marginal
    # AIC and BIC). Profiled: it counts by its effective number, and the
    # residual of its prior is left out (the conditional AIC: the AICp)
    from gbkfit.fitting.fitters.grid import FitterGrid
    best = {}
    for likelihood in ('integrated', 'profiled'):
        mocked = mock_objective(
            DriverHost(), name='obs', flux_scale='one')
        plan = mocked.group_plan()
        params = ParamSpace.from_properties(plan.group().pdescs(), TRUE | dict(
            obs_flux_scale=dict(solve=dict(
                type='gauss', mean=1, std=0.1, min=0,
                likelihood=likelihood)),
            posa=dict(min=36, max=44, n=3)))
        best[likelihood] = FitterGrid().fit(
            Objective(plan, mocked.likelihoods(), params.solves()), params).best()
    integrated, profiled = best['integrated'], best['profiled']
    ln_n = np.log(integrated.nresiduals)
    assert integrated.aic == pytest.approx(-2 * integrated.log_likelihood + 2)
    assert integrated.bic == pytest.approx(
        -2 * integrated.log_likelihood + ln_n)
    assert profiled.aic == pytest.approx(profiled.aicp)
    assert profiled.bic == pytest.approx(
        profiled.aicp + profiled.nfitted * (ln_n - 2))


def test_periodic_elements_are_summarised_on_the_circle():
    # A posa near 0: samples near 0 and 360 had a median near 180 and a
    # 68% range over the circle, refits at 1 and 359 a std of ~180;
    # audit 2026-10-31 #40
    from gbkfit.fitting.result import Bootstrap, Posterior
    rng = np.random.default_rng(1)
    posa = np.mod(rng.normal(2, 3, 4000), 360)
    samples = np.column_stack([posa, posa])
    posterior = Posterior(
        ('posa', 'x'), samples, None, False, periods=dict(posa=360))
    low, median, high = posterior.summary()['posa']
    assert median == pytest.approx(362, abs=0.3)
    assert high - low == pytest.approx(6, abs=0.5)
    # The same samples taken as linear: a range over the circle
    low, _, high = posterior.summary()['x']
    assert high - low > 300
    refits = Bootstrap(
        ('posa',), np.array([[1.0], [359.0]]), np.ones(2, bool), (), {},
        periods=dict(posa=360))
    assert refits.std()['posa'] == pytest.approx(1, rel=1e-3)


def test_the_bootstrap_std_of_a_value_missing_in_a_refit():
    # Of the refits that have it; it was NaN: audit 2026-10-31 #78
    from gbkfit.fitting.result import Bootstrap
    refits = Bootstrap(
        ('a', 'v'), np.array([[1.0, 2.0], [2.0, np.nan], [3.0, 4.0]]),
        np.ones(3, bool), (), {})
    assert refits.std() == pytest.approx(dict(a=1.0, v=np.sqrt(2)))


def test_samples_without_rows_are_summarised_as_nan():
    # Laplace samples that all fell outside the bounds: the summary
    # failed to reshape them, and the fit failed to write its result
    # after 67 minutes; TNG 371330, 2026-11-02
    from gbkfit.fitting.result import Posterior
    posterior = Posterior(
        ('posa', 'x'), np.empty((0, 2)), None, False, periods=dict(posa=360))
    summary = posterior.summary()
    assert set(summary) == {'posa', 'x'}
    assert all(np.isnan(v) for values in summary.values() for v in values)


# Each fitter, with the options of a short run and a seed, the library
# it needs (None: none), and whether it samples (its free values with
# priors, at the truth) or minimises (with bounds). The grid draws no
# random numbers (its points are fixed), and DNest4 is checked in
# test_fitter_dnest4.py
SEEDED = [
    (dict(type='cmaes', maxfevals=150, seed=3), 'cma', False),
    (dict(type='dynesty.static', nlive=25, maxcall=400, seed=3),
     'dynesty', True),
    (dict(type='dynesty.dynamic', nlive=25, maxcall=400, seed=3),
     'dynesty', True),
    (dict(type='emcee', nwalkers=16, nsteps=5, seed=3), 'emcee', True),
    (dict(type='multistart', nstarts=3, seed=3,
          local=dict(type='scipy.least_squares')), None, False),
    # Its networks take some 15 s to train
    pytest.param(dict(type='nautilus', n_live=40, n_like_max=500, seed=3),
                 'nautilus', True, marks=pytest.mark.slow, id='nautilus'),
    (dict(type='scipy.least_squares', seed=3), None, False),
    (dict(type='lmfit.least_squares', seed=3), 'lmfit', False),
    (dict(type='ultranest', min_num_live_points=25, max_ncalls=400,
          seed=3), 'ultranest', True),
    (dict(type='zeus', nwalkers=16, nsteps=5, seed=3), 'zeus', True),
]


@pytest.mark.parametrize('fitter, library, samples', [
    case if isinstance(case, type(pytest.param())) else pytest.param(
        *case, id=case[0]['type'])
    for case in SEEDED])
def test_a_fit_of_a_seed_gives_the_same_result_again(fitter, library, samples):
    # Of the same seed, the same best values and posterior samples, to
    # the last bit: what a change of the library that must not change
    # fits is checked against (the samplers of other libraries change
    # their draws with their versions, so these compare two runs, not
    # stored values)
    if library is not None:
        pytest.importorskip(library)
    from gbkfit.fitting import fitter_parser
    objective = mock_objective(DriverHost())
    if samples:
        properties = prior_properties(10)
        for name in properties:
            properties[name] |= dict(value=TRUE[name], width=1e-3)
    else:
        properties = bounded_properties()
    params = ParamSpace.from_properties(objective.pdescs(), properties)
    first, second = (
        fitter_parser.load(fitter).fit(objective, params) for _ in range(2))
    assert first.best().elements == second.best().elements
    if first.posterior is not None:
        np.testing.assert_array_equal(
            first.posterior.samples, second.posterior.samples)


# Code review 2026-12 (parallel pass)


def _interrupted(copy, item):
    """A function whose process gets the interrupt of a terminal."""
    os.kill(os.getpid(), signal.SIGINT)
    time.sleep(0.1)
    return item


def _run_for(seconds, item, control):
    """Return item after some seconds, or raise Stopped once stopped."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if control.stopped():
            raise Stopped("stopped")
        time.sleep(0.01)
    return item


def _running_a_second(copy, item, control):
    """A sub-fit that runs for a second."""
    return _run_for(1, item, control)


def _failing_at_one(copy, item, control):
    """A sub-fit of a bug at item 1, the others running for 3 s."""
    if item == 1:
        raise ValueError("a bug")
    return _run_for(3, item, control)


class _Alarm(Exception):
    """The error of an alarm in the thread that waits for workers."""


def test_worker_processes_leave_interrupts_to_the_program():
    # Ctrl-C reaches every process of the group of the terminal: the
    # workers raised KeyboardInterrupt as the result of their function
    driver = DriverHost()
    with two_workers('processes', driver).start(
            mock_objective(driver)) as pool:
        try:
            assert pool.map(_interrupted, [1, 2]) == [1, 2]
        except KeyboardInterrupt:
            pytest.fail("a worker process took the interrupt")


def test_a_worker_process_raises_the_error_of_its_copy(monkeypatch):
    # Its initializer raised it, which only broke the pool, without a
    # word of why. Run here: its process limits are not this one's
    from gbkfit.parallel import processes
    from gbkfit.parallel._workers import CopyParts
    monkeypatch.setattr(processes.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(
        processes.threadpoolctl, 'threadpool_limits', lambda threads: None)
    monkeypatch.setattr(processes, '_process_copy', None, raising=False)
    processes._start_process(
        CopyParts(None, {}, None), ((), ()), 1, threading.Event())
    with pytest.raises(AttributeError, match="group"):
        processes._run_in_process(_interrupted, [1])


def test_an_error_of_the_waiting_thread_stops_the_workers():
    # E.g. KeyboardInterrupt: it came once every item had run, here 8 s
    def alarm(signum, frame):
        raise _Alarm()
    driver = DriverHost()
    previous = signal.signal(signal.SIGALRM, alarm)
    try:
        with two_workers('threads', driver).start(
                mock_objective(driver)) as pool:
            begin = time.perf_counter()
            signal.setitimer(signal.ITIMER_REAL, 0.3)
            with pytest.raises(_Alarm):
                pool.map_lazily(_running_a_second, lambda i: i, 8)
            assert time.perf_counter() - begin < 2.5
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def test_a_bug_in_an_item_stops_the_items_running():
    # The item of the other worker ran to its end (3 s); the error is
    # the bug, not the Stopped of the item that it stopped
    driver = DriverHost()
    with two_workers('processes', driver).start(
            mock_objective(driver)) as pool:
        # The processes start
        assert pool.map_lazily(_running_a_second, lambda i: i, 2) == [0, 1]
        begin = time.perf_counter()
        with pytest.raises(ValueError, match="a bug"):
            pool.map_lazily(_failing_at_one, lambda i: i, 2)
        assert time.perf_counter() - begin < 2


def test_a_pool_closes_every_worker_when_one_fails_to():
    # It stopped at the first that raised
    closed = []

    class Failing(WorkersThreads):
        def launch(self, objective, placements):
            workers = super().launch(objective, placements)
            for k, worker in enumerate(workers):
                worker.close = closing(k, worker.close)
            return workers

    def closing(k, close):
        def close_and_record():
            closed.append(k)
            close()
            if k == 0:
                raise RuntimeError("cannot close")
        return close_and_record
    driver = DriverHost()
    pool = Failing([driver, driver]).start(mock_objective(driver))
    assert pool.map(lambda copy, item: item, [1, 2]) == [1, 2]
    with pytest.raises(RuntimeError, match="cannot close"):
        pool.close()
    assert closed == [0, 1]
