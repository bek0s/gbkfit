"""
Tests for the fitters that find the best point: least squares, CMA-ES
and grids.
"""

import importlib
import logging
import math
import warnings

import numpy as np
import pytest

from gbkfit.control import Stopped
from gbkfit.driver import DriverHost
from gbkfit.fitting import (
    EvaluationLog, FitProblem, UncertaintyOptions, fitter_parser,
    read_evaluations)
from gbkfit.fitting.base import NoSolutionError
from gbkfit.fitting.fitparams import FitParamLeastSquares
from gbkfit.fitting.fitters._detail import LeastSquaresFunctions, inside_bounds
from gbkfit.fitting.fitters.cmaes import FitterCMAES
from gbkfit.fitting.fitters.grid import FitParamGrid, FitterGrid
from gbkfit.fitting.fitters.lmfit import FitterLMFitLeastSquares
from gbkfit.fitting.fitters.multistart import FitterMultiStart
from gbkfit.fitting.fitters.scipy import FitterScipyLeastSquares
from gbkfit.fitting.uncertainty import jacobian
from gbkfit.objective import FittedNoise, LikelihoodGauss, Merits, Objective
from gbkfit.params import (
    FreeElement, ModelEvaluationError, ParamEvaluationError, ParamScalarDesc,
    ParamSpace, PriorGauss, PriorUniform)
from support.fits import (
    START, TRUE, StopAfter, bounded_properties, mock_fit, mock_objective,
    prior_properties)


def test_lmfit_recovers_the_parameters_and_their_errors(driver):
    pytest.importorskip('lmfit')
    objective, params = mock_fit(bounded_properties(), driver)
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
    objective, params = mock_fit(bounded_properties())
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
    objective, params = mock_fit(bounded_properties())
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
    lower = np.array([0.0, 0.0, -np.inf, -np.inf])
    upper = np.array([1.0, 0.1, np.inf, 5.0])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        x = inside_bounds(np.array([0.0, 0.0, 3.0, 5.0]), lower, upper,
                          np.full(4, 0.1))
    np.testing.assert_allclose(x, [0.1, 0.05, 3.0, 4.9])


def test_minpack_refuses_points_the_objective_cannot_evaluate():
    # It cannot take residuals that are not finite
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


def test_lmfit_says_why_leastsq_stopped():
    # lmfit reported every MINPACK convergence as 'Fit succeeded.' (also
    # when no step was accepted), and a run stopped by max_nfev as
    # 'Tolerance seems to be too small.'
    pytest.importorskip('lmfit')
    objective, params = mock_fit(bounded_properties())
    converged = FitterLMFitLeastSquares().fit(objective, params)
    assert converged.success
    assert 'relative' in converged.message or 'cosine' in converged.message
    stopped = FitterLMFitLeastSquares(max_nfev=3).fit(objective, params)
    assert not stopped.success
    assert stopped.message == \
        'Fit aborted: number of function evaluations > 3'


def prior_of_the_element(prior):
    """The properties of the parameters, with the prior of incl."""
    properties = bounded_properties()
    properties['incl']['prior'] = prior
    return dict(properties=properties)


def prior_on_an_expression(prior):
    """The properties, and the prior of the expression 'incl'."""
    return dict(
        properties=bounded_properties(), priors=[prior | dict(expr='incl')])


def prior_on_a_derived_value(prior):
    """The properties, and the prior of a derived value, incl."""
    return dict(
        properties=bounded_properties(), priors=[prior | dict(expr='i')],
        derived=dict(i='incl'))


@pytest.mark.parametrize('with_prior', [
    prior_of_the_element, prior_on_an_expression, prior_on_a_derived_value])
@pytest.mark.parametrize('fitter', [
    dict(type='lmfit.least_squares'), dict(type='cmaes')])
def test_optimizers_with_a_gaussian_prior_find_the_maximum_a_posteriori(
        fitter, with_prior):
    # The data give incl = x +- s; a Gaussian prior as wide, two errors
    # above, moves it halfway, with an error of s / sqrt(2). The chi2 of
    # the solution is that of the data.
    pytest.importorskip('cma')
    pytest.importorskip('lmfit')
    objective, params = mock_fit(bounded_properties())
    alone = FitterLMFitLeastSquares().fit(objective, params).best()
    x, s = alone.free['incl'], alone.covariance.std['incl']
    params = ParamSpace.from_properties(
        objective.pdescs(),
        **with_prior(dict(type='gauss', mean=x + 2 * s, std=s)))
    best = fitter_parser.load(fitter).fit(objective, params).best()
    assert best.free['incl'] == pytest.approx(x + s, abs=0.1 * s)
    assert best.covariance.std['incl'] == pytest.approx(
        s / np.sqrt(2), rel=0.05)
    assert best.chi2 > alone.chi2
    log_prior = -((best.free['incl'] - (x + 2 * s)) / s) ** 2 / 2
    if with_prior is prior_of_the_element:
        # A prior on an expression is known up to a constant
        log_prior -= np.log(s * np.sqrt(2 * np.pi))
    assert best.log_prior == pytest.approx(log_prior)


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
    objective, params = mock_fit(bounded_properties())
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


def test_a_least_squares_fit_logs_its_evaluations_and_resumes_anew(
        tmp_path):
    # Without their residuals: a fit that resumes starts again, and
    # writes the log anew
    objective, params = mock_fit(bounded_properties())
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


def test_cmaes_leaves_the_global_random_numbers_alone():
    # pycma seeds NumPy's global random numbers
    pytest.importorskip('cma')
    objective, params = mock_fit(bounded_properties())
    np.random.seed(7)
    expected = np.random.random()
    np.random.seed(7)
    FitterCMAES(maxfevals=30).fit(objective, params)
    assert np.random.random() == expected


def test_a_grid_maps_the_chi2_of_two_free_elements():
    # The others fixed at the truth, which is on the grid: its lowest
    # point, to the noise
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


def test_a_least_squares_fit_reports_the_models_of_its_steps():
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
    objective = mock_objective(DriverHost())
    properties = TRUE | dict(
        posa=dict(min=36, max=44, n=9), incl=dict(min=50, max=60, n=11))
    params = ParamSpace.from_properties(
        objective.pdescs(), properties, priors=[
            dict(type='gauss', expr='posa', mean=36, std=0.01)])
    result = FitterGrid().fit(objective, params)
    assert result.best().free['posa'] == 36


def test_a_stopped_grid_keeps_the_points_it_evaluated():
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
    with pytest.raises(ValueError, match="at least 2"):
        FitParamGrid(0, 1, 1)


def test_optimizers_of_the_aicp_minimise_it():
    # A flux scale solved under a prior: the AICp is not the chi-square.
    # A grid of merit 'aicp' maps it; its best solution reports it with
    # twice the free element, and has no covariance (the AICp is not a
    # likelihood)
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
    element = FreeElement.load(dict(
        value=1.0, min=0, max=3, prior=dict(type='gauss', mean=1, std=0.5)))
    assert FitParamLeastSquares.of(element, {}).prior().has_residual()
    with pytest.raises(ValueError, match="least squares cannot take"):
        FitParamLeastSquares.of(FreeElement.load(dict(
            value=2, prior=dict(type='log_uniform', min=1, max=10))), {})


@pytest.mark.parametrize('fitter', [
    dict(type='scipy.least_squares', method='trf'),
    dict(type='scipy.least_squares', method='lm'),
    dict(type='lmfit.least_squares', method='least_squares'),
    dict(type='cmaes')])
def test_fitters_find_the_minimum_of_lmfit(driver, fitter):
    # xpos and ypos start at 0, where scipy's own finite differences
    # take a step for float64 (1.5e-8), too small for float32 models:
    # they never moved. ('lm' takes no bounds: the fitter maps them, as
    # lmfit does.)
    pytest.importorskip('cma')
    pytest.importorskip('lmfit')
    objective, params = mock_fit(bounded_properties(), driver)
    local = FitterLMFitLeastSquares().fit(objective, params).best()
    result = fitter_parser.load(fitter).fit(objective, params)
    assert result.success
    assert result.best().chi2 == pytest.approx(local.chi2, rel=1e-6)


def test_cmaes_gives_the_minimum_of_its_own_run():
    # Two runs on one problem (as multistart makes them): the second, in
    # bounds of posa without a minimum (the minima are at 40 and 220),
    # gives its own best point, within them, not the minimum of the
    # first
    pytest.importorskip('cma')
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
    objective, params = mock_fit(bounded_properties())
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
    objective = mock_objective(DriverHost())
    assert objective.pdescs()['rpt_s'].valid_range().min_exclusive
    params = ParamSpace.from_properties(
        objective.pdescs(),
        bounded_properties() | dict(rpt_s=dict(value=START['rpt_s'][0])))
    result = fitter_parser.load(fitter).fit(objective, params)
    assert result.best().free['rpt_s'] == pytest.approx(TRUE['rpt_s'], rel=0.05)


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
    objective = mock_objective(DriverHost())
    if samples:
        properties = prior_properties()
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
