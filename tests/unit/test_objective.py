"""
Tests for the objective: the totals that the fitters use agree with the
residuals, and the residuals are new arrays.
"""

import concurrent.futures
import time

import numpy as np
import pytest
import scipy.optimize
import scipy.special

from gbkfit.dataset import Data, DatasetPixelBrightness, DatasetPixelMoments
from gbkfit.driver import DriverHost
from gbkfit.grid import SpectralAxis
from gbkfit.model import galaxy_parser
from gbkfit.objective import (
    FittedNoise, LikelihoodGauss, Likelihoods, Objective, UpperLimit)
from gbkfit.observation import (
    ObservationGroup, ObservationPixelBrightness, ObservationPixelMoments,
    observation_parser)
from gbkfit.params import (
    ParamSpace, SolveGauss, solve_together, solve_together_rows)


GALAXY = dict(components=[dict(
    type='continuum_thin_disk', loose=False, tilted=False,
    rnodes=list(range(0, 14)),
    rptraits=dict(type='exponential'))])

PROPERTIES = dict(xpos=0.0, ypos=0.0, posa=50, incl=60, rpt_a=1, rpt_s=2)


def make_objective(
        driver, data, likelihood=None, name=None, footprint=None, **values):
    """
    The objective of an observation of the given name under a likelihood
    (Gaussian by default), of data where the instrument looked
    (footprint; by default, everywhere), and the values of the
    parameters (PROPERTIES and the given values).
    """
    dataset = DatasetPixelBrightness(data, footprint=footprint)
    observation = ObservationPixelBrightness.from_data(
        dataset, name=name)
    group = ObservationGroup(galaxy_parser.load(GALAXY), observation)
    likelihoods = Likelihoods(group, [dataset], likelihood)
    params = ParamSpace.from_properties(
        group.pdescs() | likelihoods.pdescs(), PROPERTIES | values).evaluate()
    return Objective(group.plan(driver), likelihoods), params


def test_totals_agree_with_the_residuals(driver):
    rng = np.random.default_rng(1)
    data = Data(rng.normal(0.1, 1, (24, 32)), error=np.full((24, 32), 0.5))
    objective, params = make_objective(
        driver, data, LikelihoodGauss(weights=2.0))
    residuals = objective.residuals(params)
    assert residuals.dtype == np.float64
    assert objective.chi2(params) == pytest.approx(
        np.sum(residuals ** 2), rel=1e-5)
    assert objective.log_likelihood(params) == pytest.approx(
        -0.5 * objective.chi2(params))
    # Nothing solved: the AICp is the chi-square
    chi2, _, aicp = objective.merits(params)
    assert aicp == chi2


def test_what_is_returned_on_the_host_is_the_callers(driver):
    # New arrays on every call: a later evaluation leaves those of an
    # earlier one as they were; the memory on the devices is lent
    rng = np.random.default_rng(1)
    data = Data(rng.normal(0.1, 1, (24, 32)), error=np.full((24, 32), 0.5))
    objective, params = make_objective(driver, data)
    moved = params | dict(posa=params['posa'] + 40)
    plan = objective.group_plan()
    results = [
        lambda values: plan.model_h(values)[0]['brightness'].data,
        lambda values: objective.model_h(values)[0]['brightness'].data,
        lambda values: objective.residual_vector_h(values)[0],
        lambda values: objective.residual_nddata_h(values)[0]['brightness']]
    for result in results:
        first = result(params)
        kept = first.copy()
        second = result(moved)
        assert not np.array_equal(second, kept)
        np.testing.assert_array_equal(first, kept)


def test_the_log_likelihoods_of_the_points_sum_to_it(driver):
    # And the samples of a fit give them, one evaluation each; not yet
    # with a fitted noise
    from gbkfit.fitting import pointwise_log_likelihoods
    # The points the data mask are no points: LOO and WAIC count them
    rng = np.random.default_rng(1)
    data = Data(
        rng.normal(0.1, 1, (24, 32)), error=np.full((24, 32), 0.5),
        mask=rng.random((24, 32)) < 0.5)
    objective, params = make_objective(
        driver, data, LikelihoodGauss(weights=2.0))
    pointwise = objective.pointwise_log_likelihood(params)
    assert pointwise.sum() == pytest.approx(
        objective.log_likelihood(params), rel=1e-5)
    assert len(pointwise) == objective.nresiduals() \
        == np.count_nonzero(data.mask())
    space = ParamSpace.from_properties(objective.pdescs(), PROPERTIES | dict(
        rpt_a=dict(min=0, max=2)))
    lls = pointwise_log_likelihoods(objective, space, [[1.0], [0.5]])
    assert lls.shape == (2, len(pointwise))
    np.testing.assert_allclose(lls[0], pointwise, rtol=1e-6)
    noise = dict(brightness=FittedNoise(scale=True, scale_min=0.1))
    objective, params = make_objective(
        driver, data, LikelihoodGauss(fitted_noise=noise), 'obs',
        obs_noise_scale_brightness=1.0)
    with pytest.raises(NotImplementedError, match="fitted noise"):
        objective.pointwise_log_likelihood(params)


def test_prior_predictive_checks_tell_priors_that_reach_the_data(driver):
    # Data of the model at rpt_a = 1 with noise: priors about it predict
    # them (most within the 5-95 band); priors far from it do not (the
    # faint pixels, about 0 in every model, stay within the band)
    from gbkfit.fitting import prior_predictive
    rng = np.random.default_rng(5)
    empty, values = make_objective(driver, Data(np.zeros((24, 32))))
    model = empty.group_plan().model_h(values)[0]['brightness'].data
    error = np.full(model.shape, 0.01 * model.max())
    data = Data(model + rng.normal(0, 1, model.shape) * error, error=error)
    objective, _ = make_objective(driver, data)
    near = ParamSpace.from_properties(objective.pdescs(), PROPERTIES | dict(
        rpt_a=dict(min=0.98, max=1.02)))
    far = ParamSpace.from_properties(objective.pdescs(), PROPERTIES | dict(
        rpt_a=dict(min=3, max=4)))
    good = prior_predictive(objective, near, ndraws=40, seed=1)
    bad = prior_predictive(objective, far, ndraws=40, seed=1)
    assert good.coverage[0]['brightness'] > 0.85
    assert bad.coverage[0]['brightness'] \
        < good.coverage[0]['brightness'] - 0.2
    assert np.median(bad.chi2) > 100 * np.median(good.chi2)


def test_a_prior_predictive_check_leaves_out_draws_whose_model_fails(
        driver, monkeypatch):
    # As a fit leaves out the points where the model or a solve fails
    from gbkfit.fitting import prior_predictive
    from gbkfit.params import ModelEvaluationError
    data = Data(np.ones((24, 32)), error=np.full((24, 32), 0.1))
    objective, _ = make_objective(driver, data)
    space = ParamSpace.from_properties(objective.pdescs(), PROPERTIES | dict(
        rpt_a=dict(min=0.5, max=1.5)))
    evaluate = objective.evaluate
    calls = []

    def failing(values):
        calls.append(None)
        if len(calls) % 2:
            raise ModelEvaluationError("the model failed")
        return evaluate(values)
    monkeypatch.setattr(objective, 'evaluate', failing)
    check = prior_predictive(objective, space, ndraws=10, seed=1)
    assert np.isinf(check.chi2[::2]).all()
    assert np.isfinite(check.chi2[1::2]).all()


def test_residuals_are_a_new_array_on_every_call(driver):
    # scipy's least_squares keeps the arrays of earlier calls
    data = Data(np.ones((24, 32)))
    objective, params = make_objective(driver, data)
    first = objective.residuals(params)
    second = objective.residuals(params)
    assert first is not second
    assert not np.shares_memory(first, second)
    np.testing.assert_array_equal(first, second)


def test_objectives_evaluate_in_several_threads_at_once(driver):
    # As copies of an objective on several devices do; here they share
    # one
    data = Data(np.random.default_rng(2).normal(0.1, 1, (24, 32)))
    (objective1, params), (objective2, _) = \
        make_objective(driver, data), make_objective(driver, data)
    points = [params | dict(incl=incl) for incl in (30, 45, 60, 75)]
    expected = [objective1.residuals(point) for point in points]

    def evaluate(objective):
        return [objective.residuals(point) for point in points]

    with concurrent.futures.ThreadPoolExecutor(2) as executor:
        results = list(executor.map(evaluate, [objective1, objective2]))
    for residuals in results:
        for got, want in zip(residuals, expected):
            np.testing.assert_array_equal(got, want)


def test_one_objective_evaluates_in_two_threads_at_once(
        driver, monkeypatch):
    # As emcee with a pool of threads over its log-likelihood does: the
    # merits were read after the lock, and mixed two evaluations (here
    # with the time between the residuals and their sum made longer)
    from gbkfit.objective import ComparisonGauss
    chi2 = ComparisonGauss.chi2

    def slow_chi2(self):
        time.sleep(0.002)
        return chi2(self)
    monkeypatch.setattr(ComparisonGauss, 'chi2', slow_chi2)
    rng = np.random.default_rng(2)
    data = Data(rng.normal(0.1, 1, (24, 32)), error=np.full((24, 32), 0.5))
    objective, params = make_objective(driver, data)
    points = [params | dict(incl=incl) for incl in (30, 45, 60, 75)] * 5
    expected = [objective.chi2(point) for point in points]

    def evaluate(indices):
        return [(k, objective.chi2(points[k])) for k in indices]

    halves = [range(0, len(points), 2), range(1, len(points), 2)]
    with concurrent.futures.ThreadPoolExecutor(2) as executor:
        results = [r for half in executor.map(evaluate, halves) for r in half]
    assert [chi2 for _, chi2 in sorted(results)] == pytest.approx(
        expected, rel=1e-9)


def test_copies_with_other_data_evaluate_in_two_threads_at_once(driver):
    # They share the plans of the models and their memory, and so their
    # lock: each evaluation, from the models to the residuals, is whole
    rng = np.random.default_rng(4)
    objective, params = make_objective(
        driver, Data(rng.normal(0.1, 1, (24, 32))))
    other = objective.datasets()[0].with_data(
        dict(brightness=rng.normal(0.1, 1, (24, 32))))
    copy = objective.with_datasets([other])
    assert copy.group_plan().lock() is objective.group_plan().lock()
    # Without it, a few of 20 points mix the models of the two
    points = [params | dict(incl=incl) for incl in (30, 45, 60, 75)] * 5

    def evaluate(objective_):
        return [objective_.residuals(point) for point in points]
    expected = [evaluate(objective), evaluate(copy)]
    with concurrent.futures.ThreadPoolExecutor(2) as executor:
        results = list(executor.map(evaluate, [objective, copy]))
    for residuals, wanted in zip(results, expected):
        for got, want in zip(residuals, wanted):
            np.testing.assert_array_equal(got, want)


def test_a_copy_on_another_driver_gives_the_same_values(driver):
    data = Data(np.random.default_rng(3).normal(0.1, 1, (24, 32)))
    objective, params = make_objective(DriverHost(), data)
    copy = Objective(
        objective.group().plan(driver), objective.likelihoods(),
        objective.solves())
    assert copy.group_plan().observation_drivers() == (driver,)
    assert copy.datasets()[0] is objective.datasets()[0]
    assert copy.chi2(params) == pytest.approx(
        objective.chi2(params), rel=1e-5)


def test_masked_values_do_not_count(driver):
    mask = np.ones((24, 32))
    mask[:5] = 0
    data = Data(np.ones((24, 32)), mask=mask)
    objective, params = make_objective(driver, data)
    assert objective.nresiduals() == 24 * 32 - 5 * 32
    assert objective.nindependent() == objective.nresiduals()
    residuals = objective.residuals(params).reshape(24, 32)
    np.testing.assert_array_equal(residuals[:5], 0)


def test_solvers_get_the_residuals_that_count_only(driver):
    # Those of the masked values, always 0, are left out: the rows of
    # the Jacobian of a masked cube would be mostly zeros
    mask = np.ones((24, 32))
    mask[:5] = 0
    mask[:, -3:] = 0
    data = Data(np.ones((24, 32)), mask=mask)
    objective, params = make_objective(driver, data)
    full = objective.residuals(params).reshape(24, 32)
    counted = objective.residuals(params, counted_only=True)
    np.testing.assert_array_equal(counted, full[5:, :-3].ravel())
    assert counted.size == objective.nresiduals()
    residuals, merits = objective.residuals_and_merits(
        params, counted_only=True)
    np.testing.assert_array_equal(residuals, counted)
    assert merits.chi2 == pytest.approx(np.sum(counted ** 2), rel=1e-6)
    np.testing.assert_allclose(
        objective.pointwise_log_likelihood(params), -0.5 * counted ** 2)


def test_masked_values_with_an_upper_limit_are_non_detections(driver):
    # Below the limit L, of noise e: -2 log Phi((L - model) / e) each,
    # and they count as residuals
    mask = np.ones((24, 32))
    mask[:, :8] = 0
    data = Data(
        np.full((24, 32), 0.1), mask=mask, error=np.full((24, 32), 0.5))
    objective, params = make_objective(
        driver, data, LikelihoodGauss(
            upper_limits=dict(brightness=UpperLimit(limit=0.01, error=0.2))))
    model = objective.group_plan().model_h(params)[0]['brightness'].data
    residuals = objective.residuals(params).reshape(24, 32)
    z = (0.01 - model[:, :8].astype(float)) / 0.2
    np.testing.assert_allclose(
        residuals[:, :8], np.sqrt(-2 * scipy.special.log_ndtr(z)),
        rtol=1e-5, atol=1e-7)
    assert objective.nresiduals() == 24 * 32
    # They are censored: apart in the reduced chi-square of a fit
    objective.evaluate(params)
    assert objective.ncensored() == 24 * 8
    assert objective.censored_chi2() == pytest.approx(
        np.sum(-2 * scipy.special.log_ndtr(z)), rel=1e-5)


def test_upper_limits_count_within_their_footprint(driver):
    # The masked values outside the footprint of their dataset (e.g. the
    # corners of the field of an IFU, never observed) count nothing
    mask = np.ones((24, 32))
    mask[:, :8] = 0
    footprint = np.ones((24, 32))
    footprint[:, :4] = 0
    limits = dict(brightness=UpperLimit(limit=0.01, error=0.2))
    data = Data(
        np.full((24, 32), 0.1), mask=mask, error=np.full((24, 32), 0.5))
    objective, params = make_objective(
        driver, data, LikelihoodGauss(upper_limits=limits),
        footprint=footprint)
    residuals = objective.residuals(params).reshape(24, 32)
    np.testing.assert_array_equal(residuals[:, :4], 0)
    assert np.all(residuals[:, 4:8] > 0)
    assert objective.nresiduals() == 24 * 28
    # Values outside it are masked: nothing was observed there
    outside = DatasetPixelBrightness(
        Data(np.ones((2, 2))), footprint=np.array([[1, 0], [1, 1]]))
    np.testing.assert_array_equal(
        outside['brightness'].mask(), [[1, 0], [1, 1]])


def test_a_fitted_noise_is_exact_to_a_constant(driver):
    # -2 log L = sum ((m - d) / s)^2 + sum log s^2, s = sqrt((f e)^2 +
    # j^2): the residuals of the data are over s, and the noise
    # residual, last, holds the rest, to a constant (the same at every f
    # and j)
    rng = np.random.default_rng(4)
    error = rng.uniform(0.2, 0.6, (24, 32))
    data = Data(rng.normal(0.1, 1, (24, 32)), error=error)
    noise = dict(brightness=FittedNoise(scale=True, scale_min=0.1, jitter=True))
    objective, params = make_objective(
        driver, data, LikelihoodGauss(fitted_noise=noise), 'obs',
        obs_noise_scale_brightness=1.0, obs_noise_jitter_brightness=0.0)
    model = objective.group_plan().model_h(params)[0]['brightness'].data
    offsets = []
    for f, j in [(1.0, 0.0), (1.7, 0.3), (0.6, 1.2)]:
        point = params | dict(
            obs_noise_scale_brightness=f, obs_noise_jitter_brightness=j)
        sigma = np.hypot(f * error, j)
        residuals = objective.residuals(point)
        np.testing.assert_allclose(
            residuals[:-1].reshape(24, 32), (model - data.data()) / sigma,
            rtol=1e-5, atol=1e-6)
        evaluation = objective.evaluate(point)
        chi2 = evaluation.merits.chi2
        assert chi2 == pytest.approx(np.sum(residuals ** 2), rel=1e-6)
        assert evaluation.noise_chi2 == pytest.approx(residuals[-1] ** 2)
        offsets.append(chi2 - np.sum(
            ((model - data.data()) / sigma) ** 2 + np.log(sigma ** 2)))
    np.testing.assert_allclose(offsets, offsets[0], atol=1e-3)


@pytest.mark.parametrize('noise, name, error, message', [
    (dict(brightness=FittedNoise(scale=True, scale_min=0.1)), None, None,
     "needs a name"),
    (dict(moment1=FittedNoise(jitter=True)), 'obs', None, "does not have"),
    (dict(brightness=FittedNoise(scale=True, scale_min=0.1, jitter=True)),
     'obs', 0.5, "cannot both be fitted"),
    (dict(brightness=FittedNoise(scale=True)), 'obs', None, "scale_min"),
    (dict(brightness=FittedNoise(jitter=True, scale_min=0.1)), 'obs', None,
     "scale_min"),
    (dict(brightness=FittedNoise(scale=False)), 'obs', None, "fit its scale"),
])
def test_fitted_noise_options_are_checked(noise, name, error, message):
    errors = None if error is None else np.full((24, 32), error)
    data = Data(np.ones((24, 32)), error=errors)
    with pytest.raises(ValueError, match=message):
        make_objective(
            DriverHost(), data, LikelihoodGauss(fitted_noise=noise), name)


def test_a_fitted_noise_has_parameters_of_the_observation():
    noise = dict(brightness=FittedNoise(scale=True, scale_min=0.1, jitter=True))
    likelihood = LikelihoodGauss(fitted_noise=noise)
    data = Data(np.ones((24, 32)), error=np.linspace(0.1, 1, 768).reshape(
        24, 32))
    objective, _ = make_objective(
        DriverHost(), data, likelihood, 'obs',
        obs_noise_scale_brightness=1.0, obs_noise_jitter_brightness=0.0)
    pdescs = objective.pdescs()
    assert pdescs['obs_noise_scale_brightness'].valid_range().min == 0.1
    assert pdescs['obs_noise_jitter_brightness'].valid_range().min == 0
    assert likelihood.dump()['fitted_noise'] == dict(
        brightness=dict(scale=True, scale_min=0.1, jitter=True))
    assert LikelihoodGauss.load({
        k: v for k, v in likelihood.dump().items() if k != 'type'}).dump() \
        == likelihood.dump()


def test_an_objective_needs_an_observation_with_data(driver):
    observation = ObservationPixelBrightness(size=(32, 24))
    group = ObservationGroup(galaxy_parser.load(GALAXY), observation)
    with pytest.raises(ValueError, match="no observation has data"):
        Objective(group.plan(driver), Likelihoods(group))


def test_an_objective_compares_the_observations_with_data(driver):
    # And evaluates the others alongside: their models are those of the
    # same values, but compare nothing
    rng = np.random.default_rng(2)
    data = Data(rng.normal(0.1, 1, (24, 32)), error=np.full((24, 32), 0.5))
    dataset = DatasetPixelBrightness(data)
    observations = [
        ObservationPixelBrightness(size=(32, 24), name='band'),
        ObservationPixelBrightness.from_data(dataset, name='image')]
    group = ObservationGroup(galaxy_parser.load(GALAXY), observations)
    alone, params = make_objective(driver, data, name='image')
    objective = Objective(
        group.plan(driver), Likelihoods(group, [None, dataset]))
    assert objective.observations() == (1,)
    assert objective.datasets() == (dataset,)
    assert objective.chi2(params) == pytest.approx(
        alone.chi2(params), rel=1e-6)
    np.testing.assert_array_equal(
        objective.residuals(params), alone.residuals(params))
    models = objective.group_plan().model_h(params)
    np.testing.assert_array_equal(
        models[0]['brightness'].data, models[1]['brightness'].data)
    # Its copies with other data take data of those it compares
    other = dataset.with_data(dict(brightness=rng.normal(0, 1, (24, 32))))
    copy = objective.with_datasets([other])
    assert copy.group().observations()[0].data_properties() is None
    assert copy.datasets() == (other,)
    with pytest.raises(ValueError, match="one dataset for each"):
        objective.with_datasets([other, other])


def test_the_reduced_chi2_of_all_and_of_each_observation(driver):
    # Of the data alone: per independent residual of each observation,
    # and of all, over the degrees of freedom of a fit of the values
    # fitted
    rng = np.random.default_rng(3)
    first = Data(rng.normal(0, 1, (24, 32)), error=np.full((24, 32), 0.5))
    second = Data(rng.normal(0, 1, (12, 16)), error=np.full((12, 16), 2.0))
    datasets = [DatasetPixelBrightness(first), DatasetPixelBrightness(second)]
    observations = [
        ObservationPixelBrightness.from_data(datasets[0], name='wide'),
        ObservationPixelBrightness.from_data(datasets[1], name='narrow')]
    group = ObservationGroup(galaxy_parser.load(GALAXY), observations)
    objective = Objective(group.plan(driver), Likelihoods(group, datasets))
    params = ParamSpace.from_properties(
        group.pdescs(), PROPERTIES).evaluate()
    evaluation = objective.evaluate(params)
    each = objective.observation_reduced_chi2()
    models = group.plan(driver).model_h(params)
    for i, data in enumerate((first, second)):
        residuals = (data.data() - models[i]['brightness'].data) \
            / data.error()
        assert each[i] == pytest.approx(np.mean(residuals ** 2), rel=1e-5)
    statistics = objective.statistics(evaluation, 2)
    assert statistics.dof == 24 * 32 + 12 * 16 - 2
    assert statistics.reduced_chi2 == pytest.approx(
        evaluation.data_chi2 / statistics.dof, rel=1e-6)


KINEMATICS = dict(components=[dict(
    type='line_thin_disk', loose=False, tilted=False,
    rnodes=list(range(0, 30)),
    rptraits=dict(type='exponential'),
    vptraits=dict(type='arctan', direction='tan'),
    dptraits=dict(type='uniform'))])

DISK = dict(
    vsys=0, xpos=0, ypos=0, posa=40, incl=60, rpt_a=1, rpt_s=4, vpt_rt=2,
    vpt_vt=150, dpt_a=20)


def test_a_model_without_values_where_the_data_have_some_pays(driver):
    # A model can no longer lower the chi-square by having no flux (and
    # so no velocity) where the data have some: its moment 0 there is 0,
    # and its moments 1 and 2 count as misses of 3 errors (they counted
    # 0)
    def group(observation):
        return ObservationGroup(
            galaxy_parser.load(KINEMATICS), observation).plan(driver)
    image = group(observation_parser.load(dict(
        type='pixel_moments', size=[24, 24], orders=[0, 1, 2],
        spectral=dict(convention='relativistic'))))
    model = image.model_h(
        ParamSpace.from_properties(image.group().pdescs(), DISK).evaluate())[0]
    errors = dict(moment0=0.01, moment1=5.0, moment2=5.0)
    dataset = DatasetPixelMoments({
        order: Data(model[f'moment{order}'].data, error=np.full(
            (24, 24), errors[f'moment{order}']))
        for order in (0, 1, 2)})
    plan = group(ObservationPixelMoments.from_data(
        dataset, spectral=SpectralAxis(convention='relativistic')))
    objective = Objective(plan, Likelihoods(
        plan.group(), [dataset], LikelihoodGauss(missing_residual=3)))
    truth = ParamSpace.from_properties(objective.pdescs(), DISK).evaluate()
    compact = ParamSpace.from_properties(
        objective.pdescs(), DISK | dict(rpt_s=0.1)).evaluate()
    compact_moment1 = \
        objective.group_plan().model_h(compact)[0]['moment1'].data
    without = np.isnan(compact_moment1)
    has_data = dataset['moment1'].mask() != 0
    residuals = objective.residual_nddata_h(compact)[0]
    assert np.any(without & has_data)
    np.testing.assert_allclose(
        residuals['moment1'][without & has_data], 3)
    np.testing.assert_allclose(
        residuals['moment0'][without & has_data],
        (0 - dataset['moment0'].data()[without & has_data]) / 0.01,
        rtol=1e-4, atol=1e-3)
    assert objective.chi2(compact) > objective.chi2(truth)


def test_missing_values_take_the_noise_of_their_error(driver):
    # Their residual, missing_residual, does not take the fitted noise:
    # they add to its normalisation (the noise residual, sum log((f e)^2
    # / (f_min e)^2) over the values the model has) that of their error,
    # log(1 / f_min^2), which the scale does not change; the chi-square
    # and -2 log L differ by one constant, however many are missing
    def group(observation):
        return ObservationGroup(
            galaxy_parser.load(KINEMATICS), observation).plan(driver)
    image = group(observation_parser.load(dict(
        type='pixel_moments', size=[24, 24], orders=[0, 1],
        spectral=dict(convention='relativistic'), name='obs')))
    model = image.model_h(
        ParamSpace.from_properties(image.group().pdescs(), DISK).evaluate())[0]
    dataset = DatasetPixelMoments({
        order: Data(model[f'moment{order}'].data, error=np.full((24, 24), 5.0))
        for order in (0, 1)})
    plan = group(ObservationPixelMoments.from_data(
        dataset, spectral=SpectralAxis(convention='relativistic'),
        name='obs'))
    objective = Objective(plan, Likelihoods(
        plan.group(), [dataset], LikelihoodGauss(
            missing_residual=3, fitted_noise=dict(
                moment1=FittedNoise(scale=True, scale_min=0.1)))))
    compact = ParamSpace.from_properties(objective.pdescs(), DISK | dict(
        rpt_s=0.1, obs_noise_scale_moment1=2.0)).evaluate()
    moment1 = objective.group_plan().model_h(compact)[0]['moment1'].data
    unmasked = dataset['moment1'].mask() != 0
    has = ~np.isnan(moment1) & unmasked
    missing = np.isnan(moment1) & unmasked
    assert np.any(missing)
    evaluation = objective.evaluate(compact)
    assert evaluation.noise_chi2 == pytest.approx(
        np.count_nonzero(has) * np.log((2 / 0.1) ** 2)
        + np.count_nonzero(missing) * np.log(1 / 0.1 ** 2), rel=1e-6)
    full = objective.evaluate(ParamSpace.from_properties(
        objective.pdescs(), DISK | dict(
            obs_noise_scale_moment1=2.0)).evaluate())
    assert evaluation.merits.chi2 + 2 * evaluation.merits.log_likelihood \
        == pytest.approx(
            full.merits.chi2 + 2 * full.merits.log_likelihood, rel=1e-9)


def correlated_data(rng, correlation):
    """
    An image of noise whose errors differ, with some pixels masked, and
    the correlation of its noise.
    """
    mask = np.ones((24, 32))
    mask[:3] = 0
    mask[rng.integers(0, 24, 20), rng.integers(0, 32, 20)] = 0
    return Data(
        rng.normal(0.1, 1, (24, 32)), mask=mask,
        error=rng.uniform(0.2, 0.6, (24, 32)),
        spatial_correlation=correlation)


def test_correlated_noise_has_the_chi2_of_its_covariance(driver):
    # chi2 = r^T C^-1 r over the kept pixels: r = w (m - d) / s, s =
    # sqrt((f e)^2 + j^2), and C = (1 - floor) K + floor I, K_ab the
    # correlation at the separation of pixels a and b (an elongated
    # beam, which a swap of x and y would turn)
    from gbkfit.instrument import PSFGauss
    data = correlated_data(np.random.default_rng(5), PSFGauss(2, 0.5, 20))
    noise = dict(brightness=FittedNoise(scale=True, scale_min=0.1, jitter=True))
    objective, params = make_objective(
        driver, data, LikelihoodGauss(
            weights=2.0, fitted_noise=noise, white_floor=0.05), 'obs',
        obs_noise_scale_brightness=1.3, obs_noise_jitter_brightness=0.2)
    model = objective.group_plan().model_h(params)[0]['brightness'].data
    sigma = np.hypot(1.3 * data.error(), 0.2)
    kept = data.mask() != 0
    r = (2 * (model - data.data()) / sigma)[kept]
    y, x = np.nonzero(kept)
    shape = objective.datasets()[0].noise_correlation('brightness').spatial
    k = shape[23 + y[:, None] - y, 31 + x[:, None] - x]
    c = 0.95 * k + 0.05 * np.eye(len(k))
    evaluation = objective.evaluate(params)
    chi2 = evaluation.merits.chi2 - evaluation.noise_chi2
    assert chi2 == pytest.approx(r @ np.linalg.solve(c, r), rel=1e-4)
    # Noise of exactly K gives the chi-square tr(K C^-1) on average
    assert objective.nindependent() == pytest.approx(
        np.trace(np.linalg.solve(c, k)))
    # The noise residual counts the values as the independent ones they
    # are worth: c^2 log(s^2 / (f_min e)^2) of each, times n_ind / n
    share = objective.nindependent() / np.count_nonzero(kept)
    assert evaluation.noise_chi2 == pytest.approx(share * np.sum(
        4 * np.log((sigma / (0.1 * data.error()))[kept] ** 2)), rel=1e-6)
    residuals = objective.residuals(params)[:-1]
    assert np.sum(residuals ** 2) == pytest.approx(chi2, rel=1e-5)


def residual_products(objective, params, name):
    """
    The residual products of an evaluation of an objective of one
    observation of the given name, of its item 'brightness', by kind.
    """
    from gbkfit.setup import evaluation_outputs
    outputs = evaluation_outputs(
        objective.group_plan(), objective.likelihoods().datasets(),
        objective, params, model=False, residuals=True)
    return {
        output.kind: output.value.data for output in outputs.values()
        if output.ids == dict(observation=name, item='brightness')}


def test_the_residual_products_of_correlated_noise(driver):
    # 'residual' is data - model, 'wresidual' (data - model) / sigma
    # (the fitted noise; not times the weight of the item, nor
    # whitened), and 'chi2_residual' the residuals of the fit, data -
    # model whitened and weighted: the sum of their squares is its
    # chi-square
    from gbkfit.instrument import PSFGauss
    data = correlated_data(np.random.default_rng(5), PSFGauss(2, 0.5, 20))
    noise = dict(brightness=FittedNoise(scale=True, scale_min=0.1))
    objective, params = make_objective(
        driver, data, LikelihoodGauss(weights=2.0, fitted_noise=noise),
        'obs', obs_noise_scale_brightness=1.3)
    products = residual_products(objective, params, 'obs')
    model = objective.group_plan().model_h(params)[0]['brightness'].data
    np.testing.assert_allclose(
        products['residual'], data.data() - model, rtol=1e-6)
    np.testing.assert_allclose(
        products['wresidual'], (data.data() - model) / (1.3 * data.error()),
        rtol=1e-6)
    evaluation = objective.evaluate(params)
    assert np.sum(products['chi2_residual'] ** 2) == pytest.approx(
        evaluation.merits.chi2 - evaluation.noise_chi2, rel=1e-5)
    np.testing.assert_allclose(
        products['chi2_residual'],
        -objective.residual_nddata_h(params)[0]['brightness'])


def test_the_residuals_of_the_fit_are_written_where_they_differ(driver):
    # Of independent noise, without pixel weights, the residuals of the
    # fit are the wresidual, times the weight of the item; with pixel
    # weights, they are times them
    from gbkfit.observation import WeightAzimuthPower, Weights
    rng = np.random.default_rng(3)
    data = Data(rng.normal(0.1, 1, (24, 32)), error=np.full((24, 32), 0.5))
    objective, params = make_objective(
        driver, data, LikelihoodGauss(weights=2.0))
    assert set(residual_products(objective, params, 'observation0')) == {
        'residual', 'wresidual'}
    dataset = DatasetPixelBrightness(data)
    observation = ObservationPixelBrightness.from_data(
        dataset, pixel_weights=Weights('disk', WeightAzimuthPower(2)))
    group = ObservationGroup(galaxy_parser.load(dict(components=[
        GALAXY['components'][0] | dict(name='disk')])), observation)
    objective = Objective(group.plan(driver), Likelihoods(group, [dataset]))
    params = ParamSpace.from_properties(
        group.pdescs(),
        {f'disk_{key}': value for key, value in PROPERTIES.items()}
    ).evaluate()
    products = residual_products(objective, params, 'observation0')
    assert np.sum(products['chi2_residual'] ** 2) == pytest.approx(
        objective.chi2(params), rel=1e-5)
    assert not np.allclose(products['chi2_residual'], products['wresidual'])


def test_correlated_noise_is_in_float64_by_default():
    # The whitening magnifies the rounding of float32 models
    from gbkfit.instrument import PSFGauss
    data = correlated_data(np.random.default_rng(6), PSFGauss(2))
    objective, _ = make_objective(DriverHost(), data)
    assert objective.group().observations()[0].dtype() == np.float64
    objective, _ = make_objective(DriverHost(), Data(np.ones((24, 32))))
    assert objective.group().observations()[0].dtype() == np.float32


def test_correlated_noise_goes_without_upper_limits_and_a_floor_of_0():
    from gbkfit.instrument import PSFGauss
    data = correlated_data(np.random.default_rng(6), PSFGauss(4))
    with pytest.raises(ValueError, match="does not go with upper limits"):
        make_objective(DriverHost(), data, LikelihoodGauss(
            upper_limits=dict(brightness=UpperLimit(limit=0.01, error=0.2))))
    # A Gaussian beam of sigma 4 pixels alone is singular on them: its
    # power at the shortest wavelength, of 2 pixels, is exp(-8 pi^2)
    objective, params = make_objective(
        DriverHost(), data, LikelihoodGauss(white_floor=0))
    with pytest.raises(ValueError, match="singular"):
        objective.chi2(params)


@pytest.mark.parametrize('floor', [0.0, 3.0])
@pytest.mark.parametrize('mean, sigma, minimum', [
    (1.0, 0.5, 0.0), (1.3, 0.4, 0.2), (-0.5, 2.0, None)])
def test_solved_values_are_the_best_and_integrate_out(
        mean, sigma, minimum, floor):
    # Sums of a value that the data pull below its minimum, one near
    # its mean, and one whose values do not count; with a floor of A,
    # under the prior times exp(-floor x^2 / 2)
    a, b = np.array([4.0, 9.0, 0.0]), np.array([-3.0, 11.0, 0.0])
    solution = SolveGauss(mean, sigma, minimum).solve(a, b, floor)
    lower = -np.inf if minimum is None else minimum
    x = np.linspace(max(lower, mean - 40 * sigma), mean + 40 * sigma, 400001)
    shape = np.exp(-0.5 * ((x - mean) / sigma) ** 2 - 0.5 * floor * x ** 2)
    prior = shape / np.trapezoid(shape, x)
    # That prior is a Gaussian, whose residual counts in the chi-square
    narrowed = 1 + floor * sigma ** 2
    mean, sigma = mean / narrowed, sigma / np.sqrt(narrowed)

    def chi2(x, k):
        return a[k] * x ** 2 - 2 * b[k] * x + ((x - mean) / sigma) ** 2

    log_terms = 0.0
    for k in range(3):
        best = x[np.argmin(chi2(x, k))]
        assert solution.values[k] == pytest.approx(best, abs=1e-3)
        integral = np.trapezoid(
            np.exp(-0.5 * (a[k] * x ** 2 - 2 * b[k] * x)) * prior, x)
        # The log of the integral, beyond -chi2 / 2 at the best value
        log_terms += np.log(integral) + 0.5 * chi2(solution.values[k], k)
    assert solution.log_term == pytest.approx(log_terms, rel=1e-8)
    np.testing.assert_allclose(
        solution.residuals, (solution.values - mean) / sigma)
    # The effective number of each value: A / (A + 1/sigma^2), none at
    # the minimum; profiled, the same values without the integral (of
    # that prior without a floor)
    free = (b + mean / sigma ** 2) / (a + 1 / sigma ** 2) > lower
    assert solution.m_eff == pytest.approx(
        np.sum(np.where(free, a / (a + 1 / sigma ** 2), 0)))
    profiled = SolveGauss(mean, sigma, minimum, 'profiled').solve(a, b)
    np.testing.assert_allclose(profiled.values, solution.values)
    assert profiled.log_term == 0


def least_squares_problem(seed):
    """
    The weighted model matrix and data of a linear problem of 3 values
    on 40 data values (pieces that overlap, so the values are coupled),
    and its sums N and b (see SolveGauss.solve_coupled).
    """
    rng = np.random.default_rng(seed)
    pieces = np.abs(rng.normal(size=(40, 3))) + 0.2
    data = pieces @ np.array([1.0, -0.4, 2.0]) + rng.normal(size=40)
    return pieces, data, pieces.T @ pieces, pieces.T @ data


def effective_number(solve, pieces, data, eps=1e-6):
    """
    The trace of the hat matrix of a solve by finite differences: how
    much the fitted model at each data value moves with that data value.
    """
    def fitted(d):
        return pieces @ solve.solve_coupled(
            pieces.T @ pieces, pieces.T @ d).values
    base = fitted(data)
    return sum(
        (fitted(data + eps * np.eye(len(data))[i]) - base)[i] / eps
        for i in range(len(data)))


def test_values_solved_together_are_the_best_and_integrate_out():
    # Without a minimum: the best values of the chi-square of the data
    # and the prior (numpy's least squares of the data and the prior
    # rows), its integral over the values (a grid in 3-D) and their
    # effective number (the trace of the hat matrix, by finite
    # differences)
    pieces, data, normal, rhs = least_squares_problem(1)
    mean, sigma = 0.5, 1.5
    solve = SolveGauss(mean, sigma)
    solution = solve.solve_coupled(normal, rhs)
    rows = np.vstack((pieces, np.eye(3) / sigma))
    target = np.concatenate((data, np.full(3, mean / sigma)))
    np.testing.assert_allclose(
        solution.values, np.linalg.lstsq(rows, target)[0], rtol=1e-10)

    def chi2(u):
        return np.sum((data - u @ pieces.T) ** 2, axis=-1) \
            + np.sum(((u - mean) / sigma) ** 2, axis=-1)
    axes = [np.linspace(v - 1.5, v + 1.5, 121) for v in solution.values]
    grid = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1)
    best = chi2(solution.values)
    density = np.exp(-0.5 * (chi2(grid) - best)) \
        / (sigma * np.sqrt(2 * np.pi)) ** 3
    integral = np.trapezoid(np.trapezoid(np.trapezoid(
        density, axes[2]), axes[1]), axes[0])
    assert solution.log_term == pytest.approx(np.log(integral), abs=1e-4)
    assert solution.m_eff == pytest.approx(
        effective_number(solve, pieces, data), rel=1e-5)


def test_values_solved_together_above_a_minimum_are_profiled():
    # The best values above the minimum (scipy's bounded least squares
    # of the data and the prior rows), and their effective number over
    # those above it; their integral has no exact formula, so 'profiled'
    # only
    pieces, data, normal, rhs = least_squares_problem(2)
    mean, sigma, minimum = 0.0, 3.0, 0.0
    with pytest.raises(ValueError, match="'profiled'"):
        SolveGauss(mean, sigma, minimum).solve_coupled(normal, rhs)
    solve = SolveGauss(mean, sigma, minimum, 'profiled')
    solution = solve.solve_coupled(normal, rhs)
    rows = np.vstack((pieces, np.eye(3) / sigma))
    target = np.concatenate((data, np.full(3, mean / sigma)))
    expected = scipy.optimize.lsq_linear(
        rows, target, bounds=(minimum, np.inf)).x
    np.testing.assert_allclose(solution.values, expected, atol=1e-8)
    assert solution.values[1] == minimum
    assert solution.log_term == 0
    assert solution.m_eff == pytest.approx(
        effective_number(solve, pieces, data), rel=1e-5)


@pytest.mark.parametrize('minimum, likelihood', [
    (None, 'integrated'), (0.0, 'profiled')])
def test_values_solved_on_rows_are_those_of_their_sums(minimum, likelihood):
    # Of two solves, with and without a minimum: their values, the
    # integral of the likelihood and the effective number, as those of
    # the sums of the rows (solve_together)
    rng = np.random.default_rng(4)
    rows = np.abs(rng.normal(size=(30, 12)))
    target = rows @ rng.normal(1, 1, 12) + rng.normal(size=30)
    solves = [SolveGauss(0.5, 1.5, minimum, likelihood),
              SolveGauss(1.0, 0.3, minimum, likelihood)]
    expected = solve_together(
        solves, [5, 7], rows.T @ rows, rows.T @ target)
    solution = solve_together_rows(solves, [5, 7], rows, target)
    np.testing.assert_allclose(
        solution.values, expected.values, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(
        solution.residuals, expected.residuals, rtol=1e-9, atol=1e-12)
    assert solution.log_term == pytest.approx(expected.log_term)
    assert solution.m_eff == pytest.approx(expected.m_eff)


def test_many_values_solved_on_few_rows_are_the_bounded_least_squares():
    # 1000 values (e.g. the weights of orbits) above 0 of 100 rows, of a
    # prior of the mean 1: those of scipy's bounded least squares of the
    # rows and the prior rows, many at their minimum
    rng = np.random.default_rng(5)
    rows = rng.random((100, 1000)) * (rng.random((100, 1000)) < 0.05)
    truth = rng.exponential(1, 1000) * (rng.random(1000) < 0.3)
    target = rows @ truth + 0.1 * rng.normal(size=100)
    sigma = 2.0
    solution = solve_together_rows(
        [SolveGauss(1.0, sigma, 0.0, 'profiled')], [1000], rows, target)
    stacked = np.vstack((rows, np.eye(1000) / sigma))
    expected = scipy.optimize.lsq_linear(
        stacked, np.concatenate((target, np.full(1000, 1 / sigma))),
        bounds=(0, np.inf), tol=1e-12).x
    np.testing.assert_allclose(solution.values, expected, atol=1e-7)
    assert np.mean(solution.values == 0) > 0.05


def test_a_sigma_chosen_by_aicp_has_the_least_aicp():
    # Of 300 values above 0 on 40 rows (e.g. the weights of orbits): the
    # values of the sigma of the least AICp = chi2 of the data + 2
    # m_eff, within its range, as low as that of the best of a fine grid
    # of sigmas, and inside the range (the data favour neither end)
    rng = np.random.default_rng(6)
    rows = rng.random((40, 300)) * (rng.random((40, 300)) < 0.2)
    target = rows @ rng.exponential(1, 300) + rng.normal(size=40)

    def aicp(solution):
        residuals = rows @ solution.values - target
        return residuals @ residuals + 2 * solution.m_eff
    chosen = solve_together_rows(
        [SolveGauss(1.0, min=0.0, likelihood='profiled',
                       std_aicp=[0.01, 100])], [300], rows, target)
    grid = [aicp(solve_together_rows(
        [SolveGauss(1.0, sigma, 0.0, 'profiled')], [300], rows, target))
        for sigma in np.geomspace(0.01, 100, 81)]
    assert aicp(chosen) <= min(grid) + 1e-3
    assert np.argmin(grid) not in (0, len(grid) - 1)


@pytest.mark.parametrize('options, message', [
    (dict(std=1.0, std_aicp=[0.1, 10]), "exactly one"),
    (dict(), "exactly one"),
    (dict(std_aicp=[10, 0.1], likelihood='profiled'), "increasing"),
    (dict(std_aicp=[0.1, 10]), "'profiled'"),
])
def test_invalid_sigmas_chosen_by_aicp_are_refused(options, message):
    with pytest.raises(ValueError, match=message):
        SolveGauss(1.0, **options)


def test_values_of_a_model_that_failed_are_not_solved_together():
    # A NaN model gives a NaN chi-square with one solved value, and
    # scipy's ValueError, which aborted the fit, with several
    from gbkfit.params import ModelEvaluationError
    solve = SolveGauss(mean=0, std=100)
    normal = np.array([[np.nan, 0], [0, 1]])
    with pytest.raises(ModelEvaluationError, match="not finite"):
        solve_together([solve, solve], [1, 1], normal, np.ones(2))
    with pytest.raises(ModelEvaluationError, match="not finite"):
        solve_together_rows(
            [solve], [2], np.array([[np.nan, 1.0], [1.0, 2.0]]), np.ones(2))


@pytest.mark.parametrize('mean, minimum, default', [
    (1.0, None, 1.0), (1.0, 0.0, 1.0), (-1.0, 0.0, 0.0)])
@pytest.mark.parametrize('sigma', [dict(std=2.0), dict(std_aicp=[0.1, 10])])
def test_the_value_of_a_solve_without_data_is_its_mean(
        mean, minimum, default, sigma):
    # At least its minimum, whatever its sigma
    solve = SolveGauss(mean, min=minimum, likelihood='profiled', **sigma)
    assert solve.default() == default
    assert solve.solve(np.zeros(1), np.zeros(1)).values[0] == default


def test_the_methods_of_the_last_evaluation_need_one(driver):
    # Before any, or after close, they read memory of no evaluation
    data = Data(np.random.default_rng(1).normal(0.1, 1, (24, 32)),
                error=np.full((24, 32), 0.5))
    objective, params = make_objective(driver, data)
    methods = [objective.observation_reduced_chi2, objective.censored_chi2]
    for method in methods:
        with pytest.raises(RuntimeError, match="no evaluation"):
            method()
    objective.evaluate(params)
    for method in methods:
        method()
    objective.close()
    for method in methods:
        with pytest.raises(RuntimeError, match="no evaluation"):
            method()


def test_a_closed_objective_releases_its_memory_and_evaluates_again(driver):
    data = Data(np.random.default_rng(10).normal(0.1, 1, (24, 32)))
    objective, params = make_objective(driver, data)
    chi2 = objective.chi2(params)
    with objective:
        assert objective.chi2(params) == pytest.approx(chi2)
    assert objective._comparisons[0].residual_vector_d() is None
    assert objective.chi2(params) == pytest.approx(chi2)


def test_copies_with_other_data_share_the_whitening_of_their_masks(driver):
    # A bootstrap works it out once; a copy whose mask differs works
    # out its own
    from gbkfit.instrument import PSFGauss
    rng = np.random.default_rng(11)
    data = correlated_data(rng, PSFGauss(2))
    objective, params = make_objective(driver, data)
    objective.prepare()
    dataset = objective.datasets()[0]
    same = dataset.with_data(dict(brightness=rng.normal(0.1, 1, (24, 32))))
    other = same.with_data(dict(brightness=np.where(
        np.arange(32) < 4, np.nan, same['brightness'].data())))
    whitener = objective._comparisons[0]._whiteners['brightness']
    for copy_data, shared in ((same, True), (other, False)):
        with objective.with_datasets([copy_data]) as copy:
            fresh, _ = make_objective(driver, copy_data['brightness'])
            assert copy.chi2(params) == pytest.approx(
                fresh.chi2(params), rel=1e-6)
            assert (copy._comparisons[0]._whiteners['brightness']._spatial
                    is whitener._spatial) == shared


def test_copies_with_data_of_other_pixels_have_their_own_whitening(driver):
    # The same beam spans half as many pixels of twice the size
    from gbkfit.dataset import DatasetPixelBrightness
    from gbkfit.instrument import PSFGauss
    data = correlated_data(np.random.default_rng(11), PSFGauss(2))
    objective, params = make_objective(driver, data)
    objective.prepare()
    other = DatasetPixelBrightness(data, step=2)
    with objective.with_datasets([other]) as copy:
        assert not copy._comparisons[0]._shared
        shared = objective._comparisons[0]._whiteners['brightness']
        copy.prepare()
        own = copy._comparisons[0]._whiteners['brightness']
        assert not np.array_equal(own._spatial, shared._spatial)


def test_copies_with_other_data_release_the_whitening_they_share(driver):
    # A copy kept the whitening of the original, and its memory, past
    # its own close
    from gbkfit.instrument import PSFGauss
    data = correlated_data(np.random.default_rng(11), PSFGauss(2))
    objective, params = make_objective(driver, data)
    objective.prepare()
    copy = objective.with_datasets(objective.datasets())
    assert copy._comparisons[0]._shared
    copy.close()
    assert not copy._comparisons[0]._shared
    copy = objective.with_datasets(objective.datasets())
    copy.prepare()
    assert not copy._comparisons[0]._shared


def test_copies_with_other_data_share_the_plans_of_the_models(driver):
    # The models do not depend on the values of the data: a bootstrap
    # makes them once
    rng = np.random.default_rng(12)
    data = Data(rng.normal(0, 1, (24, 32)))
    objective, params = make_objective(driver, data)
    group_plan = objective.group_plan()
    other = objective.datasets()[0].with_data(
        dict(brightness=rng.normal(0, 1, (24, 32))))
    copy = group_plan.for_datasets({0: other})
    assert copy._plans[0] is group_plan._plans[0]
    np.testing.assert_array_equal(
        copy.model_h(params)[0]['brightness'].data,
        group_plan.model_h(params)[0]['brightness'].data)


USER_LIKELIHOODS = '''
import numpy as np


def gaussian_residuals(item, data, model, error, mask, params):
    return (model - data) / error


def gaussian_log_likelihood(item, data, model, error, mask, params):
    return -0.5 * np.sum(((model - data) / error)[mask != 0] ** 2)


def cauchy_residuals(item, data, model, error, mask, params):
    x = (model - data) / params['s']
    return np.sign(x) * np.sqrt(2 * np.log1p(x ** 2))
'''


def user_data():
    # A third of the pixels masked
    rng = np.random.default_rng(1)
    mask = np.ones((24, 32))
    mask[:8] = 0
    return Data(rng.normal(0.1, 1, (24, 32)), error=np.full((24, 32), 0.5),
                mask=mask)


def test_user_likelihoods_of_gaussian_noise_are_the_gaussian(
        driver, tmp_path):
    from gbkfit.objective import LikelihoodUser
    file = tmp_path / 'likelihoods.py'
    file.write_text(USER_LIKELIHOODS)
    gaussian, params = make_objective(driver, user_data())
    residuals, _ = make_objective(
        driver, user_data(), LikelihoodUser.from_file(
            str(file), 'gaussian_residuals', 'residuals'))
    log_likelihood, _ = make_objective(
        driver, user_data(), LikelihoodUser.from_file(
            str(file), 'gaussian_log_likelihood', 'log_likelihood'))
    chi2 = gaussian.chi2(params)
    np.testing.assert_allclose(
        residuals.residuals(params), gaussian.residuals(params), rtol=1e-5,
        atol=1e-6)
    assert residuals.chi2(params) == pytest.approx(chi2, rel=1e-5)
    assert log_likelihood.chi2(params) == pytest.approx(chi2, rel=1e-5)
    assert log_likelihood.log_likelihood(params) == pytest.approx(
        -chi2 / 2, rel=1e-5)
    with pytest.raises(ValueError, match="has no residuals"):
        log_likelihood.residuals(params)
    from gbkfit.objective import likelihood_parser
    info = dict(type='user', file=str(file), func='gaussian_log_likelihood',
                form='log_likelihood', params=[])
    assert likelihood_parser.dump(likelihood_parser.load(info)) == info


def test_user_likelihoods_take_parameters_of_their_observation(
        driver, tmp_path):
    # Cauchy noise of the scale s: -2 log L = sum 2 log(1 + x^2)
    from gbkfit.objective import LikelihoodUser
    file = tmp_path / 'likelihoods.py'
    file.write_text(USER_LIKELIHOODS)
    cauchy = LikelihoodUser.from_file(
        str(file), 'cauchy_residuals', 'residuals', ['s'])
    objective, params = make_objective(
        driver, user_data(), cauchy, name='hst', hst_s=0.7)
    assert 'hst_s' in objective.pdescs()
    gaussian, _ = make_objective(driver, user_data())
    x = gaussian.residual_nddata_h(params)[0]['brightness'] * 0.5 / 0.7
    kept = user_data().mask() != 0
    assert objective.chi2(params) == pytest.approx(
        np.sum(2 * np.log1p(x[kept] ** 2)), rel=1e-5)
    with pytest.raises(ValueError, match="needs a name"):
        make_objective(driver, user_data(), cauchy)


def test_user_log_likelihoods_are_one_real_number(driver):
    # A function without a return gave float()'s TypeError
    from gbkfit.objective import LikelihoodUser

    def forgotten(item, data, model, error, mask, params):
        -0.5 * np.sum(((model - data) / error)[mask != 0] ** 2)

    def many(item, data, model, error, mask, params):
        return np.zeros(2)
    for function, message in [
            (forgotten, "returned a NoneType .* a real number"),
            (many, r"returned \(2,\) values .* one number")]:
        objective, params = make_objective(
            driver, user_data(), LikelihoodUser(function, 'log_likelihood'))
        with pytest.raises(ValueError, match=message):
            objective.chi2(params)


def test_user_likelihoods_cannot_change_the_data(driver):
    # A function that changed them in place, e.g. data -= 1, changed
    # the data of every later evaluation
    from gbkfit.objective import LikelihoodUser
    writeable = []

    def residuals(item, data, model, error, mask, params):
        writeable.append([a.flags.writeable for a in (data, error, mask)])
        return (model - data) / error
    objective, params = make_objective(
        driver, user_data(), LikelihoodUser(residuals, 'residuals'))
    objective.chi2(params)
    assert writeable == [[False, False, False]]


def test_the_pointwise_factors_are_exact_in_float64(driver):
    # The weights of orbits took them from the residuals of the model
    # d + 1, in the type of the data: in float32, 0 or 2 above 2^24
    mask = np.ones((24, 32))
    mask[:3] = 0
    data = Data(np.full((24, 32), 3e7, np.float32), mask=mask,
                error=np.full((24, 32), 2, np.float32))
    noise = dict(brightness=FittedNoise(scale=True, scale_min=0.1))
    objective, params = make_objective(
        driver, data, LikelihoodGauss(weights=3.0, fitted_noise=noise), 'obs',
        obs_noise_scale_brightness=1.5)
    (factors,) = objective._comparisons[0].pointwise_factors(
        ['brightness'], params).values()
    assert factors.dtype == np.float64
    np.testing.assert_array_equal(factors, mask * 3 / (1.5 * 2))


def test_the_log_likelihood_of_a_fitted_scale_is_free_of_its_minimum(driver):
    # The noise residual holds sum ln f_min^2, a constant of the option
    # scale_min alone: the log-likelihood and the AICp leave it out
    rng = np.random.default_rng(1)
    data = Data(rng.normal(0.1, 1, (24, 32)), error=np.full((24, 32), 0.5))
    merits = []
    for minimum in (0.1, 0.001):
        noise = dict(brightness=FittedNoise(scale=True, scale_min=minimum))
        objective, params = make_objective(
            driver, data, LikelihoodGauss(fitted_noise=noise), 'obs',
            obs_noise_scale_brightness=1.5)
        merits.append(objective.merits(params))
    assert merits[0].log_likelihood == pytest.approx(
        merits[1].log_likelihood, rel=1e-6)
    assert merits[0].aicp == pytest.approx(merits[1].aicp, rel=1e-6)
    assert merits[0].chi2 != pytest.approx(merits[1].chi2, rel=1e-3)


def test_an_objective_evaluates_only_the_observations_it_compares(driver):
    # Of a fit: the model of an observation without data, e.g. a
    # prediction, is evaluated by the outputs, not at each step
    rng = np.random.default_rng(13)
    dataset = DatasetPixelBrightness(Data(rng.normal(0, 1, (24, 32))))
    observed = ObservationPixelBrightness.from_data(
        dataset, name='data')
    predicted = ObservationPixelBrightness(size=(16, 16), name='model')
    group = ObservationGroup(
        galaxy_parser.load(GALAXY), [observed, predicted])
    likelihoods = Likelihoods(group, [dataset, None])
    params = ParamSpace.from_properties(
        group.pdescs(), PROPERTIES).evaluate()
    plan = group.plan(driver)
    counts = [0, 0]
    for i, part in enumerate(plan._plans):
        def counted(*args, i=i, evaluate=part.evaluate):
            counts[i] += 1
            return evaluate(*args)
        part.evaluate = counted
    objective = Objective(plan, likelihoods)
    for incl in (50, 60, 70):
        objective.evaluate(params | dict(incl=incl))
    assert counts == [3, 0]
    # The outputs, of the group plan, evaluate both
    plan.model_h(params)
    assert counts == [4, 1]
