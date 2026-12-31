"""
Tests for the samplers: their posteriors, chains and evidences.
"""

import math
import types

import numpy as np
import pytest

from gbkfit.control import StopControl
from gbkfit.driver import DriverHost
from gbkfit.fitting import (
    EvaluationLog, FitProblem, UncertaintyOptions, fitter_parser)
from gbkfit.fitting._judgement import fit_warnings
from gbkfit.fitting.fitters.dynesty import FitterDynestyStatic
from gbkfit.fitting.fitters.emcee import FitterEmcee
from gbkfit.fitting.fitters.nautilus import FitterNautilus
from gbkfit.fitting.fitters.zeus import FitterZeus
from gbkfit.fitting.result import Posterior
from gbkfit.objective import LikelihoodUser, Objective
from gbkfit.params import ParamSpace
from support.fits import (
    TRUE, StopAfter, mock_fit, mock_objective, prior_properties)


@pytest.mark.parametrize('sampler', ['emcee', 'zeus'])
def test_a_finished_chain_discards_all_its_burn_in(sampler):
    # A burn-in of more than half the chain (15 of 20 steps of 16
    # walkers): the posterior is of the 5 steps after it
    pytest.importorskip(sampler)
    objective, params = mock_fit(prior_properties())
    fitter = fitter_parser.load(
        dict(type=sampler, nwalkers=16, nsteps=20, burnin=15))
    result = fitter.fit(objective, params)
    assert len(result.posterior.samples) == 16 * 5


def test_evaluations_that_are_not_numbers_are_outside(tmp_path, caplog):
    # A chi-square that is not a number (of a likelihood that is NaN
    # where cut > 0) is that of parameters that cannot be evaluated, for
    # every fitter (emcee refused it): counted, and the first logged
    pytest.importorskip('emcee')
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
        objective.pdescs(), prior_properties() | dict(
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


@pytest.mark.parametrize('sampler, nsteps', [('emcee', 21), ('zeus', 40)])
def test_a_stopped_chain_is_kept_so_far(sampler, nsteps, tmp_path):
    # The steps go to the log as the chain runs (16 walkers, 6 elements
    # and the log-probability); stopped after the evaluations of a
    # number of steps, if each walker took one a step
    pytest.importorskip(sampler)
    objective, params = mock_fit(prior_properties())
    fitter = fitter_parser.load(dict(type=sampler, nwalkers=16, nsteps=100))
    result = fitter.fit(
        objective, params, control=StopAfter(16 * nsteps),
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
    objective, params = mock_fit(prior_properties())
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
    objective, params = mock_fit(prior_properties())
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
    objective, params = mock_fit(prior_properties())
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
    objective, params = mock_fit(prior_properties())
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


def test_a_sampler_at_a_limit_says_so():
    # Of samples piled at a bound, nearer to it than 1/1000 of its range
    samples = np.random.default_rng(1).normal([50, 0.0], [1, 0.01], (500, 2))
    posterior = Posterior(('a', 'b'), np.abs(samples), None, False, {})
    solution = types.SimpleNamespace(
        free=dict(a=50.0, b=0.0), covariance=None)
    (warning,) = fit_warnings(
        True, '', solution, posterior, [None, None],
        np.zeros(2), np.full(2, 100.0))
    assert warning.message == 'at a limit: b (min)'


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


# The samplers, with the options of a short run; those of chains start
# from the best fit
CHAINS = dict(
    emcee=dict(nwalkers=24, nsteps=1000, burnin=300),
    zeus=dict(nwalkers=24, nsteps=400, burnin=100))
NESTED = {
    'nautilus': dict(n_live=300, n_eff=2000),
    'dnest4': dict(new_level_interval=1000, save_interval=100, max_saves=2000),
    'dynesty.static': dict(nlive=300),
    'ultranest': {}}


@pytest.mark.slow
@pytest.mark.parametrize('sampler', [*CHAINS, *NESTED])
def test_posteriors_agree_with_the_covariance(sampler):
    if sampler != 'dnest4':
        pytest.importorskip(sampler.split('.')[0])
    properties = prior_properties()
    if sampler in CHAINS:
        for name in properties:
            properties[name] |= dict(value=TRUE[name], width=1e-3)
    objective, params = mock_fit(properties)
    result = fitter_parser.load(
        dict(type=sampler, uncertainty=dict(covariance=True))
        | (CHAINS | NESTED)[sampler]).fit(objective, params)
    check_posterior(result)
    if sampler in NESTED:
        assert math.isfinite(result.evidence.log_z)
        # nautilus gives no error
        if sampler != 'nautilus':
            assert result.evidence.log_z_error > 0


def test_a_nested_evidence_of_profiled_solves_says_it_is_not_one(caplog):
    # The likelihood takes their best values, not their integral
    pytest.importorskip('dynesty')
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
    objective = mock_objective(DriverHost())
    properties = prior_properties()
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
    objective = mock_objective(DriverHost())
    properties = dict(TRUE) | dict(
        xpos=dict(min=0.5, max=0.9), posa=dict(min=35, max=45),
        rpt_s='np.sqrt(xpos - 0.6) * 0 + 4')
    params = ParamSpace.from_properties(objective.pdescs(), properties)
    result = FitterNautilus(n_live=200, n_eff=500).fit(objective, params)
    assert np.all(result.posterior.samples[:, 0] >= 0.6)
    assert result.posterior.summary()['xpos'][1] == pytest.approx(
        TRUE['xpos'], abs=0.05)
