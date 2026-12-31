"""
Tests for the bootstrap: refits of redrawn data give the errors of a
fit.
"""

import dataclasses

import numpy as np
import pytest

from gbkfit import outputs
from gbkfit.config import ConfigError
from gbkfit.control import StopControl, Stopped
from gbkfit.dataset import Data, DatasetPixelBrightness
from gbkfit.driver import DriverHost
from gbkfit.fitting import (
    BootstrapBlocks, BootstrapGauss, BootstrapOptions, NoSolutionError,
    SubFitLog, fitter_parser, run_bootstrap, weighted_quantiles)
from gbkfit.instrument import ImageInstrument, PSFGauss
from gbkfit.model import galaxy_parser
from gbkfit.objective import Likelihoods, Objective
from gbkfit.observation import (
    NoiseGauss, ObservationGroup, ObservationPixelBrightness, draw_mocks)
from gbkfit.params import ParamSpace
from support.fits import (
    GALAXY, TRUE, StopAfterOutcomes, bounded_properties, mock_fit,
    mock_objective, two_workers)


def test_a_bootstrap_refits_the_model_plus_its_residuals_redrawn():
    # Refits of the residuals redrawn in blocks: of white noise, they
    # scatter about as the covariance says; the derived values are those
    # of each refit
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


def test_a_stopped_bootstrap_resumes_from_its_log(tmp_path):
    # Stopped after two refits, it resumes with them, and ends as the
    # bootstrap that did not stop
    objective, params = mock_fit(bounded_properties())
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
    objective, params = mock_fit(bounded_properties())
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


def test_a_gaussian_bootstrap_draws_the_noise_anew():
    # Refits of the model plus Gaussian noise of the errors: of white
    # noise, they scatter about as the covariance says
    objective, params = mock_fit(bounded_properties())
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
    objective, params = mock_fit(bounded_properties())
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
    objective, params = mock_fit(bounded_properties())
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
    objective, params = mock_fit(bounded_properties(), name=name)
    fitter = fitter_parser.load(dict(type='scipy.least_squares'))
    with pytest.raises(ValueError, match=message):
        run_bootstrap(objective, params, TRUE, fitter, BootstrapOptions.load(
            dict(nsamples=5, scheme=scheme)))


def test_a_bootstrap_takes_blocks_of_twice_the_resolution_by_default():
    # Of the PSF, a Gaussian of a dispersion of 1.5 arcsec (3.5 at half
    # maximum), on pixels of 1 arcsec; its progress counts the refits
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


def test_bootstrap_blocks_have_sizes_above_0():
    with pytest.raises(
            ConfigError, match=r"scheme.size\[1\]: must be greater than 0"):
        BootstrapOptions.load(
            dict(nsamples=5, scheme=dict(type='blocks', size=[4, 0])))


def test_bootstrap_schemes_by_name_are_of_the_observations_with_data():
    # And those of the observations without data, which it does not
    # refit, are taken as given: e.g. of the fit a mock setup prepares
    likelihoods = mock_objective(DriverHost(), name='mock').likelihoods()
    options = BootstrapOptions.load(dict(nsamples=5, scheme=dict(
        mock=dict(type='gauss'))))
    assert options.schemes(likelihoods) == {
        0: options.schemes(likelihoods)[0]}
    assert isinstance(options.schemes(likelihoods)[0], BootstrapGauss)
    assert options.dump()['scheme'] == dict(mock=dict(type='gauss'))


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


def test_the_bootstrap_std_of_a_value_missing_in_a_refit():
    # Of the refits that have it; it was NaN
    from gbkfit.fitting.result import Bootstrap
    refits = Bootstrap(
        ('a', 'v'), np.array([[1.0, 2.0], [2.0, np.nan], [3.0, 4.0]]),
        np.ones(3, bool), (), {})
    assert refits.std() == pytest.approx(dict(a=1.0, v=np.sqrt(2)))
