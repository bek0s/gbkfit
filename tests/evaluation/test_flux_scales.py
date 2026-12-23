"""
Tests of the flux scales of observations (see ObservationSky): of one
value (e.g. a calibration), per spectrum or per row; fixed, free, or
solved by the objective under their prior (see SolveGauss).
"""

import pathlib

import numpy as np
import pytest
import scipy.stats
from modelutils import config_group_plan

from gbkfit.dataset import Data, DatasetPixelMoments, DatasetPixelSpectra
from gbkfit.fitting import FitProblem
from gbkfit.grid import SpectralAxis
from gbkfit.instrument import Instrument, PSFGauss
from gbkfit.model import galaxy_parser
from gbkfit.objective import (
    FittedNoise, LikelihoodGauss, LikelihoodUser, Likelihoods, Objective)
from gbkfit.observation import (
    ObservationGroup, ObservationPixelMoments, ObservationPixelSpectra)
from gbkfit.params import ParamSpace, SolveGauss


SIZE = (12, 12, 31)
STEP = (1, 1, 20)
PARAMS = dict(
    xpos=0, ypos=0, posa=30, incl=60, vsys=0, rpt_a=1, rpt_s=3, vpt_rt=2,
    vpt_vt=150, dpt_a=30)
GALAXY = dict(components=dict(
    type='line_thin_disk', rnodes=list(range(0, 11)),
    rptraits=dict(type='exponential'),
    vptraits=dict(type='arctan', direction='tan'),
    dptraits=dict(type='uniform')))

# The standard deviation of the prior of the scales, and their solve
SIGMA = 0.5
SOLVE = dict(type='gauss', mean=1, std=SIGMA, min=0)

GOLDEN = pathlib.Path(__file__).parents[1] / 'data' / 'golden'


def group_plan(driver, data, error, **options):
    """
    The plan of the observations of a disk seen in data with the given
    errors, named 'obs', with a flux scale per spectrum and the given
    options, and the data.
    """
    dataset = DatasetPixelSpectra(
        Data(data, error=np.full_like(data, error)), step=STEP[:2],
        spectral=SpectralAxis(step=STEP[2], convention='relativistic'))
    plan = ObservationGroup(
        [galaxy_parser.load(GALAXY)], [ObservationPixelSpectra.from_data(
            dataset, flux_scale='per_spectrum', name='obs', **options)]
    ).plan(driver)
    return plan, dataset


def objective(
        driver, data, error, scale=None, likelihood=None, observation=None,
        **values):
    """
    The objective of a disk seen in data (see group_plan, of the given
    options of the observation) under a likelihood (Gaussian by
    default), and its parameters (PARAMS and the given values), of the
    given flux scale (solved by SOLVE by default).
    """
    plan, dataset = group_plan(driver, data, error, **(observation or {}))
    likelihoods = Likelihoods(plan.group(), [dataset], likelihood)
    scale = dict(solve=SOLVE) if scale is None else scale
    params = ParamSpace.from_properties(
        plan.group().pdescs() | likelihoods.pdescs(),
        PARAMS | dict(obs_flux_scale=scale) | values)
    return Objective(plan, likelihoods, params.solves()), params


def model(driver):
    """The spectra of the disk, of a flux scale of 1."""
    obj, params = objective(driver, np.zeros(SIZE[::-1]), 1.0, scale=1)
    return obj.group_plan().model_h(params.evaluate())[0]['spectra'].data \
        .astype(float)


def solved(obj, params):
    """The solved scales of the spectra at the values, an image."""
    return np.reshape(
        list(obj.evaluate(params.evaluate()).solved.values()), SIZE[1::-1])


def best_scales(spectra, data, error):
    """
    The best scales of the spectra (along the first axis) of the given
    data, under their prior: (sum m d / e^2 + 1/s^2) / (sum m^2 / e^2 +
    1/s^2), at least 0.
    """
    a = (spectra ** 2).sum(axis=0) / error ** 2 + 1 / SIGMA ** 2
    b = (spectra * data).sum(axis=0) / error ** 2 + 1 / SIGMA ** 2
    return np.maximum(b, 0) / a


def config(driver, kinds, flux_scale):
    """
    A configuration of the disk seen by observations of the given kinds
    (their types and options), named 'first' and 'second'; the first
    with the given flux scale.
    """
    observations = [
        kind | dict(name=name)
        for kind, name in zip(kinds, ['first', 'second'])]
    observations[0]['flux_scale'] = flux_scale
    return dict(
        driver=dict(type=driver.type()), galaxies=[GALAXY],
        observations=observations)


def test_a_flux_scale_of_one_value_scales_the_flux(driver):
    # Moment 0 of a scaled observation is times its scale; the
    # velocities (moment 1) and the other observations are not
    kinds = [
        dict(
            type='pixel_moments', size=[24, 24], orders=[0, 1],
            spectral=dict(convention='relativistic')),
        dict(
            type='pixel_spectra', size=[24, 24], step=[1, 1],
            spectral=dict(size=21, step=20, convention='relativistic'))]

    def evaluate(flux_scale):
        plan = config_group_plan(config(driver, kinds, flux_scale))
        scale = dict(first_flux_scale=2) if flux_scale else {}
        data = plan.model_h(
            ParamSpace.from_properties(
                plan.group().pdescs(), PARAMS | scale).evaluate())
        return (
            data[0]['moment0'].data, data[0]['moment1'].data,
            data[1]['spectra'].data)
    moment0, moment1, spectra = evaluate(None)
    scaled = evaluate('one')
    np.testing.assert_allclose(scaled[0], 2 * moment0, rtol=1e-6)
    np.testing.assert_allclose(scaled[1], moment1, rtol=1e-5, atol=1e-3)
    np.testing.assert_array_equal(scaled[2], spectra)


def test_a_solved_flux_scale_of_one_value_is_that_of_the_data(driver):
    # Data of moment 0 twice the model, and of its moment 1: the solved
    # scale is 2 (but for the pull of its prior), of moment 0 only
    def moments(moment0, moment1):
        dataset = DatasetPixelMoments({
            0: Data(moment0, error=np.full_like(moment0, 1e-3)),
            1: Data(moment1, error=np.full_like(moment1, 1.0))})
        plan = ObservationGroup(
            [galaxy_parser.load(GALAXY)], [ObservationPixelMoments.from_data(
                dataset, spectral=SpectralAxis(
                    size=21, step=20, convention='relativistic'),
                flux_scale='one', name='obs')]
        ).plan(driver)
        return plan, dataset
    blank, _ = moments(np.zeros(SIZE[1::-1]), np.zeros(SIZE[1::-1]))
    model = blank.model_h(ParamSpace.from_properties(
        blank.group().pdescs(), PARAMS | dict(obs_flux_scale=1)
    ).evaluate())[0]
    scaled, dataset = moments(
        2 * model['moment0'].data, np.nan_to_num(model['moment1'].data))
    params = ParamSpace.from_properties(
        scaled.group().pdescs(),
        PARAMS | dict(obs_flux_scale=dict(solve=SOLVE)))
    obj = Objective(
        scaled, Likelihoods(
            scaled.group(), [dataset], LikelihoodGauss(missing_residual=3)),
        params.solves())
    assert obj.evaluate(params.evaluate()).solved['obs_flux_scale'] \
        == pytest.approx(2, rel=1e-6)


def test_solved_scales_take_the_brightness_of_each_spectrum(driver):
    # Data that are the model times a scale for each spectrum, of small
    # errors: the solved scales are those scales (but for the pull of
    # the prior, small), and the chi-square mostly that of their prior,
    # ((a - 1) / s)^2; the scales count in the degrees of freedom by how
    # much their data decide them
    spectra = model(driver)
    rng = np.random.default_rng(1)
    scales = rng.uniform(0.5, 2, SIZE[1::-1])
    error = 1e-3 * spectra.max()
    obj, params = objective(driver, spectra * scales, error)
    chi2 = obj.chi2(params.evaluate())
    found = solved(obj, params)
    np.testing.assert_allclose(
        found, best_scales(spectra, spectra * scales, error), rtol=1e-5)
    # Where the data decide the scales: the prior pulls them by less
    # than 1e-3, 1 / (a SIGMA^2) of a = sum m^2 / e^2
    lit = (spectra ** 2).sum(axis=0) / error ** 2 * SIGMA ** 2 > 1e3
    np.testing.assert_allclose(found[lit], scales[lit], rtol=1e-3)
    assert chi2 == pytest.approx(
        np.sum(((found - 1) / SIGMA) ** 2), rel=1e-3)
    # Each scale counts by how much its data decide it, a / (a +
    # 1/s^2), a = sum m^2 / e^2: about 1 where the spectrum has light, 0
    # where not
    a = (spectra ** 2).sum(axis=0) / error ** 2
    assert obj.evaluate(params.evaluate()).nnuisance == pytest.approx(
        np.sum(a / (a + 1 / SIGMA ** 2)), rel=1e-4)
    fixed, params = objective(driver, spectra * scales, error, scale=1)
    assert fixed.chi2(params.evaluate()) > 1e3
    # Fitted, the same scales give the same model as solved
    values = params.evaluate() | dict(obs_flux_scale=found.ravel())
    np.testing.assert_allclose(
        fixed.group_plan().model_h(values)[0]['spectra'].data,
        spectra * found, rtol=1e-6, atol=1e-9 * spectra.max())


@pytest.mark.parametrize('dtype', ['float64', 'float32'])
def test_solved_scales_leave_out_the_round_off_of_the_model(driver, dtype):
    # A small disk in a large cube, seen through a PSF: far from it, the
    # FFT of the convolution leaves its model at the rounding of the
    # brightest spectrum, which solved scales of a flat prior would fit
    # to the data, by values that jump with any change of the
    # parameters. A floor of their sums A, epsilon of the FFTs over x^2
    # of the typical value x = sum B / sum A, holds those down but
    # leaves the faint light of the disk (which a floor of epsilon times
    # the largest A would cut)
    shape = (SIZE[2], 40, 40)
    options = dict(observation=dict(
        dtype=dtype, fft_dtype=dtype,
        instrument=Instrument(psf=PSFGauss(1.5))), rpt_s=0.5)
    obj, params = objective(
        driver, np.zeros(shape), 1.0, scale=1, **options)
    spectra = obj.group_plan().model_h(params.evaluate())[0]['spectra'] \
        .data.astype(float)
    epsilon = np.finfo(dtype).eps
    peak = spectra.max(axis=0)
    assert np.sum(peak < 10 * epsilon * peak.max()) > 100
    rng = np.random.default_rng(5)
    error = 0.01 * spectra.max()
    data = spectra + rng.normal(0, error, shape)
    flat = dict(solve=dict(type='gauss', mean=1, std=1e30, min=0))
    obj, params = objective(driver, data, error, scale=flat, **options)
    a = (spectra ** 2).sum(axis=0) / error ** 2
    b = (spectra * data).sum(axis=0) / error ** 2
    typical = b.sum() / a.sum()
    b = np.maximum(b, 0)
    values = np.reshape(
        list(obj.evaluate(params.evaluate()).solved.values()), shape[1:])
    np.testing.assert_allclose(
        values, b / (a + epsilon / typical ** 2),
        rtol=dict(float64=1e-6, float32=1e-4)[dtype])
    # The light of models that would add over 1000 epsilon to the
    # chi-square at the typical value: its values do not feel the
    # floor, even where that would be below epsilon times the largest A
    real = typical ** 2 * a > 1e3 * epsilon
    assert np.sum(real & (a < epsilon * a.max())) > 20
    np.testing.assert_allclose(values[real], b[real] / a[real], rtol=2e-3)
    # At the default step of finite differences of the precision, the
    # rounding moves the chi-square by a few hundred sqrt(epsilon) at
    # most (without the floor, by tens)
    step = np.sqrt(epsilon)
    chi2 = [
        obj.chi2(params.evaluate() | dict(xpos=k * step)) for k in range(8)]
    assert np.abs(np.diff(chi2, 2)).max() < 1e3 * step


def test_the_aicp_counts_the_data_and_the_solved_scales(driver):
    # The AICp: the chi-square of the data alone (not that of the prior
    # of the scales), plus twice the effective number of the scales
    spectra = model(driver)
    rng = np.random.default_rng(3)
    error = 0.05 * spectra.max()
    data = spectra * rng.uniform(0.5, 2, SIZE[1::-1]) \
        + rng.normal(0, error, spectra.shape)
    obj, params = objective(driver, data, error)
    evaluation = obj.evaluate(params.evaluate())
    data_chi2 = np.sum(((data - spectra * solved(obj, params)) / error) ** 2)
    assert evaluation.merits.aicp == pytest.approx(
        data_chi2 + 2 * evaluation.nnuisance, rel=1e-5)


def test_solved_scales_weigh_the_values_by_their_fitted_noise(driver):
    # With a fitted jitter j, the noise of each value, sqrt(e^2 + j^2),
    # weighs it in place of its error e, as in its residual
    spectra = model(driver)
    rng = np.random.default_rng(2)
    error, jitter = 0.01 * spectra.max(), 0.03 * spectra.max()
    data = spectra * rng.uniform(0.5, 2, SIZE[1::-1]) \
        + rng.normal(0, jitter, spectra.shape)
    obj, params = objective(
        driver, data, error,
        likelihood=LikelihoodGauss(
            fitted_noise=dict(spectra=FittedNoise(jitter=True))),
        obs_noise_jitter_spectra=jitter)
    np.testing.assert_allclose(
        solved(obj, params),
        best_scales(spectra, data, np.hypot(error, jitter)), rtol=1e-5)


def test_the_log_likelihood_integrates_the_solved_scales(driver):
    # Noisy data, some spectra of which the model fits best with no
    # light (a = 0): the log-likelihood is the sum of the logs of the
    # integrals of exp(-chi2(a) / 2) of each spectrum times the prior of
    # a (Gaussian around 1, cut at 0), computed here on a fine grid of a
    spectra = model(driver)
    rng = np.random.default_rng(2)
    error = 0.05 * spectra.max()
    data = 0.7 * spectra + rng.normal(0, error, spectra.shape)
    obj, params = objective(driver, data, error)
    log_likelihood = obj.log_likelihood(params.evaluate())
    expected = 0.0
    a = np.linspace(0, 20, 40001)[:, None]
    prior = scipy.stats.truncnorm.pdf(
        a[:, 0], -1 / SIGMA, np.inf, loc=1, scale=SIGMA)
    for m, d in zip(*(x.reshape(SIZE[2], -1).T for x in (spectra, data))):
        chi2_a = (((a * m - d) / error) ** 2).sum(axis=1)
        least = chi2_a.min()
        expected += np.log(np.trapezoid(
            np.exp(-(chi2_a - least) / 2) * prior, a[:, 0])) - least / 2
    assert log_likelihood == pytest.approx(expected, abs=1e-2)


def test_a_likelihood_of_no_weight_has_no_terms_of_solved_scales(driver):
    # An item of weight 0 counts nothing, not NaN
    spectra = model(driver)
    obj, params = objective(
        driver, spectra, 1e-3 * spectra.max(),
        likelihood=LikelihoodGauss(weights=0.0))
    assert obj.merits(params.evaluate())[:2] == (0.0, 0.0)


def test_flux_scales_need_light_and_a_name():
    data = DatasetPixelMoments({1: Data(np.zeros((4, 4)))})
    with pytest.raises(ValueError, match="it takes no flux scale"):
        ObservationPixelMoments.from_data(
            data, spectral=SpectralAxis(convention='relativistic'),
            flux_scale='one', name='obs')
    with pytest.raises(ValueError, match="needs a name"):
        ObservationPixelSpectra.from_data(
            DatasetPixelSpectra(
                Data(np.zeros((5, 4, 4))),
                spectral=SpectralAxis(convention='relativistic')),
            flux_scale='per_spectrum')


def test_only_linear_parameters_of_gaussian_likelihoods_are_solved(
        driver, tmp_path):
    spectra = model(driver)
    plan, dataset = group_plan(driver, spectra, 1.0)
    with pytest.raises(ValueError, match="vsys cannot be solved"):
        Objective(
            plan, Likelihoods(plan.group(), [dataset]),
            dict(vsys=SolveGauss(0, 10)))
    (tmp_path / 'like.py').write_text(
        "def like(key, data, model, error, mask, params):\n"
        "    return model - data\n")
    user = LikelihoodUser.from_file(
        str(tmp_path / 'like.py'), 'like', 'residuals')
    with pytest.raises(ValueError, match="not known to be linear"):
        objective(driver, spectra, 1.0, likelihood=user)
    # And a fit needs an objective that solves those of its parameters
    obj, params = objective(driver, spectra, 1.0, vsys=dict(value=0))
    with pytest.raises(ValueError, match="must solve the solved elements"):
        FitProblem(
            Objective(obj.group_plan(), obj.likelihoods()), params)


def test_mocks_take_flux_scales_per_spectrum_of_1_only(driver):
    # Of the noise of the errors of the data, 1
    from gbkfit.observation import draw_mocks
    obj, params = objective(driver, np.zeros(SIZE[::-1]), 1.0, scale=1)
    options = dict(nsamples=2, seed=1)
    datasets = obj.likelihoods().datasets()
    draw_mocks(obj.group_plan(), params.evaluate(), datasets, **options)
    values = params.evaluate() | dict(
        obs_flux_scale=np.full(SIZE[0] * SIZE[1], 2.0))
    with pytest.raises(ValueError, match="of 1 only"):
        draw_mocks(obj.group_plan(), values, datasets, **options)


def test_the_outputs_have_the_solved_scales(driver):
    # The model in the outputs is that which the residuals compare
    # (times the solved scales), and the scales are an image
    from gbkfit import Setup
    spectra = model(driver)
    error = 1e-3 * spectra.max()
    obj, params = objective(driver, 2 * spectra, error)
    setup = Setup(obj.group(), params, obj.likelihoods(), driver=driver)
    outputs = {
        x.kind: x.value for x in setup.outputs(setup.evaluate()).values()}
    scales = best_scales(spectra, 2 * spectra, error)
    np.testing.assert_allclose(
        outputs['model'].data, spectra * scales, rtol=1e-5,
        atol=1e-6 * spectra.max())
    np.testing.assert_allclose(outputs['flux_scale'], scales, rtol=1e-6)
    # Where the data decide the scales: the prior pulls them by less
    # than 1e-3, 1 / (a SIGMA^2) of a = sum m^2 / e^2
    lit = (spectra ** 2).sum(axis=0) / error ** 2 * SIGMA ** 2 > 1e3
    np.testing.assert_allclose(outputs['flux_scale'][lit], 2, rtol=1e-3)


def test_the_scales_of_slitless_rows_scale_their_rows():
    # Slitless spectra dispersed along x (the golden case slitless_rows:
    # 24 rows of 32 pixels) have a solved scale for each row, which
    # scales its row in the model of the outputs
    import gbkfit
    setup = gbkfit.load(str(GOLDEN / 'slitless_rows' / 'config.yaml'))
    unscaled = setup.group_plan().model_h(
        setup.params().evaluate())[0]['spectra'].data
    outputs = {
        x.kind: x.value for x in setup.outputs(setup.evaluate()).values()}
    scales = outputs['flux_scale']
    assert scales.shape == (24,)
    np.testing.assert_allclose(
        outputs['model'].data, unscaled * scales[:, None], rtol=1e-12)
