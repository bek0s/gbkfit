"""
Tests for the result of a fit: its errors, warnings, derived values and
summaries.
"""

import dataclasses
import math

import numpy as np
import pytest
from astropy.table import Table

from gbkfit import outputs
from gbkfit.dataset import Data, DatasetPixelBrightness, DatasetPixelSpectra
from gbkfit.driver import DriverHost
from gbkfit.fitting import FitProblem, UncertaintyOptions, fitter_parser
from gbkfit.fitting._judgement import fit_warnings
from gbkfit.fitting._orientations import in_range
from gbkfit.fitting.fitters.grid import FitterGrid
from gbkfit.fitting.fitters.lmfit import FitterLMFitLeastSquares
from gbkfit.fitting.fitters.scipy import FitterScipyLeastSquares
from gbkfit.fitting.result import (
    Bootstrap, Covariance, Evidence, FitResult, FitSolution, FitWarning,
    Posterior)
from gbkfit.grid import SpectralAxis
from gbkfit.instrument import PSFGauss
from gbkfit.io import Beam
from gbkfit.model import galaxy_parser
from gbkfit.objective import LikelihoodUser, Likelihoods, Objective
from gbkfit.observation import (
    ObservationGroup, ObservationPixelBrightness, observation_parser)
from gbkfit.params import ParamSpace
from support.fits import (
    GALAXY, START, TRUE, bounded_properties, mock_fit, mock_objective)


def test_the_reduced_chi2_is_of_the_data_alone():
    # A solved flux scale under a prior far from what the data say (the
    # brightness fixed at its truth, so the scale is 1): the residual of
    # its prior is in the chi-square, but not of the data, and the
    # degrees of freedom leave its value out (nnuisance)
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


def test_a_covariance_without_laplace_samples():
    objective, params = mock_fit(bounded_properties())
    best = FitterScipyLeastSquares(
        uncertainty=UncertaintyOptions(laplace_samples=0)
    ).fit(objective, params).best()
    assert best.covariance is not None
    assert best.laplace is None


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


def test_errors_propagate_to_tied_and_fixed_elements():
    pytest.importorskip('lmfit')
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


def test_a_covariance_tells_how_far_from_a_minimum_it_is():
    # The share of the chi-square that a linear step would remove: none
    # at the best fit; most of it at the starts of a fit; and not what a
    # bound that holds an element keeps from it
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
        type='line_thin_disk',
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
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties(),
        derived=dict(bad='np.take(np.array([xpos]), 5)'))
    result = fitter_parser.load(dict(type='scipy.least_squares')).fit(
        objective, params)
    assert result.best().derived == {}
    assert result.best().covariance.derived_std == {}
    assert "derived value 'bad'" in result.diagnostics['derived_errors'][0]


def test_a_result_says_how_many_pixels_a_beam_of_its_data_covers():
    # Whose noise the fit counts as independent
    beam = Beam(4.0, 2.0)
    image = Data(np.zeros((8, 8)), beam=beam)
    dataset = DatasetPixelBrightness(image, step=0.5)
    assert dataset.beam_pixels() == pytest.approx(beam.area() / 0.25)
    assert DatasetPixelBrightness(Data(
        np.zeros((8, 8)), beam=beam, spatial_correlation=PSFGauss(3.0))
    ).beam_pixels() is None
    objective, params = mock_fit(bounded_properties())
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


def test_summaries_show_the_free_elements_decoded():
    # Of a parameter with a mode (offsets: v[1] = v[0] + 5), the best
    # value of v[1] and its error, as the quantiles beside them, not
    # those of its coded offset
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
    # element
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
    # 68% range over the circle, refits at 1 and 359 a std of ~180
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


def test_samples_without_rows_are_summarised_as_nan():
    # Laplace samples that all fell outside the bounds: the summary
    # failed to reshape them, and the fit failed to write its result
    # after 67 minutes; TNG 371330, 2026-11-02
    posterior = Posterior(
        ('posa', 'x'), np.empty((0, 2)), None, False, periods=dict(posa=360))
    summary = posterior.summary()
    assert set(summary) == {'posa', 'x'}
    assert all(np.isnan(v) for values in summary.values() for v in values)
