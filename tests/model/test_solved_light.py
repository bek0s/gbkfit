"""
Tests of the amplitudes of the light of components solved by the
objective (see Component.linear_params and Objective): together, as
the least squares of the parts of the model (one for each amplitude), in
one or several observations, and refused where the model is not linear
in them.
"""

import copy

import numpy as np
import pytest
import scipy.optimize

from gbkfit.dataset import Data, DatasetPixelBrightness
from gbkfit.grid import SpectralAxis
from gbkfit.model import galaxy_parser
from gbkfit.model import LosvdTracer
from gbkfit.objective import (
    LikelihoodGauss, Likelihoods, Objective, comparison_of)
from gbkfit.observation import (
    Depth, ObservationGroup, ObservationPixelBrightness)
from gbkfit.params import ParamSpace


# A core of two Gaussians (an MGE) and a Sersic envelope, in a band
CORE = dict(
    type='continuum_spheroid', name='core', rmax=20,
    profile=dict(type='mge', ngauss=2))
ENVELOPE = dict(
    type='continuum_spheroid', name='envelope', rmax=20,
    profile=dict(type='sersic'))
# The centre of both; the envelope, a sphere, has no axis
TRUTH = dict(
    core_xpos=0.2, core_ypos=-0.3, core_posa=30, core_incl=50,
    envelope_xpos=0.2, envelope_ypos=-0.3, core_i0=[4.0, 1.5],
    core_sigma=[0.6, 1.8], core_q=[0.8, 0.6], envelope_ie=0.3,
    envelope_re=4.0, envelope_n=1.5)
AMPLITUDES = (('core_i0', 0), ('core_i0', 1), ('envelope_ie', None))
ERROR = 0.05

# Each amplitude solved above 0 (profiled: their integral has no exact
# formula), of a broad prior
SOLVE = dict(solve=dict(
    type='gauss', mean=0, std=100, min=0, likelihood='profiled'))


def image_data(data):
    """An image of pixels of 0.5 arcsec of the given data."""
    return DatasetPixelBrightness(
        Data(data, error=np.full_like(data, ERROR)), step=(0.5, 0.5))


def observation(size, data=None):
    """
    An image of size pixels of 0.5 arcsec, or made for the given data,
    if any (see image_data).
    """
    if data is None:
        return ObservationPixelBrightness(size=size, step=(0.5, 0.5))
    return ObservationPixelBrightness.from_data(image_data(data))


def models(driver, sizes, values, galaxy=(CORE, ENVELOPE)):
    """The images of the galaxy of the given sizes, at the values."""
    group = ObservationGroup(
        [galaxy_parser.load(dict(components=copy.deepcopy(list(galaxy))))],
        [observation(size) for size in sizes])
    return [m['brightness'].data.astype(float)
            for m in group.plan(driver).model_h(values)]


def with_amplitudes(values, amplitudes):
    """
    The values with the amplitudes (see AMPLITUDES) at the given ones.
    """
    values = copy.deepcopy(values)
    values['core_i0'] = list(amplitudes[:2])
    values['envelope_ie'] = float(amplitudes[2])
    return values


def test_solved_amplitudes_are_the_least_squares_of_their_parts(driver):
    # Two images (e.g. of two instruments) of the core and the envelope:
    # the three amplitudes of the light, of two components, fall on the
    # same pixels of both images, so they are solved together, from
    # both: those of the bounded least squares of the parts of the model
    # (the image of each amplitude alone), of the data and the prior
    sizes = ((32, 32), (24, 28))
    rng = np.random.default_rng(3)
    data = [m + ERROR * rng.normal(size=m.shape)
            for m in models(driver, sizes, TRUTH)]
    datasets = [image_data(d) for d in data]
    group = ObservationGroup(
        [galaxy_parser.load(dict(components=copy.deepcopy([CORE, ENVELOPE])))],
        [ObservationPixelBrightness.from_data(d) for d in datasets])
    params = ParamSpace.from_properties(
        group.pdescs(), TRUTH | dict(core_i0=SOLVE, envelope_ie=SOLVE))
    objective = Objective(
        group.plan(driver), Likelihoods(group, datasets), params.solves())
    evaluation = objective.evaluate(params.evaluate())
    chi2 = evaluation.merits.chi2
    parts = np.array([
        np.concatenate([m.ravel() for m in models(
            driver, sizes, with_amplitudes(TRUTH, np.eye(3)[k]))])
        for k in range(3)])
    rows = np.vstack((parts.T / ERROR, np.eye(3) / 100))
    target = np.concatenate((
        np.concatenate([d.ravel() for d in data]) / ERROR, np.zeros(3)))
    expected = scipy.optimize.lsq_linear(rows, target, bounds=(0, np.inf))
    solved = evaluation.solved
    np.testing.assert_allclose(
        [solved['core_i0[0]'], solved['core_i0[1]'], solved['envelope_ie']],
        expected.x, rtol=1e-4)
    np.testing.assert_allclose(expected.x, [4.0, 1.5, 0.3], rtol=0.05)
    assert chi2 == pytest.approx(2 * expected.cost, rel=1e-4)
    assert 0 < evaluation.nnuisance <= 3


@pytest.mark.parametrize('change, message', [
    # The Jeans kinematics take the light: the stars move with it
    (dict(type='continuum_jeans_spheroid'),
     "jeans kinematics take its light"),
    # A mass follows the light: it moves the gravity
    (dict(mass=True), "a mass follows the light"),
    # Moments are ratios of sums of the light
    (dict(moments=True), "not linear in the light"),
])
def test_amplitudes_of_models_not_linear_in_them_are_refused(
        driver, change, message):
    core = CORE | dict(type=change.get('type', CORE['type']))
    galaxy = dict(components=[core])
    if 'type' in change or 'mass' in change:
        galaxy |= dict(
            mass=[dict(type='traced_spheroid', name='stars', component='core')]
            if 'mass' in change else [dict(type='point', name='bh')],
            distance=dict(type='parameter'))
    data = np.zeros((16, 16))
    if 'moments' in change:
        from gbkfit.dataset import DatasetPixelMoments
        from gbkfit.observation import ObservationPixelMoments
        core |= dict(vptraits=dict(type='uniform', direction='tan'),
                     dptraits=dict(type='uniform'))
        dataset = DatasetPixelMoments({1: Data(data, error=data + 1)})
        obs = ObservationPixelMoments.from_data(
            dataset, spectral=SpectralAxis(convention='relativistic'),
            depth=Depth(step=0.5), tracer=LosvdTracer())
    else:
        dataset = image_data(data)
        obs = ObservationPixelBrightness.from_data(dataset)
    group = ObservationGroup([galaxy_parser.load(galaxy)], [obs])
    pdescs = group.pdescs()
    properties = {name: 1.0 for name in pdescs if not pdescs[name].size() > 1}
    properties |= {name: [1.0] * pdescs[name].size()
                   for name in pdescs if pdescs[name].size() > 1}
    properties['core_i0'] = SOLVE
    params = ParamSpace.from_properties(pdescs, properties)
    with pytest.raises(ValueError, match=message):
        Objective(
            group.plan(driver),
            Likelihoods(
                group, [dataset], LikelihoodGauss(missing_residual=3)),
            params.solves())


def test_amplitudes_with_a_solved_flux_scale_are_refused(driver):
    # The model is the scale times the amplitudes: not linear in both
    data = np.zeros((16, 16))
    dataset = DatasetPixelBrightness(Data(data, error=data + 1))
    obs = ObservationPixelBrightness.from_data(
        dataset, flux_scale='one', name='obs')
    group = ObservationGroup(
        [galaxy_parser.load(dict(components=[copy.deepcopy(CORE)]))], [obs])
    params = ParamSpace.from_properties(group.pdescs(), dict(
        core_xpos=0, core_ypos=0, core_posa=0, core_incl=0,
        core_sigma=[1, 2], core_q=[1, 1],
        core_i0=SOLVE, obs_flux_scale=dict(solve=dict(
            type='gauss', mean=1, std=0.5, min=0))))
    with pytest.raises(ValueError, match="not linear in both"):
        Objective(
            group.plan(driver), Likelihoods(group, [dataset]),
            params.solves())


def test_the_pieces_of_a_model_are_its_parts_and_are_weighed(driver):
    # The plan gives the image of the core and the envelope as linear in
    # the amplitudes of the core: the base, the envelope alone, and the
    # image of each amplitude alone; the comparison weighs them by the
    # errors of the data
    image = models(driver, [(32, 32)], TRUTH)[0]
    dataset = image_data(image)
    group = ObservationGroup(
        [galaxy_parser.load(dict(components=copy.deepcopy([CORE, ENVELOPE])))],
        [ObservationPixelBrightness.from_data(dataset)])
    plan = group.plan(driver)
    pieces = plan.linear_pieces_d(TRUTH, AMPLITUDES[:2], [0])[0]
    base = driver.mem_copy_d2h(pieces.base['brightness'].data)
    parts = driver.mem_copy_d2h(pieces.pieces['brightness'])
    atol = 1e-6 * image.max()
    np.testing.assert_allclose(
        base, models(driver, [(32, 32)], with_amplitudes(
            TRUTH, [0, 0, TRUTH['envelope_ie']]))[0], atol=atol)
    for k in range(2):
        np.testing.assert_allclose(parts[k], models(
            driver, [(32, 32)], with_amplitudes(TRUTH, np.eye(3)[k]))[0],
            atol=atol)
    obs = group.observations()[0]
    comparison_ = comparison_of(obs, dataset, LikelihoodGauss(), driver)
    comparison_.prepare()
    rows = driver.mem_alloc_d((2, image.size), np.float64)
    comparison_.weighted_pieces(pieces, TRUTH, rows)
    np.testing.assert_allclose(
        driver.mem_copy_d2h(rows), parts.reshape(2, -1) / ERROR,
        atol=atol / ERROR)


def test_what_can_be_solved_is_known_without_devices():
    # Every parameter has a form or a reason, from the galaxies, the
    # observations and their likelihoods alone; the rules of the solves
    # give every problem at once, as the objective raises them
    from gbkfit.model import Additive
    from gbkfit.objective import check_solves, solvable
    from gbkfit.observation import FluxScale
    from gbkfit.params import SolveGauss
    data = np.zeros((16, 16))
    dataset = image_data(data)
    group = ObservationGroup(
        [galaxy_parser.load(dict(components=copy.deepcopy([CORE, ENVELOPE])))],
        [ObservationPixelBrightness.from_data(
            dataset, flux_scale='one', name='obs'),
         ObservationPixelBrightness(size=(8, 8), name='other')])
    likelihoods = Likelihoods(group, [dataset, None])
    answers = solvable(group, likelihoods)
    assert set(answers) == set(group.pdescs())
    assert isinstance(answers['core_i0'], Additive)
    assert answers['obs_flux_scale'] == FluxScale(('brightness',), None, 1)
    assert answers['core_xpos'] == "the model is not linear in it"
    solve = SolveGauss(1, 1)
    problems = check_solves(group, likelihoods, {
        'core_i0[0]': solve, 'obs_flux_scale': solve, 'core_xpos': solve,
        'nothing': solve})
    assert problems == [
        "these elements are not parameters: ['nothing']",
        "core_xpos cannot be solved: the model is not linear in it; fit it "
        "instead",
        "core_i0 cannot be solved with the solved flux scale of observation "
        "'obs' (obs_flux_scale): the model is not linear in both"]
    assert check_solves(group, likelihoods, {'envelope_ie': solve}) == []


def test_a_setup_of_mock_data_solves_what_its_observations_take():
    # Its fits compare every observation; without data yet, it was told
    # that no observation with data takes them
    from gbkfit.model import Additive
    from gbkfit.objective import check_solves, solvable
    from gbkfit.params import SolveGauss
    group = ObservationGroup(
        [galaxy_parser.load(dict(components=copy.deepcopy([CORE, ENVELOPE])))],
        [observation((8, 8))])
    likelihoods = Likelihoods(group, mocked=True)
    assert isinstance(solvable(group, likelihoods)['core_i0'], Additive)
    assert check_solves(
        group, likelihoods, {'core_i0[0]': SolveGauss(1, 1)}) == []
