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

from gbkfit.dataset import Data, DatasetPixelBrightness, DatasetPixelMoments
from gbkfit.grid import SpectralAxis
from gbkfit.model import (
    Additive, LosvdTracer, component_parser, galaxy_parser)
from gbkfit.objective import (
    LikelihoodGauss, Likelihoods, Objective, check_solves, comparison_of,
    solvable)
from gbkfit.observation import (
    Depth, FluxScale, ObservationGroup, ObservationPixelBrightness,
    ObservationPixelMoments, ObservationPixelSpectra)
from gbkfit.params import ParamSpace, SolveGauss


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

# A disk of an exponential and a ring, or of other density traits, thin
# or thick, and a cone, all in motion
EXPONENTIAL = dict(type='exponential')
RING = dict(type='gauss_ring')
SPIRAL = dict(type='spiral', order=2, wavenumber='given')
BLOBS = dict(type='mixture_gauss', nblobs=2)
MAP = dict(type='map', size=[3, 3], step=4)
GAUSS = dict(type='gauss', zmax=6)
PRESSURE = dict(pressure_support=dict(type='jeans'))
THIN = dict(
    type='line_thin_disk', rnodes=[0, 3, 6, 9], rptraits=[EXPONENTIAL, RING],
    vptraits=dict(type='arctan', direction='tan'),
    dptraits=dict(type='uniform'))
THICK = THIN | dict(type='line_thick_disk', rhtraits=GAUSS)
BALANCED = {name: value for name, value in THICK.items()
            if name != 'dptraits'} | dict(equilibrium=dict(gravity='rotation'))
CONE = THICK | dict(
    type='line_cone', vptraits=dict(type='uniform', direction='out'))
ABSORBING = dict(
    self_absorption=dict(coefficients=dict(type='uniform')))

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


@pytest.mark.parametrize('component', [
    THIN,
    THIN | dict(rptraits=MAP),
    THIN | PRESSURE | dict(rptraits=[EXPONENTIAL, SPIRAL]),
    THICK,
    THICK | dict(rhtraits=dict(type='equilibrium', gravity='rotation',
                               zmax=6)),
    THICK | dict(clouds=dict(type='fixed_count', nclouds=2000)),
    BALANCED,
    CONE,
    dict(type='line_point', kinematics=dict(type='gauss'))])
def test_a_model_is_the_sum_of_its_amplitudes(driver, component):
    # Of disks, cones and points: the cube is that of each amplitude
    # alone, times it
    galaxy = galaxy_parser.load(dict(components=[copy.deepcopy(component)]))
    group = ObservationGroup([galaxy], [ObservationPixelSpectra(
        size=(16, 16), spectral=SpectralAxis(
            size=20, step=30, convention='relativistic'),
        depth=Depth(step=1))])
    pdescs = group.pdescs()
    values = {
        name: pdesc.default() if pdesc.is_scalar()
        else np.full(pdesc.size(), pdesc.default())
        for name, pdesc in pdescs.items()}
    amplitudes = {
        name: np.linspace(1, 3, pdescs[name].size())
        for name, form in galaxy.linear_params().items()
        if isinstance(form, Additive)}
    assert amplitudes
    values |= {
        name: 1.5 if pdescs[name].is_scalar() else amplitude
        for name, amplitude in amplitudes.items()}
    elements = [
        (name, None if pdescs[name].is_scalar() else k)
        for name, amplitude in amplitudes.items()
        for k in range(len(amplitude))]
    plan = group.plan(driver)
    model = plan.model_h(values)[0]['spectra'].data
    pieces = plan.linear_pieces_d(values, elements, [0])[0]
    total = driver.mem_copy_d2h(pieces.base['spectra'].data) + np.tensordot(
        [values[name] if k is None else values[name][k]
         for name, k in elements],
        driver.mem_copy_d2h(pieces.pieces['spectra']), axes=1)
    assert model.max() > 0
    np.testing.assert_allclose(total, model, atol=2e-6 * model.max())


@pytest.mark.parametrize('component, message', [
    (THIN | dict(rptraits=dict(type='nw_uniform')), "beyond the last radius"),
    (THIN | dict(rptraits=BLOBS), "only where a blob has light"),
    (THIN | dict(rptraits=[EXPONENTIAL, RING, SPIRAL]), "light of its spiral"),
    (THIN | PRESSURE, "velocities take the shape of its density"),
    (BALANCED | dict(rhtraits=[GAUSS, GAUSS]),
     "velocities take the shape of its density"),
    (THICK | dict(clouds=dict(type='fixed_flux', cflux=0.01)),
     "number of its clouds follows its light"),
    (THICK | dict(rptraits=MAP, clouds=dict(type='fixed_count', nclouds=100)),
     "clouds are where its light is"),
    (THICK | ABSORBING, "light absorbs itself"),
    (CONE | ABSORBING, "light absorbs itself"),
    (dict(type='line_spheroid', rmax=10, profile=dict(type='sersic'),
          vptraits=dict(type='uniform', direction='tan'),
          dptraits=dict(type='uniform')) | ABSORBING, "light absorbs itself"),
    (dict(type='dust_thick_disk', rnodes=[0, 5], rptraits=EXPONENTIAL,
          rhtraits=GAUSS), "optical depth of its dust"),
    (dict(type='dust_spheroid', rmax=10, profile=dict(type='sersic')),
     "optical depth of its dust")])
def test_components_say_why_they_are_not_linear_in_their_amplitudes(
        component, message):
    reasons = component_parser.load(
        copy.deepcopy(component)).linear_params().values()
    assert reasons
    for reason in reasons:
        assert message in reason


def test_the_density_of_a_fluid_leaves_the_light_linear():
    # The pressure support of a disk whose gas is mass disks of its
    # galaxy does not take its light
    disk = component_parser.load(
        copy.deepcopy(THIN | PRESSURE | dict(fluid='gas')))
    assert disk.linear_params() == dict(rpt_a=Additive(), rpt2_a=Additive())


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
        (None, "these elements are not parameters: ['nothing']"),
        ('core_xpos',
         "core_xpos cannot be solved: the model is not linear in it; fit it "
         "instead"),
        ('core_i0',
         "core_i0 cannot be solved with the solved flux scale of observation "
         "'obs' (obs_flux_scale): the model is not linear in both")]
    assert check_solves(group, likelihoods, {'envelope_ie': solve}) == []


def test_a_setup_of_mock_data_solves_what_its_observations_take():
    # Its fits compare every observation; without data yet, it was told
    # that no observation with data takes them
    group = ObservationGroup(
        [galaxy_parser.load(dict(components=copy.deepcopy([CORE, ENVELOPE])))],
        [observation((8, 8))])
    likelihoods = Likelihoods(group, mocked=True)
    assert isinstance(solvable(group, likelihoods)['core_i0'], Additive)
    assert check_solves(
        group, likelihoods, {'core_i0[0]': SolveGauss(1, 1)}) == []
