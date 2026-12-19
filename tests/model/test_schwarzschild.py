"""
Tests of the Schwarzschild kinematics of spheroids (its configuration,
the gravity and the observations it takes), of the recording of the
orbits in the bins of their stars with data
(objective._blocks.orbit_series) and of the objective that solves
their weights (objective._blocks.orbits): the sky of the bins, the
light of the spheroid in them, the solved weights and the model of the
bins there.
"""

import copy
import types

import astropy.units as u
import numpy as np
import pytest
import scipy.integrate
import yaml

from gbkfit.config import ConfigError
from gbkfit.dataset import Data, DatasetRegionMoments, RegionsBins
from gbkfit.grid import SpectralAxis, sky_positions
from gbkfit.instrument import Instrument, PSFGauss
from gbkfit.model import LosvdTracer, galaxy_parser, orbit_weights
from gbkfit.model.components.spheroids._schwarzschild import (
    _averaged_light)
from gbkfit.objective import (
    FittedNoise, LikelihoodGauss, Likelihoods, Objective, check_solves)
from gbkfit.observation import (
    Depth, ObservationGroup, ObservationPixelSpectra,
    ObservationRegionMoments)
from gbkfit.objective._blocks.orbit_series import _bins_light
from gbkfit.params import ParamSpace, solve_parser
from test_spheroids import hernquist_mge


# A spheroid of two Gaussians of light of Schwarzschild kinematics in
# the gravity of a Hernquist sphere (a Zhao profile) of 4e10 Msun and a
# scale radius of 1 kpc, and a black hole, at 10 Mpc (A: 1 kpc in
# arcsec)
A = 1 / (10 * 1e3 * np.pi / 648000)
SPHEROID = dict(
    type='continuum_orbit_spheroid', name='stars', rmax=30 * A,
    profile=dict(type='mge', ngauss=2), norbits=200, turns=20)
GALAXY = dict(
    components=[SPHEROID],
    mass=[dict(type='halo', name='light',
               profile=dict(type='zhao', parameterisation='density_radius')),
          dict(type='point', name='bh')],
    distance=dict(type='parameter'))
PROPERTIES = dict(
    stars_xpos=0.5, stars_ypos=-0.3, stars_posa=30, stars_incl=60,
    stars_vsys=0, distance=10,
    stars_i0=[3.0, 1.0], stars_sigma=[0.3 * A, 1.5 * A], stars_q=[1.0, 1.0],
    mass_light_log_rho=np.log10(4e10 / (2 * np.pi)), mass_light_rs=1.0,
    mass_light_alpha=1.0, mass_light_beta=4.0, mass_light_gamma=1.0,
    mass_bh_log_m=np.log10(5e8))
SOLVE = dict(solve=dict(
    type='gauss', mean=1, std=1, min=0, likelihood='profiled'))


# The data items of the series of the stars, by order (V, sigma, h3, h4)
KEYS = {1: 'moment1', 2: 'moment2', 3: 'h3', 4: 'h4'}


def bins(rota=0.0):
    """12 bins of 2 arcsec pixels: the quadrants of 3 annuli."""
    pixels = (np.arange(32) - 15.5) * 2
    x, y = np.meshgrid(pixels, pixels)
    r = np.hypot(x, y)
    index = np.where(
        r < 30, (x > 0) + 2 * (y > 0) + 4 * (r > 8) + 4 * (r > 16), -1)
    return RegionsBins(index, step=(2, 2), rpix=(15.5, 15.5), rota=rota)


def moments_data(regions, data=None):
    """
    pPXF kinematics of the stars in the bins (by default V 0 and sigma
    150 km/s, h3 and h4 0; or V, sigma, h3 and h4 by order), of the
    errors 5 km/s and 0.03.
    """
    n = regions.nregions()
    data = data or {1: np.zeros(n), 2: np.full(n, 150.0), 3: np.zeros(n),
                    4: np.zeros(n)}
    errors = {1: 5.0, 2: 5.0, 3: 0.03, 4: 0.03}

    def item(m):
        return Data(np.asarray(data[m], float), error=np.full(n, errors[m]))
    # V and sigma, and the coefficients h3 and h4
    return DatasetRegionMoments(
        {m: item(m) for m in (1, 2)}, regions, {m: item(m) for m in (3, 4)})


def observation(regions, psf=1.0, oversampling=(1, 1), data=None):
    """
    The moments of the stars in the bins, made for their data
    (see moments_data), through a Gaussian PSF of the given dispersion
    (arcsec).
    """
    return ObservationRegionMoments.from_data(
        moments_data(regions, data), method='gauss_hermite',
        spectral=SpectralAxis(convention='log', rest='5000 Angstrom'),
        depth=Depth(step=2),
        instrument=Instrument(psf=None if psf is None else PSFGauss(psf)),
        tracer=LosvdTracer(), dtype='float64',
        oversampling=oversampling)


def likelihoods_of(group, datasets=None):
    """
    The likelihoods of the observations of a group of moments of bins
    (and others), with their data (by default, those of moments_data of
    the observation of bins alone): Gaussian, with the residual of a
    value missing from a model (see LikelihoodGauss).
    """
    if datasets is None:
        datasets = [moments_data(bins())]
    return Likelihoods(group, datasets, LikelihoodGauss(missing_residual=3))


def moments_of(obs, **options):
    """
    The moments of the bins of an observation of the tests
    (see observation), with the given options of every observation on
    the sky.
    """
    return ObservationRegionMoments(
        obs.spectral(), regions=obs.regions(), orders=obs.orders(),
        method=obs.method(), flux_floor=obs.flux_floor(), **options)


def without_data(obs, noise=None):
    """
    An observation as another, without data, of the given noise of mock
    data, if any: its model is that of the orbits as they are
    (see OrbitMomentsPlan), not in the series of data.
    """
    return moments_of(
        obs, depth=obs.depth(), instrument=obs.instrument(),
        tracer=LosvdTracer(), dtype='float64',
        oversampling=obs.oversampling(), noise=noise)


def galaxy(**changes):
    """The galaxy of the spheroid, with changes to its configuration."""
    return galaxy_parser.load(copy.deepcopy(GALAXY) | changes)


def test_a_schwarzschild_spheroid_round_trips():
    loaded = galaxy()
    dumped = galaxy_parser.dump(loaded)['components'][0]
    assert dumped['type'] == 'continuum_orbit_spheroid'
    assert (dumped['norbits'], dumped['turns'], dumped['seed'],
            dumped['tolerance'], dumped['dither']) == (200, 20.0, 0, 1e-12, 1)
    # An element for each orbit and its twin
    assert loaded.pdescs()['stars_weights'].size() == 400
    assert orbit_weights(loaded.components()[0]) == 'weights'


@pytest.mark.parametrize('options, message', [
    (dict(norbits=0), "norbits: must be at least 1"),
    (dict(turns=-1), "turns: must be greater than 0"),
    (dict(seed=-1), "seed: must be at least 0"),
    (dict(tolerance=0), "tolerance: must be greater than 0 and less than 1"),
    (dict(tolerance=1), "tolerance: must be greater than 0 and less than 1"),
    (dict(dither=0), "dither: must be at least 1"),
])
def test_invalid_schwarzschild_kinematics_are_refused(options, message):
    spheroid = SPHEROID | options
    with pytest.raises(ConfigError, match=message):
        galaxy(components=[spheroid])


def test_orbits_take_the_forces_of_a_potential():
    # The algebraic form of MOND gives the plane only: off it, the
    # Newtonian forces times its function have curl; QUMOND is a field
    with pytest.raises(ValueError, match="in the plane only"):
        galaxy(gravity=dict(
            type='mond', interpolation='simple', form='algebraic'))
    galaxy(gravity=dict(type='mond', interpolation='simple'))


def test_what_orbits_need_and_gravities_give_can_be_asked():
    # As data, before a galaxy of them is made: e.g. the gravities that
    # give the orbits what they need
    from gbkfit.model import Capability, GravityMOND, GravityNewton
    loaded = galaxy()
    spheroid, = loaded.components()
    assert [need.capability for need in spheroid.needs()] == [
        Capability.MASS, Capability.POTENTIAL]
    mass_model = loaded.mass_model()
    assert GravityNewton().gives(mass_model)[Capability.POTENTIAL] is None
    assert GravityMOND('simple').gives(
        mass_model)[Capability.POTENTIAL] is None
    assert "in the plane only" in GravityMOND('simple', 'algebraic').gives(
        mass_model)[Capability.POTENTIAL]


def test_orbits_take_a_mass_disk_far_from_it():
    # The potential of the orbits reaches 1e4 rmax (here 300 Mpc),
    # beyond the tables of the forces of an exponential disk (1000 rd
    # from its axis), where its far field pulls: before, it raised
    disk = dict(
        type='disk', name='disk', surface=dict(type='exponential'),
        vertical=dict(type='thin'))
    state = galaxy(mass=GALAXY['mass'] + [disk]).plan_stage().evaluate(
        PROPERTIES | dict(
            stars_weights=np.ones(400), mass_disk_log_m=10,
            mass_disk_rd=3.0)).states[0]
    assert np.all(np.isfinite(state.potential.values))


def test_spectral_cubes_do_not_see_stars_on_orbits(driver):
    spectra = ObservationPixelSpectra(
        size=(8, 8), step=(2, 2),
        spectral=SpectralAxis(
            size=16, step=20, convention='relativistic'),
        depth=Depth(step=2),
        tracer=LosvdTracer())
    # The message names those that see them;
    # see Observable.orbit_stars
    with pytest.raises(ValueError, match=(
            r"seen by pixel_brightness \(their light\), region_moments "
            r"\(their moments\); pixel_spectra does not see them")):
        ObservationGroup([galaxy()], [spectra]).plan(driver)


def test_orbits_are_seen_without_what_their_recording_ignores(driver):
    # An LSF here; and a varying PSF, a primary beam, a lens, dust:
    # refused when the observation is planned, not ignored
    from gbkfit.instrument import LSFGauss
    seen = observation(bins())
    with_lsf = moments_of(
        seen, depth=seen.depth(),
        instrument=Instrument(
            psf=PSFGauss(1.0), lsf=LSFGauss(20.0 * u.km / u.s)),
        tracer=LosvdTracer(), dtype='float64'
    ).for_data(moments_data(bins()))
    with pytest.raises(ValueError, match="without an LSF"):
        ObservationGroup([galaxy()], [with_lsf]).plan(driver)


def test_an_image_sees_the_light_of_stars_on_orbits(driver):
    # As that of any component: it is no observation of their orbits
    from gbkfit.dataset import DatasetPixelBrightness
    from gbkfit.observation import ObservationPixelBrightness
    dataset = DatasetPixelBrightness(
        Data(np.ones((16, 16)), error=np.ones((16, 16))), step=(2, 2))
    image = ObservationPixelBrightness.from_data(dataset)
    group = ObservationGroup([galaxy()], [observation(bins()), image])
    params = ParamSpace.from_properties(group.pdescs(), PROPERTIES | dict(
        stars_weights=dict(solve=SOLVE['solve'])))
    objective = Objective(
        group.plan(driver),
        likelihoods_of(group, [moments_data(bins()), dataset]),
        params.solves())
    assert np.isfinite(objective.chi2(params.evaluate()))


def test_the_weights_are_solved_again_when_their_noise_moves(
        driver, monkeypatch):
    # The solve of the weights reads the noise of the bins (and their
    # orbits), not that of an image of the galaxy: a step in the noise
    # of the image keeps its solution, one in that of the bins solves
    # again
    import gbkfit.objective._blocks.orbits as orbit_blocks
    from gbkfit.dataset import DatasetPixelBrightness
    from gbkfit.observation import ObservationPixelBrightness
    solved = orbit_blocks.solve_together_rows
    solves = []

    def counted(*args):
        solves.append(args)
        return solved(*args)
    monkeypatch.setattr(orbit_blocks, 'solve_together_rows', counted)
    seen = observation(bins())
    stars = moments_of(
        seen, depth=seen.depth(), instrument=seen.instrument(),
        tracer=LosvdTracer(), dtype='float64', name='bins'
    ).for_data(moments_data(bins()))
    dataset = DatasetPixelBrightness(
        Data(np.ones((16, 16)), error=np.ones((16, 16))), step=(2, 2))
    image = ObservationPixelBrightness.from_data(dataset, name='image')
    group = ObservationGroup([galaxy()], [stars, image])
    likelihoods = Likelihoods(group, [moments_data(bins()), dataset], dict(
        bins=LikelihoodGauss(
            missing_residual=3,
            fitted_noise=dict(
                moment1=FittedNoise(scale=True, scale_min=0.5))),
        image=LikelihoodGauss(
            fitted_noise=dict(
                brightness=FittedNoise(scale=True, scale_min=0.5)))))
    params = ParamSpace.from_properties(
        group.pdescs() | likelihoods.pdescs(), PROPERTIES | dict(
        stars_weights=SOLVE, bins_noise_scale_moment1=1.0,
        image_noise_scale_brightness=1.0))
    objective = Objective(group.plan(driver), likelihoods, params.solves())
    values = params.evaluate()
    first = objective.evaluate(values).solved
    kept = objective.evaluate(
        values | dict(image_noise_scale_brightness=2.0)).solved
    assert len(solves) == 1 and kept == first
    again = objective.evaluate(
        values | dict(bins_noise_scale_moment1=2.0)).solved
    assert len(solves) == 2 and again != first


def test_bins_of_stars_on_orbits_have_a_positive_sigma(driver):
    # Each series is about the sigma of its bin: 0 gave NaN models
    n = bins().nregions()
    data = {1: np.zeros(n), 2: np.full(n, 150.0), 3: np.zeros(n),
            4: np.zeros(n)}
    data[2][3] = 0
    group = ObservationGroup([galaxy()], [observation(bins(), data=data)])
    params = ParamSpace.from_properties(group.pdescs(), PROPERTIES | dict(
        stars_weights=dict(solve=SOLVE['solve'])))
    with pytest.raises(ValueError, match="have a positive sigma"):
        Objective(
            group.plan(driver),
            likelihoods_of(group, [moments_data(bins(), data)]),
            params.solves())


def test_orbits_cut_by_the_most_steps_are_warned_of(
        driver, monkeypatch, caplog):
    # They lose the light of the rest of their time, which was silent
    from gbkfit.model.components.spheroids import OrbitLibraryState
    monkeypatch.setattr(OrbitLibraryState, 'max_steps', lambda self: 10)
    group = ObservationGroup([galaxy()], [observation(bins())])
    params = ParamSpace.from_properties(group.pdescs(), PROPERTIES | dict(
        stars_weights=dict(solve=SOLVE['solve'])))
    objective = Objective(
        group.plan(driver), likelihoods_of(group), params.solves())
    objective.chi2(params.evaluate())
    assert any('took the most steps' in r.message for r in caplog.records)


def test_dithered_orbits_start_about_their_first_start(driver, monkeypatch):
    # The first start of each orbit is that of the library without
    # dithering, and its others are about it (within 5 steps of their
    # spread, 0.05 of the radius and of the dispersion): drawn after
    # the first starts, which they do not change; an orbit is still one
    # weight and one row of the table of the orbits (with its twin)
    from gbkfit.model import Extras
    from gbkfit.model.components.spheroids import _schwarzschild
    states = []

    def orbit_library(*args):
        states.append(library(*args))
        return states[-1]
    library = _schwarzschild.orbit_library
    monkeypatch.setattr(_schwarzschild, 'orbit_library', orbit_library)
    obs = without_data(observation(bins()))
    for dither in (1, 3):
        extras = Extras()
        loaded = galaxy(components=[SPHEROID | dict(dither=dither)])
        assert loaded.pdescs()['stars_weights'].size() == 400
        ObservationGroup([loaded], [obs]).plan(driver).model_h(
            PROPERTIES | dict(stars_weights=np.ones(400)), extras)
        assert len(extras.get('orbits', component='stars')) == 400
    single, dithered = states[0], states[-1]
    assert dithered.dither == 3 and dithered.starts.shape == (600, 6)
    np.testing.assert_array_equal(dithered.starts[::3], single.starts)
    np.testing.assert_array_equal(dithered.shares, single.shares)
    first = np.repeat(single.starts, 3, axis=0)
    r = np.linalg.norm(first[:, :3], axis=1)
    offsets = np.linalg.norm(dithered.starts[:, :3] - first[:, :3], axis=1)
    assert np.all(offsets <= 5 * 0.05 * np.sqrt(3) * r)
    assert np.median(offsets) > 0.01 * np.median(r)


def test_the_weights_of_the_orbits_are_solved(driver):
    # The solve the message suggests is one (it had sigma for std), and
    # the weights can take it by several keys of equal solves
    group = ObservationGroup([galaxy()], [observation(bins())])
    params = ParamSpace.from_properties(group.pdescs(), PROPERTIES | dict(
        stars_weights=[1.0] * 400))
    with pytest.raises(ValueError, match="give them a solve") as error:
        Objective(
            group.plan(driver), likelihoods_of(group), params.solves())
    example = yaml.safe_load(str(error.value).split('e.g. ')[1])
    solve_parser.load(example['stars_weights']['solve'])
    halves = {
        f'stars_weights[{a}:{b}]': copy.deepcopy(SOLVE)
        for a, b in [(0, 200), (200, 400)]}
    params = ParamSpace.from_properties(
        group.pdescs(), PROPERTIES | halves)
    assert check_solves(group, likelihoods_of(group), params.solves()) == []


@pytest.mark.parametrize('rota, oversampling', [(0, (1, 1)), (30, (2, 2))])
def test_the_sky_grid_of_bins_holds_their_pixels(rota, oversampling):
    # Without a PSF, the share of its own bin in the light of the centre
    # of each pixel is 1, on a grid rotated and oversampled
    regions = bins(rota)
    grid = observation(regions, None, oversampling).orbit_sky_grid()
    x, y = sky_positions(regions.grid())
    cx, cy = grid.cells @ np.stack((x.ravel(), y.ravel(), np.ones(x.size)))
    cells = np.floor(cy).astype(int) * grid.shape[1] \
        + np.floor(cx).astype(int)
    index = regions.index().ravel()
    inside = index >= 0
    shares = grid.shares[cells[inside]].toarray()
    np.testing.assert_array_equal(
        shares[np.arange(inside.sum()), index[inside]], 1)
    np.testing.assert_array_equal(shares.sum(axis=1), 1)


def test_the_light_of_bins_is_that_of_the_spheroid():
    # Without a PSF, the integral of its surface density over their
    # pixels (here the mean over 64 x 64 points of each pixel, times its
    # area, as the orbits record it; not its value at the centres, 15%
    # off in the central pixels); with one, the light that it moves
    # between the bins (with the light of the grid as a whole kept
    # within 1%)
    regions = bins()
    spheroid = galaxy().components()[0]
    values = {name[len('stars_'):] if name.startswith('stars_') else name:
              value for name, value in PROPERTIES.items()}
    centre = np.array([PROPERTIES['stars_xpos'], PROPERTIES['stars_ypos']])
    x, y = sky_positions(regions.grid())
    index = regions.index()
    inside = index >= 0
    offsets = 2 * ((np.arange(64) + 0.5) / 64 - 0.5)
    dx, dy = (d.ravel() for d in np.meshgrid(offsets, offsets))
    density = spheroid.surface_density(
        values, x[inside][:, None] + dx - centre[0],
        y[inside][:, None] + dy - centre[1])
    direct = np.bincount(index[inside], density.mean(axis=1) * 4)
    exact = _bins_light(
        spheroid, values, observation(regions, None).orbit_sky_grid(), centre)
    np.testing.assert_allclose(exact, direct, rtol=1e-4)
    blurred = _bins_light(
        spheroid, values, observation(regions, 1.0).orbit_sky_grid(), centre)
    assert blurred.sum() == pytest.approx(direct.sum(), rel=0.01)
    assert not np.allclose(blurred, direct, rtol=1e-3)


def test_an_objective_models_the_bins_of_stars_on_orbits(driver):
    # The models of the bins of the solved weights, which are
    # non-negative, and the chi-square: the squared residuals of the
    # bins, and those of the constraints of the light and of the prior
    # of the weights; the data and the mirror symmetry of the orbits
    # (each with its twin) give V = h3 = 0; and the effective number of
    # the weights is at most the number of the residuals of the bins
    group = ObservationGroup([galaxy()], [observation(bins())])
    params = ParamSpace.from_properties(group.pdescs(), PROPERTIES | dict(
        stars_weights=SOLVE))
    objective = Objective(
        group.plan(driver), likelihoods_of(group), params.solves())
    evaluation = objective.evaluate(params.evaluate())
    chi2 = evaluation.merits.chi2
    residuals = objective.residuals(params.evaluate())
    assert chi2 == pytest.approx(np.sum(residuals ** 2))
    bins_residuals = objective.residual_vector_h(
        params.evaluate())[0].reshape(4, -1)
    np.testing.assert_allclose(bins_residuals[[0, 2]], 0, atol=1e-6)
    assert np.all(np.isfinite(bins_residuals))
    weights = np.array(list(evaluation.solved.values()))
    assert len(weights) == 400 and np.all(weights >= 0)
    assert 0 < evaluation.nnuisance <= objective.nresiduals()


def test_the_outputs_show_the_orbits_in_pixels_and_cells(driver):
    # The extra outputs of the orbits at the weights of their prior (1):
    # the cube of the pixels summed over the pixels of each bin is the
    # spectrum of the bin (of a symmetric PSF), so its moments are the
    # model of the bins without data; the cells hold most of the light
    # of the orbits; the tables have a row per cell, shell and orbit
    # (and its twin, of the opposite angular momentum)
    from gbkfit.model import Extras
    from gbkfit.moments import MomentsPlan
    moments = obs = without_data(observation(bins()))
    extras = Extras()
    model = ObservationGroup([galaxy()], [obs]).plan(driver).model_h(
        PROPERTIES | dict(stars_weights=np.ones(400)), extras)[0]
    cube = extras.get('cube').data
    index = moments.regions().index()
    spectra = np.stack(
        [cube[:, index == b].sum(axis=1) for b in range(index.max() + 1)],
        axis=1)
    plan = MomentsPlan(
        driver, (spectra.shape[1], 1), moments.orders(),
        moments.flux_floor(), moments.method(), np.float64)
    spectral = moments.spectral()
    step = spectral.step()
    zero = spectral.rval() - spectral.rpix() * step
    measured = plan.evaluate(
        (1.0, 1.0, step), (0.0, 0.0, zero),
        driver.mem_copy_h2d(np.ascontiguousarray(spectra[:, None, :])), None)
    for key, value in measured.data.items():
        np.testing.assert_allclose(
            driver.mem_copy_d2h(value)[0], model[key].data,
            rtol=1e-6, atol=1e-6)
    assert extras.get('unbinned_moment2').data.shape == index.shape
    cells = extras.get('orbit_cells', component='stars')
    profile = extras.get('orbit_profile', component='stars')
    assert len(cells) == len(profile) * 5
    total = cells['light_spheroid'].sum()
    assert 0.9 * total < cells['light'].sum() <= total * (1 + 1e-9)
    assert np.all(np.isfinite(profile['beta'][profile['light'] > 0]))
    orbits = extras.get('orbits', component='stars')
    assert len(orbits) == 400
    np.testing.assert_allclose(
        orbits['L_z'][1::2], -orbits['L_z'][::2], rtol=1e-12)
    assert np.all(np.abs(orbits['circularity']) < 1.05)


def test_the_dispersions_of_cold_cells_are_0():
    # Of the light of a cell at one velocity (0.1 km/s along r, phi and
    # R), rounding leaves <v^2> - <v>^2 slightly negative: the
    # dispersions are 0, not NaN; those of a cell without light stay NaN
    from astropy.table import Table
    from gbkfit.observation.sky._orbit_outputs import _add_moments
    sums = np.array([[1, 0.1, 0.1, 0.1, 0.01, 0, 0.01, 0.01, 0], [0] * 9])
    table = Table()
    _add_moments(table, sums, np.ones(2))
    for name in ('sigma_r', 'sigma_phi', 'sigma_R'):
        assert table[name][0] == 0
        assert np.isnan(table[name][1])


def test_mock_data_of_orbits_are_the_model_plus_noise(driver):
    # Mock moments of the bins of the noise of the cube of their pixels,
    # as for other stars (an rms of the peak: errors of 8 km/s in V,
    # 0.04 in h3): their errors (of 30 draws) hold the model without
    # data, about one error from it
    from gbkfit.model import Extras
    from gbkfit.observation import NoiseGauss, draw_mocks
    plan = ObservationGroup(
        [galaxy()], [without_data(observation(bins()))]).plan(driver)
    values = PROPERTIES | dict(stars_weights=np.ones(400))
    extras = Extras()
    model = plan.model_h(values, extras)[0]
    rms = extras.get('cube').data.max()
    # The same observation, with the noise of its mock data
    noisy = ObservationGroup([galaxy()], [without_data(
        observation(bins()), NoiseGauss(rms=rms))]).plan(driver)
    [[dataset]] = draw_mocks(
        noisy, values, nsamples=30, seed=1)
    z = np.concatenate([
        (dataset[key].data() - model[key].data) / dataset[key].error()
        for key in model])
    assert np.all(np.isfinite(z))
    assert 0.5 < np.mean(z ** 2) < 2


def test_the_model_of_the_objective_is_the_series_of_the_data(driver):
    # Data made by the orbits, of the weights of their prior (1): the
    # moments of the spectra of the weighted orbits, as the model of the
    # bins of an observation without data gives them. With the weights
    # there (a prior of the factors 1 of a tiny sigma), the model of the
    # objective, of the series of the data and linear in the weights, is
    # the data, but for the h1 and h2 that the data have in their own
    # series (Rix et al. 1997 take them as 0; a fit of V, sigma, h3 and
    # h4 together leaves terms of the order of h4 times the higher
    # orders): within 2% in sigma (where h4 is -0.09) and 0.01 in h4
    group = ObservationGroup([galaxy()], [without_data(observation(bins()))])
    model = group.plan(driver).model_h(
        PROPERTIES | dict(stars_weights=np.ones(400)))[0]
    data = {m: model[KEYS[m]].data for m in range(1, 5)}
    dataset = moments_data(bins(), data)
    group = ObservationGroup([galaxy()], [observation(bins(), data=data)])
    params = ParamSpace.from_properties(group.pdescs(), PROPERTIES | dict(
        stars_weights=dict(solve=dict(
            type='gauss', mean=1, std=1e-6, min=0,
            likelihood='profiled'))))
    objective = Objective(
        group.plan(driver), likelihoods_of(group, [dataset]),
        params.solves())
    evaluation = objective.evaluate(params.evaluate())
    np.testing.assert_allclose(
        list(evaluation.solved.values()), 1, rtol=1e-6)
    residuals = objective.residual_nddata_h(params.evaluate())[0]
    errors = {key: dataset[key].error() for key in residuals}
    assert np.abs(data[4]).max() > 0.08
    np.testing.assert_allclose(
        residuals['moment1'] * errors['moment1'], 0, atol=1e-6)
    assert np.all(
        np.abs(residuals['moment2'] * errors['moment2']) < 0.02 * data[2])
    np.testing.assert_allclose(
        residuals['h3'] * errors['h3'], 0, atol=1e-6)
    np.testing.assert_allclose(
        residuals['h4'] * errors['h4'], 0, atol=0.01)


def compared_model(objective, params):
    """
    The model that an objective of one observation compares with its
    data at the values of the parameters: the data plus the residuals
    times the errors, by key.
    """
    residuals = objective.residual_nddata_h(params)[0]
    dataset = objective.datasets()[0]
    return {key: dataset[key].data() + residual * dataset[key].error()
            for key, residual in residuals.items()}


def test_the_model_of_bins_with_data_is_that_of_the_objective(driver):
    # The model of the bins of an observation with data that the
    # objective gives, at the solved weights, is the model it compares
    # with the data (of the orbits in the series of the data), which the
    # outputs and the bootstrap of a fit read. The plan holds no data:
    # its model is that of the orbits as they are, as without data,
    # whose sigma is up to 7 km/s off here
    obs = observation(bins())
    group = ObservationGroup([galaxy()], [obs])
    params = ParamSpace.from_properties(group.pdescs(), PROPERTIES | dict(
        stars_weights=SOLVE))
    objective = Objective(
        group.plan(driver), likelihoods_of(group), params.solves())
    evaluation = objective.evaluate(params.evaluate())
    values = params.evaluate(solved=evaluation.solved)
    model = objective.model_h(values)[0]
    for key, compared in compared_model(
            objective, params.evaluate()).items():
        np.testing.assert_allclose(
            model[key].data, compared, rtol=1e-12, atol=1e-12)
    planned = objective.group_plan().model_h(values)[0]
    forward = ObservationGroup([galaxy()], [without_data(obs)]).plan(
        driver).model_h(values)[0]
    for key in model:
        np.testing.assert_allclose(
            planned[key].data, forward[key].data, rtol=1e-9, atol=1e-9)
    assert np.abs(model['moment2'].data - forward['moment2'].data).max() > 1


def test_a_bootstrap_redraws_about_the_model_of_the_objective(driver):
    # The data of the refits of a bootstrap of a fit of the weights are
    # the model that the objective compares with the data plus noise
    from gbkfit.fitting import (
        BootstrapGauss, BootstrapOptions, fitter_parser, run_bootstrap)

    class KeptModels(BootstrapGauss):
        """A Gaussian bootstrap that keeps the models it draws about."""

        def __init__(self):
            super().__init__()
            self.models = []

        def resample(self, dataset, residuals, model, params, values, rng):
            self.models.append(model)
            return super().resample(
                dataset, residuals, model, params, values, rng)

    group = ObservationGroup([galaxy()], [observation(bins())])
    params = ParamSpace.from_properties(group.pdescs(), PROPERTIES | dict(
        stars_vsys=dict(value=0, min=-50, max=50), stars_weights=SOLVE))
    objective = Objective(
        group.plan(driver), likelihoods_of(group), params.solves())
    scheme = KeptModels()
    boot = run_bootstrap(
        objective, params, dict(stars_vsys=0.0),
        fitter_parser.load(dict(type='scipy.least_squares', max_nfev=2)),
        BootstrapOptions(2, scheme, seed=1))
    assert len(boot.samples) == 2 and not boot.failures
    compared = compared_model(objective, params.evaluate())
    for model in scheme.models:
        for key, value in compared.items():
            np.testing.assert_allclose(
                model[key], value, rtol=1e-12, atol=1e-12)


@pytest.mark.slow
def test_schwarzschild_models_recover_the_exact_mock(driver):
    # The exact mock of the proof of concept (orbit_mock: a Hernquist
    # sphere of a mass-to-light ratio of 4 and a black hole of 5e8 Msun,
    # isotropic, of Eddington's distribution function) at 16 Mpc, seen
    # in polar bins through a PSF of 0.5 arcsec, with noise; fitted with
    # its MGE in its Hernquist mass at mass-to-light ratios scaled by
    # 0.8, 1 and 1.25, with and without the black hole: the chi-square
    # of the data is the least at the truth (as in the proof of concept)
    from orbit_mock.kinematics import BinnedField, polar_bins
    from orbit_mock.mocks import MockGalaxy, add_noise, observe
    from orbit_mock.profiles import Hernquist
    light, upsilon, bh, distance = Hernquist(2.5e10, 1.5), 4.0, 5e8, 16.0
    edges = [0, 0.2, 0.4, 0.6, 0.85, 1.15, 1.5, 2.0, 2.6, 3.4, 4.4, 5.7]
    field = BinnedField(polar_bins((120, 120), 0.1, edges, 4), 0.1, 0.5)
    mock = add_noise(
        observe(MockGalaxy(light, upsilon, bh), field, distance), seed=1)
    regions = RegionsBins(field.bin_map, step=(0.1, 0.1), rpix=(59.5, 59.5))
    dataset = DatasetRegionMoments({
        1: Data(mock.mean, error=mock.mean_error),
        2: Data(mock.sigma, error=mock.sigma_error)}, regions, {
        3: Data(mock.h[:, 0], error=mock.h_error[:, 0]),
        4: Data(mock.h[:, 1], error=mock.h_error[:, 1])})
    obs = ObservationRegionMoments.from_data(
        dataset, method='gauss_hermite',
        spectral=SpectralAxis(convention='log', rest='5000 Angstrom'),
        depth=Depth(step=2),
        instrument=Instrument(psf=PSFGauss(0.5 / np.sqrt(8 * np.log(2)))),
        tracer=LosvdTracer())
    a = light.a / mock.kpc_per_arcsec()
    sigma, i0 = hernquist_mge(a)
    spheroid = SPHEROID | dict(
        rmax=30 * a, profile=dict(type='mge', ngauss=len(i0)),
        norbits=1500, turns=30)
    group = ObservationGroup([galaxy(components=[spheroid])], [obs])
    values = dict(
        stars_xpos=0, stars_ypos=0, stars_posa=0, stars_incl=90,
        stars_vsys=0, distance=distance,
        stars_i0=list(i0), stars_sigma=list(sigma),
        stars_q=[1.0] * len(i0), mass_light_rs=light.a,
        mass_light_alpha=1.0, mass_light_beta=4.0, mass_light_gamma=1.0,
        stars_weights=SOLVE)
    log_rho = np.log10(upsilon * light.total / (2 * np.pi * light.a ** 3))
    objective = None
    chi2 = {}
    for bh_mass in (bh, 1.0):
        for factor in (0.8, 1.0, 1.25):
            params = ParamSpace.from_properties(group.pdescs(), values | dict(
                mass_light_log_rho=log_rho + np.log10(factor),
                mass_bh_log_m=np.log10(bh_mass)))
            if objective is None:
                objective = Objective(
                    group.plan(driver), likelihoods_of(group, [dataset]),
                    params.solves())
            residuals = objective.residual_vector_h(params.evaluate())
            chi2[bh_mass, factor] = float(np.sum(residuals[0] ** 2))
    assert min(chi2, key=chi2.get) == (bh, 1.0)
    # About one per residual
    assert chi2[bh, 1.0] < 1.2 * objective.nresiduals()


@pytest.mark.slow
def test_schwarzschild_models_of_jeans_data_find_their_mass(driver):
    # The Gauss-Hermite series of the bins of a flattened (q = 0.7)
    # spheroid, inclined (60 degrees) and rotating (kappa 0.6), of Jeans
    # kinematics in the mass of its light and a black hole, through a
    # PSF: fitted by Schwarzschild models in that mass scaled by 0.8, 1
    # and 1.25 (a weak prior of the weights), the chi-square of the data
    # is the least at the truth, and their rotation is that of the data.
    # Their sigma and h4 are not quite: a Gaussian at each point, as
    # the Jeans kinematics take, is not the distribution of a steady
    # state of orbits; 6 to 20 km/s in sigma, of 60 to 80
    pixels = (np.arange(40) - 19.5) * 0.5
    x, y = np.meshgrid(pixels, pixels)
    r, theta = np.hypot(x, y), np.arctan2(y, x)
    edges = [0, 1, 2, 3, 4.5, 6.5, 9.5]
    ring = np.digitize(r, edges) - 1
    sector = ((theta + np.pi) / (2 * np.pi) * 8).astype(int) % 8
    index = np.where(
        r < edges[-1], np.where(ring == 0, 0, 1 + (ring - 1) * 8 + sector),
        -1)
    regions = RegionsBins(index, step=(0.5, 0.5), rpix=(19.5, 19.5))

    def stars(changes):
        spheroid = {
            key: value for key, value in SPHEROID.items()
            if key not in ('norbits', 'turns')}
        return galaxy(
            components=[spheroid | dict(rmax=40) | changes],
            mass=[dict(type='traced_spheroid', name='stars',
                       component='stars'),
                  dict(type='point', name='bh')])
    truth = dict(
        stars_xpos=0, stars_ypos=0, stars_posa=0, stars_incl=60,
        stars_vsys=0, distance=16,
        stars_i0=[50.0, 10.0], stars_sigma=[1.0, 4.0], stars_q=[0.7, 0.7],
        mass_stars_upsilon=1e8, mass_bh_log_m=8.5)
    depth = Depth(step=0.5)
    instrument = Instrument(psf=PSFGauss(0.4))
    moments = dict(
        regions=regions, orders=[1, 2, 3, 4], method='gauss_hermite',
        spectral=SpectralAxis(
            size=241, step=10, rval=0, convention='log', rest='5000 Angstrom'))
    model = ObservationGroup(
        [stars(dict(
            type='continuum_jeans_spheroid', alignment='cylindrical'))],
        [ObservationRegionMoments(
            **moments, instrument=instrument, tracer=LosvdTracer(),
            depth=depth, dtype='float64')]).plan(driver).model_h(
        truth | dict(stars_beta_z=0.0, stars_kappa=0.6))[0]
    errors = {1: 3.0, 2: 3.0, 3: 0.02, 4: 0.02}
    def item(m):
        return Data(
            model[KEYS[m]].data, error=np.full(regions.nregions(), errors[m]))
    dataset = DatasetRegionMoments(
        {m: item(m) for m in (1, 2)}, regions, {m: item(m) for m in (3, 4)})
    obs = ObservationRegionMoments.from_data(
        dataset, method='gauss_hermite',
        spectral=SpectralAxis(convention='log', rest='5000 Angstrom'),
        depth=depth, instrument=instrument, tracer=LosvdTracer())
    group = ObservationGroup(
        [stars(dict(norbits=1500, turns=30))], [obs])
    solve = dict(solve=dict(
        type='gauss', mean=1, std=10, min=0, likelihood='profiled'))
    objective = None
    chi2 = {}
    for factor in (0.8, 1.0, 1.25):
        params = ParamSpace.from_properties(group.pdescs(), truth | dict(
            mass_stars_upsilon=1e8 * factor, stars_weights=solve))
        if objective is None:
            objective = Objective(
                group.plan(driver), likelihoods_of(group, [dataset]),
                params.solves())
        residuals = objective.residual_nddata_h(params.evaluate())[0]
        chi2[factor] = sum(float(np.sum(r ** 2)) for r in residuals.values())
        if factor == 1.0:
            assert np.sum(residuals['moment1'] ** 2) < regions.nregions()
    assert min(chi2, key=chi2.get) == 1.0


def test_the_light_averaged_over_angles_is_that_of_the_solid_angle():
    # The mean of a flattened Gaussian light over the sphere of radius
    # r, the integral of cos(b) nu over the angle b from the plane: the
    # nodes of the table at both ends weigh half (the end in the plane
    # used to weigh full, and the mean of a flattened light came out up
    # to a third too high)
    q = 0.3

    def light(R, z):
        return (np.exp(-(R ** 2 + (z / q) ** 2) / 2),)
    table = types.SimpleNamespace(
        lnr_zero=np.log(0.5), lnr_step=np.log(2), values=np.zeros((4, 17, 4)))
    for r, mean in zip((0.5, 1, 2, 4), _averaged_light(table, light)):
        exact, _ = scipy.integrate.quad(
            lambda b: light(r * np.cos(b), r * np.sin(b))[0] * np.cos(b),
            0, np.pi / 2)
        assert mean == pytest.approx(exact, rel=2e-3)
