"""
Tests of the observable of visibilities: the transform of the cube of
the model (that of pixel_spectra on its grid), and analytic sources.
"""

import copy
import logging

from gbkfit.grid import make_grid, sky_positions
from gbkfit.grid.spatial import _to_sky
import gbkfit.params
import numpy as np
import pytest
import scipy.special
from modelutils import group_plan

from gbkfit.dataset import UVCoverage


C = 299792458.0
HI = 1420.405752e6

DISK = dict(components=[dict(
    type='line_thin_disk', loose=False, tilted=False,
    rnodes=list(range(0, 14)),
    rptraits=dict(type='exponential'),
    vptraits=dict(type='arctan', direction='tan'),
    dptraits=dict(type='uniform'))])

DISK_PROPERTIES = dict(
    vsys=0, xpos=0.3, ypos=-0.6, posa=50, incl=60,
    rpt_a=1, rpt_s=4, vpt_rt=2, vpt_vt=150, dpt_a=20)

# The channels of 20 km/s from -160 km/s, of increasing frequency (so
# against the cube, of increasing velocity); baselines of up to 15 km
# (7e4 wavelengths) at a phase centre 3.6 arcsec from the reference
# pixel
VELOCITIES = 140 - 20 * np.arange(16)
UVW = np.random.default_rng(1).uniform(-1, 1, (40, 3)) * [15e3, 15e3, 5e3]
COVERAGE = UVCoverage(
    UVW, HI * (1 - VELOCITIES * 1e3 / C), (150.001, -30.0005), 'lsrk',
    f'{HI} Hz')
GRID = dict(fov=[32, 28], step=1, rval=[150, -30])


def evaluate(driver, galaxy, observable, properties):
    plan = group_plan([dict(
        driver=dict(type=driver.type()), galaxy=copy.deepcopy(galaxy),
        observation=copy.deepcopy(observable))])
    params = gbkfit.params.ParamSpace.from_properties(
        plan.group().pdescs(), properties)
    data = plan.model_h(params.evaluate())[0]
    return {key: value.data for key, value in data.items()}


def visibilities(driver, galaxy, properties):
    COVERAGE.write('coverage.npz', overwrite=True)
    data = evaluate(driver, galaxy, dict(
        type='visibilities', coverage=dict(file='coverage.npz')) | GRID,
        properties)
    return data['re'] + 1j * data['im']


def unit_vectors(ra, dec):
    return np.stack((
        np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)), -1)


def phases(grid):
    """
    Return exp(-2 pi i b . (s - p)) of the pixels of a grid (TAN) at the
    baselines of each channel, (nchannels, nrows, ny * nx).
    """
    ra, dec = _to_sky(
        *sky_positions(grid), grid.coords.rval)
    directions = unit_vectors(ra, dec).reshape(-1, 3)
    centre = unit_vectors(*np.radians(COVERAGE.phase_centre()))
    east = np.cross([0, 0, 1], centre)
    east /= np.linalg.norm(east)
    axes = np.array([east, np.cross(centre, east), centre])
    return np.array([
        np.exp(-2j * np.pi * (UVW @ axes * (f / C)) @ (directions - centre).T)
        for f in COVERAGE.frequencies()])


def test_visibilities_are_the_transform_of_the_flux_of_the_cube(driver):
    # The cube of pixel_spectra on the grid of the visibilities, from
    # the highest frequency: V = sum of its surface brightness times the
    # area of the pixels, at their directions
    from gbkfit.observation import ObservationVisibilities
    visibilities_ = ObservationVisibilities(coverage=COVERAGE, **GRID)
    grid = visibilities_.grid()
    coords = grid.coords
    cube = evaluate(driver, DISK, dict(
        type='pixel_spectra', size=list(grid.size[:2]),
        step=list(coords.step[:2]), rpix=list(coords.rpix[:2]),
        rval=list(coords.rval[:2]), spectral=visibilities_.spectral().dump()),
        DISK_PROPERTIES)['spectra']
    images = cube[::-1].reshape(len(cube), -1).astype(float)
    expected = np.einsum('ckj,cj->ck', phases(grid.spatial()), images)
    result = visibilities(driver, DISK, DISK_PROPERTIES)
    assert np.linalg.norm(result - expected) / np.linalg.norm(expected) < 1e-5


def test_a_point_source_is_its_flux_at_its_phase(driver):
    # A point of flux 2 at the centre of the pixel (20, 10), x = 4.5 and
    # y = -3.5 arcsec from the reference pixel: V = 2 exp(-2 pi i b . (s
    # - p)), per km/s of the channel of 0 km/s (without a unit of the
    # data), of the part of its line (of dispersion 5 km/s) in it
    point = dict(components=[dict(
        type='line_point', kinematics=dict(type='gauss'))])
    result = visibilities(driver, point, dict(
        xpos=4.5, ypos=-3.5, flux=2, vsys=0, disp=5))
    channel = list(VELOCITIES).index(0)
    grid = make_grid((32, 28), 1, rval=(150, -30))
    part = scipy.special.erf(10 / (5 * np.sqrt(2)))
    expected = 2 * part / 20 * phases(grid)[channel][:, 10 * 32 + 20]
    np.testing.assert_allclose(result[channel], expected, rtol=1e-5)


def test_visibilities_have_no_psf():
    # Their instrument is that of an interferometer
    from gbkfit.config import ConfigError
    from gbkfit.instrument import Instrument, PSFGauss
    from gbkfit.observation import (
        ObservationVisibilities, observation_parser)
    with pytest.raises(
            TypeError,
            match="instrument: must be of type InterferometerInstrument"):
        ObservationVisibilities(
            coverage=COVERAGE, fov=8,
            instrument=Instrument(psf=PSFGauss(sigma=1)))
    with pytest.raises(ConfigError, match="instrument: unknown options: 'psf'"):
        observation_parser.load(dict(
            type='visibilities', fov=8, coverage=COVERAGE,
            instrument=dict(psf=dict(type='gauss', sigma=1))))


def test_the_pixels_of_visibilities_are_not_oversampled(driver):
    COVERAGE.write('coverage.npz', overwrite=True)
    with pytest.raises(ValueError, match="not oversampled"):
        evaluate(driver, DISK, dict(
            type='visibilities', coverage=dict(file='coverage.npz'),
            oversampling=[2, 2, 1]) | GRID, DISK_PROPERTIES)


def observation_of_data(driver, offset, noise=None):
    """
    The plan of an observation group of visibilities whose data are
    those of the model plus offset in each part, of error 1, and of the
    given noise of mock data, if any, and its parameters.
    """
    from gbkfit.dataset import Data, DatasetVisibilities
    from gbkfit.model import galaxy_parser
    from gbkfit.observation import (
        ObservationGroup, ObservationVisibilities)
    from gbkfit.params import ParamSpace
    model = visibilities(driver, DISK, DISK_PROPERTIES)
    error = np.ones(model.shape)
    dataset = DatasetVisibilities(
        Data(model.real + offset, error=error),
        Data(model.imag + offset, error=error), COVERAGE)
    observation = ObservationVisibilities.from_data(
        dataset, **GRID, noise=noise)
    group = ObservationGroup(galaxy_parser.load(DISK), observation)
    return (group.plan(driver),
            ParamSpace.from_properties(
                group.pdescs(), DISK_PROPERTIES).evaluate(),
            dataset)


def test_the_residuals_are_those_of_both_parts(driver):
    # Data 0.5 above the model in each part, of error 1: chi2 = 0.25 for
    # each part of each visibility
    from gbkfit.objective import Likelihoods, Objective
    plan, params, dataset = observation_of_data(driver, 0.5)
    nvalues = COVERAGE.nchannels() * COVERAGE.nrows()
    objective = Objective(plan, Likelihoods(plan.group(), [dataset]))
    assert objective.chi2(params) == pytest.approx(
        0.25 * 2 * nvalues, rel=1e-4)


def test_the_outputs_have_the_dirty_images(driver):
    # Of the data, the model and the data minus the model (on the grid,
    # from the highest frequency), and the dirty beam
    from gbkfit.objective import Likelihoods, Objective
    import gbkfit.setup
    plan, params, dataset = observation_of_data(driver, 0.5)
    objective = Objective(plan, Likelihoods(plan.group(), [dataset]))
    outputs = gbkfit.setup.data_outputs(plan, [dataset]) \
        | gbkfit.setup.evaluation_outputs(
            plan, [dataset], objective, params, model=True,
            residuals=True)
    images = {
        (x.kind, x.ids['image']): x.value.data for x in outputs.values()
        if x.kind.endswith('_image')}
    assert sorted(images) == [
        ('data_image', 'dirty'), ('data_image', 'dirty_beam'),
        ('model_image', 'dirty'), ('residual_image', 'dirty')]
    assert all(x.shape == (16, 28, 32) for x in images.values())
    np.testing.assert_allclose(
        images['residual_image', 'dirty'],
        images['data_image', 'dirty'] - images['model_image', 'dirty'],
        atol=1e-6)


def test_mock_visibilities_are_the_model_plus_the_noise(driver):
    # Of rms 0.1 in each part, independent: their errors are 0.1, and
    # (mock - model) / 0.1 has a mean of 0 and a dispersion of 1
    from gbkfit.observation import MockOptions, NoiseGauss, draw_mocks
    plan, params, _ = observation_of_data(driver, 0, NoiseGauss(rms=0.1))
    [[dataset]] = draw_mocks(plan, params, MockOptions(seed=1))
    model = visibilities(driver, DISK, DISK_PROPERTIES)
    z = {}
    for key, part in (('re', model.real), ('im', model.imag)):
        np.testing.assert_allclose(dataset[key].error(), 0.1)
        z[key] = ((dataset[key].data() - part) / 0.1).ravel()
        assert abs(z[key].mean()) < 0.1 and abs(z[key].std() - 1) < 0.1
    assert abs(np.corrcoef(z['re'], z['im'])[0, 1]) < 0.1


def test_the_noise_of_visibilities_is_not_correlated_on_the_sky(driver):
    from gbkfit.instrument import PSFGauss
    from gbkfit.observation import MockOptions, NoiseGauss, draw_mocks
    noise = NoiseGauss(rms=0.1, spatial_correlation=PSFGauss(sigma=1))
    plan, params, _ = observation_of_data(driver, 0, noise)
    with pytest.raises(ValueError, match="not on the sky"):
        draw_mocks(plan, params, MockOptions(seed=1))


def test_the_default_step_samples_the_longest_baseline_five_times():
    # As galario's: 1 / (5 u_max), at the highest frequency
    from gbkfit.observation import ObservationVisibilities
    uv = np.hypot(*COVERAGE.uvw()[:, :2].T).max()
    u_max = uv * COVERAGE.frequencies().max() / C
    observable = ObservationVisibilities(coverage=COVERAGE, fov=8)
    assert observable.step()[0] == pytest.approx(
        np.degrees(1) * 3600 / (5 * u_max))
    assert observable.size()[:2] == tuple(
        int(np.ceil(8 / step)) for step in observable.step()[:2])


def test_the_check_of_the_sampling_is_of_the_same_field():
    # At half the step, of the field the pixels cover: a fov of 10 in
    # pixels of 3 is 4 pixels, 12 arcsec, not 7 half pixels (10.5)
    from gbkfit.observation import ObservationVisibilities
    observable = ObservationVisibilities(coverage=COVERAGE, fov=10, step=3)
    refined = observable._refined()
    assert refined.size()[:2] == (8, 8)
    assert refined.rpix()[:2] == tuple(
        2 * x + 0.5 for x in observable.rpix()[:2])


@pytest.mark.parametrize('options, message', [
    (dict(fov=60), None),
    (dict(fov=40, step=1.25), "change by"),
    (dict(fov=12), "edges of the field")])
def test_the_first_evaluation_checks_the_sampling(
        driver, caplog, options, message):
    # At half the step, the visibilities of the Nyquist step of the
    # longest baseline change by 5%; a field that cuts the disk has flux
    # at its edges (of 40 arcsec, 0.18% of the tail of its exponential
    # of scale 4 beyond its last ring)
    COVERAGE.write('coverage.npz', overwrite=True)
    with caplog.at_level(logging.WARNING):
        evaluate(driver, DISK, dict(
            type='visibilities', coverage=dict(file='coverage.npz'),
            rval=[150, -30]) | options, DISK_PROPERTIES)
    warnings = [r.message for r in caplog.records
                if r.levelno == logging.WARNING]
    assert any(message in w for w in warnings) if message else not warnings


# Code review 2026-12 (observation proposals)


def test_the_primary_beam_of_visibilities_points_from_the_phase_centre(
        driver):
    # A point at the phase centre, 3.6 arcsec from the reference pixel:
    # a beam of no offset points at it and barely dims it (the point is
    # on the pixel nearest to it, 0.5 arcsec away), not by half
    from gbkfit.grid import frame_to_frame
    x, y = frame_to_frame(0, 0, COVERAGE.phase_centre(), GRID['rval'])
    point = dict(components=[dict(
        type='line_point', kinematics=dict(type='gauss'))])
    properties = dict(xpos=float(x), ypos=float(y), flux=2, vsys=0, disp=5)
    COVERAGE.write('coverage.npz', overwrite=True)
    observation = dict(
        type='visibilities', coverage=dict(file='coverage.npz')) | GRID
    plain = evaluate(driver, point, observation, properties)
    dimmed = evaluate(
        driver, point,
        observation | dict(primary_beam=dict(type='gauss', fwhm=8)),
        properties)
    ratio = (np.hypot(dimmed['re'], dimmed['im']).sum()
             / np.hypot(plain['re'], plain['im']).sum())
    assert 0.95 < ratio <= 1
