"""
Tests of particles components (see Particles): particles drawn from a
disk are seen as the disk is.
"""

import copy

import gbkfit.params
import numpy as np
import pytest
from modelutils import group_plan, observation_group


# A thin exponential disk of scale length H and central brightness 1, to
# RMAX, rotating at VT (2 / pi) atan(R / RT), of dispersion DISP
H, RMAX, VT, RT, DISP = 3.0, 30.0, 200.0, 2.0, 20.0
GEOMETRY = dict(xpos=0.4, ypos=-0.3, posa=40, incl=60, vsys=0)
DISK = dict(components=[dict(
    type='line_thin_disk', loose=False, tilted=False,
    rnodes=list(range(0, int(RMAX) + 1)),
    rptraits=dict(type='exponential'),
    vptraits=dict(type='arctan', direction='tan'),
    dptraits=dict(type='uniform'))])
DISK_PROPERTIES = GEOMETRY | dict(
    rpt_a=1, rpt_s=H, vpt_rt=RT, vpt_vt=VT, dpt_a=DISP)
CUBE = dict(
    type='pixel_spectra', size=[40, 40], step=[1, 1],
    spectral=dict(size=40, step=15, convention='relativistic'))


def disk_particles(path, n=200_000, seed=1):
    """
    Write to a numpy file the particles of the disk: radii of its
    exponential surface density (R exp(-R / H)), azimuths at random, and
    its rotation; each of an equal share of its flux.
    """
    rng = np.random.default_rng(seed)
    r = rng.gamma(2, H, n)
    r = r[r < RMAX]
    theta = rng.uniform(0, 2 * np.pi, len(r))
    v = VT * 2 / np.pi * np.arctan(r / RT)
    total = 2 * np.pi * H ** 2 * (1 - (1 + RMAX / H) * np.exp(-RMAX / H))
    zeros = np.zeros(len(r))
    np.savez(
        path, x=r * np.cos(theta), y=r * np.sin(theta), z=zeros,
        vx=-v * np.sin(theta), vy=v * np.cos(theta), vz=zeros,
        flux=np.full(len(r), total / len(r)), sigma=np.full(len(r), DISP))
    return str(path)


def evaluate(driver, galaxy, properties, depth=None):
    """
    The cube of a galaxy, with the options of the depth axis given, if
    any (e.g. of radiative transfer, see force_evaluation).
    """
    plan = group_plan([dict(
        driver=dict(type=driver.type()), galaxy=copy.deepcopy(galaxy),
        observation=CUBE, **({} if depth is None else dict(depth=depth)))])
    params = gbkfit.params.ParamSpace.from_properties(
        plan.group().pdescs(), properties)
    return plan.model_h(params.evaluate())[0]['spectra'].data.astype(float)


def moments(cube):
    """The image (flux per pixel) and the velocity map of a cube."""
    velocities = (np.arange(len(cube)) - len(cube) / 2) * 15
    image = cube.sum(axis=0)
    with np.errstate(invalid='ignore'):
        return image, np.tensordot(velocities, cube, 1) / image


@pytest.mark.parametrize('evaluation', ['plane', 'transfer'])
def test_particles_of_a_disk_are_seen_as_the_disk(
        driver, tmp_path, force_evaluation, evaluation):
    # Their image and velocity map are those of the disk, to the noise
    # of their number (up to ~10% of the light of a pixel of a fifth of
    # the peak); in the march, the particles of a voxel are one line of
    # their moments
    particles = dict(components=[dict(
        type='line_particles', file=disk_particles(tmp_path / 'disk.npz'))])
    force_evaluation(evaluation)
    disk_image, disk_velocity = moments(evaluate(
        driver, DISK, DISK_PROPERTIES))
    image, velocity = moments(evaluate(driver, particles, GEOMETRY))
    assert image.sum() == pytest.approx(disk_image.sum(), rel=0.01)
    bright = disk_image > 0.2 * disk_image.max()
    assert np.max(np.abs(image - disk_image)[bright]
                  / disk_image[bright]) < 0.2
    difference = np.abs(velocity - disk_velocity)[bright]
    assert np.max(difference) < 10 and np.mean(difference) < 2


def maps(driver, galaxy, properties, rota):
    """
    The maps of the extra outputs of the only component of a galaxy seen
    by the cube, on a grid of the given rotation: its light (summed
    along the line of sight) and the means along it of the others,
    weighted by the light.
    """
    from gbkfit.model import Extras
    plan = group_plan([dict(
        driver=dict(type=driver.type()), galaxy=copy.deepcopy(galaxy),
        observation=CUBE | dict(rota=rota))])
    params = gbkfit.params.ParamSpace.from_properties(
        plan.group().pdescs(), properties)
    extra = Extras()
    plan.model_h(params.evaluate(), extra)
    data = {
        x.name: np.asarray(x.value.data, float)
        for x in extra.find(component='component0')}
    data = {name: d.reshape(-1, *d.shape[-2:]) for name, d in data.items()}
    weight = np.abs(data['bdata'])
    with np.errstate(invalid='ignore'):
        return {name: d.sum(axis=0) if name == 'bdata' else
                np.sum(weight * np.nan_to_num(d), axis=0) / weight.sum(axis=0)
                for name, d in data.items()}


@pytest.mark.parametrize('evaluation', ['plane', 'transfer'])
@pytest.mark.parametrize('rota', [0, 25])
def test_the_maps_of_particles_of_a_disk_are_those_of_the_disk(
        driver, tmp_path, force_evaluation, evaluation, rota):
    # Their light, velocity, its parts along the axes of the grid (of
    # any rotation) and their dispersion, to the noise of their number
    particles = dict(components=[dict(
        type='line_particles', file=disk_particles(tmp_path / 'disk.npz'))])
    force_evaluation(evaluation)
    disk = maps(driver, DISK, DISK_PROPERTIES, rota)
    their = maps(driver, particles, GEOMETRY, rota)
    bright = disk['bdata'] > 0.2 * disk['bdata'].max()
    assert np.max(np.abs(their['bdata'] - disk['bdata'])[bright]
                  / disk['bdata'][bright]) < 0.2
    for name in ('vdata', 'vxdata', 'vydata', 'vzdata', 'ddata'):
        difference = np.abs(their[name] - disk[name])[bright]
        assert np.max(difference) < 12 and np.mean(difference) < 4, name


def test_particles_go_to_their_planes_in_slabs(
        driver, tmp_path, force_evaluation):
    # A march in slabs of two planes of the depth axis (the option slab)
    # places each particle in its plane of the slab that has it: the
    # cube of the whole axis at once
    particles = dict(components=[dict(
        type='line_particles',
        file=disk_particles(tmp_path / 'disk.npz', n=20_000))])
    # By radiative transfer, which alone marches in slabs
    force_evaluation('transfer')
    whole = evaluate(driver, particles, GEOMETRY)
    slabs = evaluate(driver, particles, GEOMETRY, dict(slab=2))
    np.testing.assert_allclose(
        slabs, whole, rtol=1e-5, atol=1e-6 * whole.max())


def test_a_fit_to_mock_data_of_particles_recovers_their_disk(tmp_path):
    # Mock data of the particles of the disk (noise of 1% of the peak,
    # and the noise of their number), fitted by the disk from elsewhere.
    # The particles give each pixel the light in it; the disk, sampled
    # at the centres of its pixels (3 per scale length here), would be
    # fitted with its central brightness 5% too low and its inclination
    # 2 degrees, so it is oversampled
    from gbkfit.fitting import fitter_parser
    from gbkfit.objective import Likelihoods, Objective
    from gbkfit.observation import (
        MockOptions, NoiseGauss, ObservationGroup, draw_mocks)
    particles = dict(components=[dict(
        type='line_particles', file=disk_particles(tmp_path / 'disk.npz'))])
    plan = group_plan([dict(
        driver=dict(type='host'), galaxy=particles, observation=CUBE)])
    values = gbkfit.params.ParamSpace.from_properties(
        plan.group().pdescs(), GEOMETRY).evaluate()
    peak = plan.model_h(values)[0]['spectra'].data.max()
    # The same observation, with the noise of its mock data
    noisy = group_plan([dict(
        driver=dict(type='host'), galaxy=particles,
        observation=CUBE | dict(noise=NoiseGauss(rms=0.01 * peak)))])
    [[mock]] = draw_mocks(noisy, values, MockOptions(seed=2))
    disk = observation_group([dict(
        driver=dict(type='host'), galaxy=DISK,
        observation=CUBE | dict(oversampling=[4, 4, 1]))])
    fitted = ObservationGroup(
        disk.galaxies(), disk.observations()[0].for_data(mock))
    objective = Objective(fitted.plan(), Likelihoods(fitted, [mock]))
    properties = DISK_PROPERTIES | dict(
        posa=dict(value=30, min=0, max=90),
        incl=dict(value=50, min=20, max=80),
        vpt_vt=dict(value=150, min=50, max=300),
        rpt_a=dict(value=0.5, min=0.1, max=5))
    params = gbkfit.params.ParamSpace.from_properties(
        objective.pdescs(), properties)
    best = fitter_parser.load(dict(type='scipy.least_squares')).fit(
        objective, params).best().free
    assert best['posa'] == pytest.approx(40, abs=0.3)
    assert best['incl'] == pytest.approx(60, abs=0.5)
    assert best['vpt_vt'] == pytest.approx(VT, rel=0.01)
    assert best['rpt_a'] == pytest.approx(1, rel=0.01)


def test_particles_in_an_image(driver, tmp_path):
    # Each in the pixel that holds it, as surface brightness (the flux
    # of a pixel is its value times its area); off the grid, none
    zeros = np.zeros(3)
    np.savez(
        tmp_path / 'three.npz', x=np.array([0.0, 0.6, 50.0]),
        y=np.array([0.0, 0.0, 0.0]), z=zeros, vx=zeros, vy=zeros,
        vz=zeros, flux=np.array([2.0, 3.0, 4.0]))
    galaxy = dict(components=[dict(
        type='continuum_particles', file=str(tmp_path / 'three.npz'))])
    plan = group_plan([dict(
        driver=dict(type=driver.type()), galaxy=galaxy, observation=dict(
            type='pixel_brightness', size=[10, 8], step=[0.5, 0.5]))])
    params = gbkfit.params.ParamSpace.from_properties(
        plan.group().pdescs(), dict(
            xpos=0, ypos=0, posa=0, incl=0, vsys=0))
    image = plan.model_h(params.evaluate())[0]['brightness'].data
    assert image.sum() * 0.25 == pytest.approx(5)
    assert np.count_nonzero(image) == 2


@pytest.mark.parametrize('columns, message', [
    (dict(x=np.zeros(2), y=np.zeros(2)), "have no columns \\['z', 'vx'"),
    ({key: np.zeros(0) for key in ('x', 'y', 'z', 'vx', 'vy', 'vz', 'flux')},
     "has no particles")])
def test_particles_need_their_columns(tmp_path, columns, message):
    from gbkfit.model import galaxy_parser
    np.savez(tmp_path / 'some.npz', **columns)
    with pytest.raises(ValueError, match=message):
        galaxy_parser.load(dict(components=[dict(
            type='continuum_particles', file=str(tmp_path / 'some.npz'))]))


def particle_table(n=50, seed=2):
    """A table of n particles of the disk, of random velocities."""
    rng = np.random.default_rng(seed)
    columns = dict(
        x=rng.uniform(-10, 10, n), y=rng.uniform(-10, 10, n), z=np.zeros(n),
        vx=rng.normal(0, 100, n), vy=rng.normal(0, 100, n),
        vz=rng.normal(0, 100, n), flux=np.ones(n), sigma=np.full(n, 20.0))
    return columns


def test_particles_are_read_in_the_units_of_their_columns(driver, tmp_path):
    # Positions in arcmin and velocities in m/s are those in arcsec and
    # km/s; lengths (kpc) are not angles on the sky
    import astropy.units as u
    from astropy.table import QTable
    columns = particle_table()
    np.savez(tmp_path / 'plain.npz', **columns)
    units = dict(
        x=u.arcmin, y=u.arcmin, z=u.arcmin, vx=u.m / u.s, vy=u.m / u.s,
        vz=u.m / u.s)
    scales = dict(x=1 / 60, y=1 / 60, z=1 / 60, vx=1e3, vy=1e3, vz=1e3)
    QTable({key: value * scales[key] * units[key] if key in units else value
            for key, value in columns.items()}).write(
        tmp_path / 'units.ecsv')
    cubes = [evaluate(driver, dict(components=[dict(
        type='line_particles', file=str(tmp_path / file))]), GEOMETRY)
        for file in ('plain.npz', 'units.ecsv')]
    np.testing.assert_allclose(cubes[1], cubes[0], rtol=1e-5, atol=1e-9)
    QTable(columns | dict(x=columns['x'] * u.kpc)).write(
        tmp_path / 'kpc.ecsv')
    from gbkfit.model import galaxy_parser
    with pytest.raises(
            ValueError, match="'x' is in 'kpc', which cannot be converted"):
        galaxy_parser.load(dict(components=[dict(
            type='line_particles', file=str(tmp_path / 'kpc.ecsv'))]))


def test_the_flux_of_particles_is_in_that_of_their_light():
    # Times arcsec^2 (that of a point); a light without a unit takes
    # none
    import astropy.units as u
    from gbkfit.model import LineParticles
    columns = particle_table(3)
    flux = columns['flux'] * 1e-17 * u.erg / u.s / u.cm ** 2
    particles = LineParticles(
        columns | dict(flux=flux), unit='1e-17 erg/s/cm2/arcsec2')
    assert particles.pdescs()
    with pytest.raises(ValueError, match="their light has no unit"):
        LineParticles(columns | dict(flux=flux))
    with pytest.raises(ValueError, match="cannot be converted"):
        LineParticles(columns | dict(flux=columns['flux'] * u.km),
                      unit='1e-17 erg/s/cm2/arcsec2')


def test_the_spectra_of_particles_in_slices_are_the_same(
        driver, tmp_path, monkeypatch):
    # The values of their spectra are bounded at once, in slices of the
    # particles, which draw the same cube
    from gbkfit.model.components import particles
    np.savez(tmp_path / 'some.npz', **particle_table(500))
    galaxy = dict(components=[dict(
        type='line_particles', file=str(tmp_path / 'some.npz'))])
    whole = evaluate(driver, galaxy, GEOMETRY)
    monkeypatch.setattr(particles, '_SPECTRA_SIZE', 100)
    np.testing.assert_allclose(
        evaluate(driver, galaxy, GEOMETRY), whole, rtol=1e-6, atol=1e-12)
