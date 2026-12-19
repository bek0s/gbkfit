"""
Tests for the extra outputs of the observations and their galaxies:
those on a grid have its world coordinates, in the layout of the data of
their observable.
"""

import numpy as np
import pytest

from gbkfit.grid import Coords, GridData
from gbkfit.model import Extras


DISK = dict(
    type='continuum_thin_disk', loose=False, tilted=False,
    rnodes=list(range(0, 8)), rptraits=dict(type='exponential'))
LINE_DISK = DISK | dict(
    type='line_thin_disk', vptraits=dict(type='arctan', direction='tan'),
    dptraits=dict(type='uniform'))
PROPERTIES = dict(
    xpos=0, ypos=0, posa=30, incl=45, rpt_a=1, rpt_s=3, vsys=0,
    vpt_rt=2, vpt_vt=100, dpt_a=20)

# A case of each observable whose model data are the low-resolution
# cube, with a PSF (so that the high-resolution grid is padded): the
# observable, its galaxy, and the shape and spectral axis of its model
CASES = dict(
    pixel_brightness=(
        dict(type='pixel_brightness', size=[16, 12], rval=[150, 2],
             oversampling=[2, 2], psf=dict(type='gauss', sigma=1)),
        dict(components=[DISK]),
        (12, 16), None),
    pixel_spectra=(
        dict(
            type='pixel_spectra', size=[16, 12], step=[1, 1], rval=[150, 2],
            spectral=dict(size=20, step=10, rval=0, convention='relativistic'),
            psf=dict(type='gauss', sigma=1)),
        dict(components=[LINE_DISK]),
        (20, 12, 16), 2),
    slit_spectra=(
        dict(
            type='slit_spectra', size=[16], step=[1],
            spectral=dict(size=20, step=10, convention='relativistic'),
            psf=dict(type='gauss', sigma=1)),
        dict(components=[LINE_DISK]),
        (20, 16), 1))


def flat_case(observable, galaxy):
    """A case of a galaxy seen through a flat line of sight."""
    return dict(
        driver=dict(type='host'), observation=observable, galaxy=galaxy)


# An observable whose model data are measured from the low-resolution
# cube (its moments), without a PSF or oversampling
MOMENTS = dict(
    type='pixel_moments', size=[16, 12], step=[1, 1], rval=[150, 2],
    spectral=dict(size=20, step=10, rval=0, convention='relativistic'),
    flux_floor=1e-4)


def galaxy_properties(name):
    """The properties of the galaxy of a case, of its observable."""
    return {
        k: v for k, v in PROPERTIES.items()
        if name != 'pixel_brightness' or not k.startswith(('v', 'd'))}


@pytest.mark.parametrize('name', CASES)
def test_a_model_that_is_its_cube_has_no_cube_extras_of_the_data(
        evaluate_cases, name):
    # Its model holds the low-resolution cube: the extras leave it out,
    # but not the cube of the high-resolution grid (padded for the PSF),
    # on the sky except across the slit
    observable, galaxy, shape, spectral_axis = CASES[name]
    case = flat_case(observable, galaxy)
    data, extra = evaluate_cases([case], galaxy_properties(name))
    (model,) = data[0].values()
    assert model.data.shape == shape
    assert not extra.find('dcube_lo')
    dcube_hi = extra.get('dcube_hi')
    if name == 'slit_spectra':
        assert isinstance(dcube_hi, np.ndarray)
    else:
        assert isinstance(dcube_hi, GridData)
        assert dcube_hi.spectral_axis == spectral_axis
    # The PSF is an array of offsets, not on the grid; that of the
    # high-resolution grid is another only with oversampling
    assert isinstance(extra.get('psf_lo'), np.ndarray)
    assert bool(extra.find('psf_hi')) == (name == 'pixel_brightness')


def test_the_kernel_cube_is_that_of_a_convolution_by_one(
        driver, evaluate_cases):
    # Drivers whose FFT convolves by the PSF and the LSF apart
    # (see DriverFFT.separable) have no cube of their product
    observable, galaxy, _, _ = CASES['pixel_spectra']
    case = flat_case(observable, galaxy) | dict(
        driver=dict(type=driver.type()))
    _, extra = evaluate_cases([case], galaxy_properties('pixel_spectra'))
    separable = driver.fft(np.float32).separable
    assert bool(extra.find('pcube_hi')) == (not separable)
    assert isinstance(extra.get('psf_lo'), np.ndarray)


def test_dcube_extras_have_the_coordinates_of_the_observable(evaluate_cases):
    # The cube of moments, which their model data are measured from; on
    # a grid without oversampling and padding, the high-resolution cube
    # is the same
    _, extra = evaluate_cases(
        [flat_case(MOMENTS, dict(components=[LINE_DISK]))], PROPERTIES)
    dcube_lo = extra.get('dcube_lo')
    assert isinstance(dcube_lo, GridData)
    assert dcube_lo.data.shape == (20, 12, 16)
    assert dcube_lo.spectral_axis == 2
    coords = dcube_lo.coords
    assert coords.step == (1, 1, 10)
    assert coords.rpix == (7.5, 5.5, 9.5)
    assert coords.rval == (150, 2, 0)
    assert not extra.find('dcube_hi')


@pytest.mark.parametrize('name', CASES)
def test_model_extras_are_on_the_sky(evaluate_cases, name):
    # The extra outputs of a galaxy seen through a flat line of sight
    # are images on the high-resolution grid, except for a long slit,
    # which has no position on the sky
    observable, galaxy, _, _ = CASES[name]
    case = flat_case(observable, galaxy)
    _, extra = evaluate_cases([case], galaxy_properties(name))
    bdata = extra.get('bdata', component='component0')
    if name == 'slit_spectra':
        assert isinstance(bdata, np.ndarray)
        return
    dcube_hi = extra.get('dcube_hi')
    assert isinstance(bdata, GridData)
    assert bdata.data.ndim == 2 and bdata.spectral_axis is None
    # The sky of the cube, without the convention of its spectral axis
    assert bdata.coords == dcube_hi.coords.axes(0, 1)._replace(
        spectral=None)


def test_extras_carry_their_units(evaluate_cases):
    # The model cube is in the unit of the light of the model (here the
    # unit of the observation, without data); the light of the voxels of
    # a component has none (audit 2026-10-31 #50)
    import astropy.units as u
    observable, galaxy, _, _ = CASES['pixel_spectra']
    case = flat_case(observable, galaxy) | dict(unit='mJy/arcsec2')
    _, extra = evaluate_cases([case], PROPERTIES)
    assert extra.get('dcube_hi').unit == u.mJy / u.arcsec ** 2
    assert extra.get('vdata', component='component0').unit == u.km / u.s
    assert extra.get('ddata', component='component0').unit == u.km / u.s
    assert extra.get('bdata', component='component0').unit is None


def test_the_cube_of_moments_is_per_km_s_of_their_unit():
    # Moment 0 is the cube integrated over the velocities
    import astropy.units as u
    from gbkfit.model import DataUnit
    unit = DataUnit(u.Jy / u.beam * u.km / u.s, 1.0, 2.0, integrated=True)
    assert unit.cube_unit() == u.Jy / u.beam
    assert DataUnit(u.Jy / u.beam, 1.0, 2.0).cube_unit() == u.Jy / u.beam


def test_grid_extras_have_a_line_of_sight_axis(evaluate_cases):
    # The depth axis of a grid is along the line of sight, centred on 0
    observable, _, _, _ = CASES['pixel_spectra']
    thick_disk = LINE_DISK | dict(type='line_thick_disk',
                                  rptraits=dict(type='exponential'),
                                  rhtraits=dict(type='sech2', zmax=8))
    case = dict(
        driver=dict(type='host'), observation=observable,
        depth=dict(extent=5.0, step=0.5),
        galaxy=dict(components=[thick_disk]))
    _, extra = evaluate_cases([case], PROPERTIES | dict(rht_s=1))
    bdata = extra.get('bdata', component='component0')
    assert bdata.data.shape[0] == 10 and bdata.spectral_axis is None
    sky = extra.get('dcube_hi').coords.axes(0, 1)._replace(spectral=None)
    assert bdata.coords.axes(0, 1) == sky
    assert bdata.coords.axes(2) == Coords((0.5,), (4.5,), (0.0,), 0)


def test_extras_have_the_ids_of_their_scopes():
    extras = Extras()
    galaxy = extras.scoped(observation='cube').scoped(galaxy='north')
    galaxy.add('vdata', 1, 'Velocity', 'The velocity.', component='disk')
    galaxy.add('vdata', 2, 'Velocity', 'The velocity.', component='gas')
    extras.add('dcube_lo', 3, 'Model cube', 'The model.', observation='cube')
    assert extras.get('vdata', component='gas') == 2
    (extra,) = extras.find('vdata', component='disk')
    assert extra.ids == dict(
        observation='cube', galaxy='north', component='disk')
    assert len(extras.find(observation='cube')) == 3
    with pytest.raises(LookupError, match="there are 2 extra outputs"):
        extras.get('vdata')


def test_extras_of_a_model_have_titles_and_descriptions(evaluate_cases):
    observable, galaxy, _, _ = CASES['pixel_spectra']
    _, extras = evaluate_cases([flat_case(observable, galaxy)], PROPERTIES)
    assert {x.name for x in extras} >= {'dcube_hi', 'psf_lo', 'bdata', 'vdata'}
    assert all(x.title and x.description for x in extras)


THICK_DISK = LINE_DISK | dict(
    type='line_thick_disk', rhtraits=dict(type='sech2', zmax=8))
DUST = dict(
    type='dust_thick_disk', name='dust', loose=False, tilted=False,
    rnodes=list(range(0, 8)), rptraits=dict(type='exponential'),
    rhtraits=dict(type='sech2', zmax=8))


# The properties of a thick disk, and of one of dust
THICK_PROPERTIES = PROPERTIES | dict(rht_s=1)
DUST_PROPERTIES = dict(
    xpos=0, ypos=0, posa=30, incl=45, rpt_a=0.5, rpt_s=3, rht_s=1)


@pytest.mark.parametrize('emitters, dust', [
    (1, False), (1, True), (2, False), (2, True)])
def test_a_galaxy_has_totals_only_of_several_emitters(
        evaluate_cases, emitters, dust):
    # A total of one would be its own light, again, and the light
    # dimmed by its opacity only with dust (else it is the light)
    names = [f'gas{i}' for i in range(emitters)]
    components = [THICK_DISK | dict(name=name) for name in names]
    properties = {
        f'{name}_{key}': value
        for name in names for key, value in THICK_PROPERTIES.items()}
    if dust:
        components.append(DUST)
        properties |= {
            f'dust_{key}': value for key, value in DUST_PROPERTIES.items()}
    case = dict(
        driver=dict(type='host'), observation=CASES['pixel_spectra'][0],
        depth=dict(extent=8.0, step=0.5),
        galaxy=dict(components=components))
    _, extra = evaluate_cases([case], properties)
    totals = {x.name for x in extra if x.name.startswith('total_')}
    expected = set()
    if emitters > 1:
        expected = {
            'total_bdata', 'total_vxdata', 'total_vydata', 'total_vzdata'}
        if dust:
            expected.add('total_obdata')
    assert totals == expected
    assert bool(extra.find('obdata', component='gas0')) == dust



MOVING_SPHEROID = dict(
    type='continuum_spheroid', profile=dict(type='sersic'), rmax=6,
    rnodes=[0, 6],
    vptraits=dict(type='uniform', direction='tan'),
    dptraits=dict(type='uniform'))
SPHEROID_PROPERTIES = dict(
    xpos=0, ypos=0, posa=30, incl=45, vsys=0, ie=1, re=2, n=1, vpt_vt=100,
    dpt_a=10)


@pytest.mark.parametrize('component, properties, tracer', [
    (THICK_DISK, THICK_PROPERTIES, 'lines'),
    (MOVING_SPHEROID, SPHEROID_PROPERTIES, 'continuum')])
@pytest.mark.parametrize('depth', [False, True])
def test_an_image_has_no_maps_of_velocities(
        evaluate_cases, force_evaluation, component, properties, tracer,
        depth):
    # Of components that move, with or without a depth axis: an image
    # sees no velocities
    if depth:
        force_evaluation('depth')
    case = dict(
        driver=dict(type='host'), observation=dict(
            type='pixel_brightness', size=[16, 16],
            tracer=dict(type=tracer)),
        depth=dict(step=0.5), galaxy=dict(components=[component]))
    _, extra = evaluate_cases([case], properties)
    names = {x.name for x in extra.find(component='component0')}
    assert 'bdata' in names
    assert not names & {'vdata', 'vxdata', 'vydata', 'vzdata', 'ddata'}


# The maps of the motion of a component (on a spectral axis that sees
# it)
MOTION_MAPS = {'vdata', 'vxdata', 'vydata', 'vzdata', 'ddata'}


def few_particles(path):
    """Write to a numpy file a few particles of a rotating disk."""
    rng = np.random.default_rng(3)
    r = rng.uniform(0.5, 6, 500)
    theta = rng.uniform(0, 2 * np.pi, len(r))
    zeros = np.zeros(len(r))
    np.savez(
        path, x=r * np.cos(theta), y=r * np.sin(theta), z=zeros,
        vx=-100 * np.sin(theta), vy=100 * np.cos(theta), vz=zeros,
        flux=np.full(len(r), 0.01), sigma=np.full(len(r), 15.0))
    return str(path)


@pytest.mark.parametrize('evaluation', ['plane', 'depth', 'transfer'])
@pytest.mark.parametrize('spectral', [True, False])
def test_points_and_particles_have_the_maps_of_the_disks(
        evaluate_cases, force_evaluation, tmp_path, evaluation, spectral):
    # They are evaluated on the host: their light, and on a spectral
    # axis their velocity, as a vector, and their dispersion; the light
    # of the galaxy has theirs
    force_evaluation(evaluation)
    components = [
        LINE_DISK | dict(name='disk'),
        dict(type='line_point', name='nucleus',
             kinematics=dict(type='gauss')),
        dict(type='line_particles', name='gas',
             file=few_particles(tmp_path / 'gas.npz'))]
    properties = {f'disk_{k}': v for k, v in PROPERTIES.items()} | dict(
        nucleus_xpos=0.3, nucleus_ypos=0.2, nucleus_flux=2,
        nucleus_vsys=10, nucleus_disp=30, gas_xpos=0, gas_ypos=0,
        gas_posa=30, gas_incl=45, gas_vsys=0)
    observation = CASES['pixel_spectra'][0] if spectral else dict(
        type='pixel_brightness', size=[16, 12], rval=[150, 2],
        tracer=dict(type='lines'))
    case = dict(
        driver=dict(type='host'), observation=observation,
        depth=dict(step=0.5), galaxy=dict(components=components))
    _, extra = evaluate_cases([case], properties)
    expected = {'bdata'} | (MOTION_MAPS if spectral else set())
    lights = []
    for name in ('disk', 'nucleus', 'gas'):
        assert {x.name for x in extra.find(component=name)} == expected
        lights.append(extra.get('bdata', component=name).data)
    np.testing.assert_allclose(
        extra.get('total_bdata').data, sum(lights), rtol=1e-6,
        atol=1e-9 * extra.get('total_bdata').data.max())


def test_the_maps_of_a_point(evaluate_cases):
    # Its light at the four pixels around it (flux over the area of a
    # pixel), at its systemic velocity (a vector of 0) and its
    # dispersion
    point = dict(type='line_point', kinematics=dict(type='gauss'))
    observation = CASES['pixel_spectra'][0] | dict(oversampling=[1, 1, 1])
    case = dict(
        driver=dict(type='host'), observation=observation,
        galaxy=dict(components=[point]))
    _, extra = evaluate_cases(
        [case], dict(xpos=0.3, ypos=0.2, flux=2, vsys=10, disp=30))
    light = extra.get('bdata', component='component0').data
    assert light.sum() == pytest.approx(2)
    lit = light > 0
    assert lit.sum() == 4
    for name, value in dict(
            vdata=10, vxdata=0, vydata=0, vzdata=0, ddata=30).items():
        data = extra.get(name, component='component0').data
        np.testing.assert_allclose(data[lit], value)
        assert np.isnan(data[~lit]).all()
