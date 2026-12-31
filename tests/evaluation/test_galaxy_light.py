"""
Tests for the light of a galaxy alone (GalaxyLight): on the grid of an
image of the galaxy it is the light of the image, voxel by voxel, for
every type of component, and it can be evaluated in parts.
"""

import copy

import numpy as np
import pytest

from gbkfit.grid import make_grid
from gbkfit.model import DepthAxis, galaxy_parser
from gbkfit.params import ModelEvaluationError


# A grid of 24 x 20 pixels of 0.5 arcsec, and 28 voxels along the line
# of sight
STEP = 0.5
GRID = make_grid((24, 20), STEP)
DEPTH = DepthAxis(28, STEP, -6.75)

ANGLES = dict(posa=30, incl=60)
CENTRE = dict(xpos=0.3, ypos=-0.2)
RNODES = [0, 1, 2, 3, 4]
DENSITY = dict(rptraits=dict(type='exponential'))
HEIGHT = dict(rhtraits=dict(type='sech2', zmax=2))
MOTION = dict(
    vptraits=dict(type='uniform', direction='tan'),
    dptraits=dict(type='uniform'))
DISK_VALUES = CENTRE | ANGLES | dict(rpt_a=1, rpt_s=2)
THICK_VALUES = DISK_VALUES | dict(rht_s=0.6)
MOTION_VALUES = dict(vsys=0, vpt_vt=100, dpt_a=20)
SPHEROID = dict(
    profile=dict(type='sersic'), rmax=6, shape=dict(type='flattened'))
SPHEROID_VALUES = CENTRE | ANGLES | dict(ie=1, re=2, n=1.5, q=0.6)
MASS = dict(
    mass=[dict(type='halo', name='halo', profile=dict(type='nfw'))],
    distance=dict(type='parameter'))
MASS_VALUES = dict(distance=10, mass_halo_log_m=11.5, mass_halo_c=10)

# Components by shape: their type, their options, the values of their
# parameters, and whether they need the mass of their galaxy
SHAPES = dict(
    thin_disk=(
        'thin_disk', DENSITY | dict(rnodes=RNODES), DISK_VALUES, False),
    warped_disk=(
        'thick_disk', DENSITY | HEIGHT | dict(rnodes=RNODES, tilted=True),
        THICK_VALUES | dict(posa=[0, 10, 20, 40, 60], incl=[60] * 5), False),
    clouds=(
        'thick_disk', DENSITY | HEIGHT | dict(
            rnodes=RNODES, clouds=dict(type='fixed_flux', cflux=0.01, seed=1)),
        THICK_VALUES, False),
    layer_in_its_gravity=(
        'thick_disk', DENSITY | dict(
            rnodes=RNODES, vptraits=dict(type='mass'),
            dptraits=dict(type='uniform'),
            rhtraits=dict(type='equilibrium', gravity='galaxy', zmax=2)),
        DISK_VALUES | dict(vsys=0, dpt_a=20), True),
    cone=(
        'cone', DENSITY | HEIGHT | dict(rnodes=RNODES),
        THICK_VALUES | dict(wall=30), False),
    spheroid=('spheroid', SPHEROID, SPHEROID_VALUES, False),
    moving_spheroid=(
        'spheroid', SPHEROID | MOTION | dict(rnodes=[0, 6]),
        SPHEROID_VALUES | MOTION_VALUES, False),
    jeans_spheroid=(
        'jeans_spheroid', SPHEROID,
        SPHEROID_VALUES | dict(vsys=0, gamma=0, kappa=0), True),
    point=('point', dict(depth=True), CENTRE | dict(flux=2, depth=1.2), False))

THICK_DISK = dict(type='continuum_thick_disk', rnodes=RNODES) \
    | DENSITY | HEIGHT


def light_of(driver, galaxy, **options):
    """Return the plan of the light of a galaxy (see GalaxyLight)."""
    return galaxy_parser.load(copy.deepcopy(galaxy)).plan_light(
        driver=driver, **options)


def galaxy_of(shape):
    """
    Return a galaxy with one component of a continuum, of a shape of
    SHAPES, and the values of its parameters.
    """
    type_, options, values, has_mass = SHAPES[shape]
    galaxy = dict(components=[dict(type=f'continuum_{type_}') | options])
    return (galaxy | MASS, values | MASS_VALUES) if has_mass \
        else (galaxy, values)


def image_of(driver, evaluate_cases, galaxy, values):
    """
    Return an image of a galaxy with one component on GRID, and the
    light of the component in its voxels, with their depth axis.
    """
    case = dict(
        driver=dict(type=driver.type()), depth=dict(step=STEP, extent=30),
        observation=dict(
            type='pixel_brightness', size=[24, 20], step=[STEP, STEP]),
        galaxy=copy.deepcopy(galaxy))
    [data], extra = evaluate_cases([case], values)
    light = extra.get('bdata', component='component0')
    if light.data.ndim == 2:
        return data['brightness'].data, light.data, None
    depth = DepthAxis(len(light.data), STEP, -light.coords.rpix[2] * STEP)
    return data['brightness'].data, light.data, depth


@pytest.mark.parametrize('shape', SHAPES)
def test_the_light_is_that_of_the_voxels_of_an_image(
        driver, evaluate_cases, force_evaluation, shape):
    force_evaluation('depth')
    galaxy, values = galaxy_of(shape)
    image, voxels, depth = image_of(driver, evaluate_cases, galaxy, values)
    light = light_of(driver, galaxy).evaluate(values, GRID, depth)
    assert light.any()
    # To rounding: the plan of an observation keeps the BLAS libraries
    # on one thread, the light by itself does not
    np.testing.assert_allclose(light, voxels, rtol=1e-6)
    np.testing.assert_allclose(
        light.sum(axis=0), image, rtol=1e-5, atol=1e-6 * image.max())


@pytest.mark.parametrize('shape', ['thin_disk', 'moving_spheroid', 'point'])
def test_without_depth_the_light_is_an_image(driver, evaluate_cases, shape):
    galaxy, values = galaxy_of(shape)
    image, _, depth = image_of(driver, evaluate_cases, galaxy, values)
    assert depth is None
    light = light_of(driver, galaxy).evaluate(values, GRID)
    np.testing.assert_array_equal(light, image)


def test_the_light_of_particles(driver, evaluate_cases, tmp_path):
    rng = np.random.default_rng(1)
    names = ('x', 'y', 'z', 'vx', 'vy', 'vz')
    np.savez(
        tmp_path / 'stars.npz', flux=np.ones(500), sigma=np.zeros(500),
        **{name: rng.normal(0, 1, 500) for name in names})
    galaxy = dict(components=[dict(
        type='continuum_particles', file=str(tmp_path / 'stars.npz'))])
    values = CENTRE | ANGLES | dict(vsys=0)
    image, _, _ = image_of(driver, evaluate_cases, galaxy, values)
    light = light_of(driver, galaxy).evaluate(values, GRID, DEPTH)
    np.testing.assert_allclose(light.sum(axis=0), image, rtol=1e-5)
    # Along the line of sight, the particles spread as on the sky
    depths = DEPTH.zero + STEP * np.arange(DEPTH.size)
    share = light.sum(axis=(1, 2)) / light.sum()
    assert np.sqrt(share @ depths ** 2) == pytest.approx(1, abs=0.1)


def test_no_opacity_dims_the_light(driver):
    # Neither the self-absorption of the lines nor the dust. The light
    # of several lines is that of the first
    gas = THICK_DISK | MOTION | dict(
        type='line_thick_disk', name='gas', lines=['halpha', 'nii6583'],
        self_absorption=dict(coefficients=dict(
            halpha=dict(type='uniform'), nii6583=dict(type='uniform'))))
    dust = THICK_DISK | dict(type='dust_thick_disk', name='dust')
    galaxy = dict(components=[gas, dust])
    loaded = galaxy_parser.load(copy.deepcopy(galaxy))
    values = {name: 1.0 for name in loaded.pdescs()} | {
        f'{name}_{key}': value for name in ('gas', 'dust')
        for key, value in THICK_VALUES.items()}
    light = light_of(driver, galaxy)
    expected = light_of(driver, dict(components=[THICK_DISK])).evaluate(
        THICK_VALUES, GRID, DEPTH)
    np.testing.assert_array_equal(
        light.evaluate(values, GRID, DEPTH), expected)
    with pytest.raises(ValueError, match="dust: it emits no light"):
        light.evaluate(values, GRID, DEPTH, components=[1])


def test_the_light_of_the_components_adds_up(driver):
    components = [
        THICK_DISK | dict(name='disk'),
        galaxy_of('spheroid')[0]['components'][0] | dict(name='bulge')]
    values = {f'disk_{key}': value for key, value in THICK_VALUES.items()} | {
        f'bulge_{key}': value for key, value in SPHEROID_VALUES.items()}
    light = light_of(driver, dict(components=components))
    disk, bulge = (
        light.evaluate(values, GRID, DEPTH, components=[i]) for i in (0, 1))
    np.testing.assert_allclose(
        light.evaluate(values, GRID, DEPTH), disk + bulge, rtol=1e-6)
    np.testing.assert_array_equal(
        light_of(driver, dict(components=components[:1])).evaluate(
            values, GRID, DEPTH), disk)


@pytest.mark.parametrize('shape', ['warped_disk', 'spheroid', 'thin_disk'])
def test_a_box_can_be_evaluated_in_parts(driver, shape):
    galaxy, values = galaxy_of(shape)
    light = light_of(driver, galaxy, dtype='float64')
    whole = light.evaluate(values, GRID, DEPTH)
    # The pixels from (10, 4) on, and the voxels from the ninth on
    x, y, z = 10, 4, 8
    rpix = [GRID.coords.rpix[0] - x, GRID.coords.rpix[1] - y]
    part = light.evaluate(
        values, make_grid((14, 16), STEP, rpix=rpix),
        DepthAxis(DEPTH.size - z, STEP, DEPTH.zero + z * STEP))
    np.testing.assert_allclose(
        part, whole[z:, y:, x:], rtol=1e-9, atol=1e-12)


def test_the_light_has_the_type_asked_for(driver):
    galaxy, values = galaxy_of('spheroid')
    single, double = (
        light_of(driver, galaxy, dtype=dtype).evaluate(values, GRID, DEPTH)
        for dtype in ('float32', 'float64'))
    assert (single.dtype, double.dtype) == (np.float32, np.float64)
    np.testing.assert_allclose(single, double, rtol=1e-4)


def test_a_thin_disk_seen_edge_on_has_no_light_in_voxels(driver):
    galaxy, values = galaxy_of('thin_disk')
    light = light_of(driver, galaxy).evaluate(
        values | dict(incl=90), GRID, DEPTH)
    assert not light.any()


def test_the_light_of_stars_does_not_need_their_motions(driver):
    # The Jeans equations of these stars have no solution over the thin
    # disk of mass, so a spectral cube of the galaxy cannot be evaluated
    mass = [dict(
        type='disk', name='disk', surface=dict(type='exponential'),
        vertical=dict(type='thin'))]
    galaxy = dict(
        components=[dict(
            type='continuum_jeans_spheroid', alignment='cylindrical',
            **SPHEROID)],
        mass=mass, distance=dict(type='parameter'))
    values = SPHEROID_VALUES | dict(
        vsys=0, beta_z=0, kappa=0, distance=10, mass_disk_log_m=10,
        mass_disk_rd=1)
    with pytest.raises(ModelEvaluationError):
        galaxy_parser.load(copy.deepcopy(galaxy)).plan_stage().evaluate(
            values)
    light = light_of(driver, galaxy).evaluate(values, GRID, DEPTH)
    still = light_of(driver, galaxy_of('spheroid')[0]).evaluate(
        SPHEROID_VALUES, GRID, DEPTH)
    np.testing.assert_array_equal(light, still)


def test_the_light_of_a_component_does_not_need_the_others(driver):
    # Without a dispersion, the layer has no equilibrium in its gravity.
    # The galaxy then has no light, but its bulge alone has
    galaxy, values = galaxy_of('layer_in_its_gravity')
    [layer], [bulge] = galaxy['components'], galaxy_of(
        'spheroid')[0]['components']
    galaxy['components'] = [
        layer | dict(name='layer'), bulge | dict(name='bulge')]
    own = {f'layer_{key}': value for key, value in values.items()
           if key not in MASS_VALUES}
    values = own | MASS_VALUES | dict(layer_dpt_a=0) | {
        f'bulge_{key}': value for key, value in SPHEROID_VALUES.items()}
    light = light_of(driver, galaxy)
    with pytest.raises(ModelEvaluationError, match="no solution"):
        light.evaluate(values, GRID, DEPTH)
    assert light.evaluate(values, GRID, DEPTH, components=[1]).any()


@pytest.mark.parametrize('shape', ['clouds', 'cone'])
def test_the_light_of_a_thick_component_needs_depth(driver, shape):
    galaxy, values = galaxy_of(shape)
    with pytest.raises(
            ValueError, match="component0: its light needs a depth axis"):
        light_of(driver, galaxy).evaluate(values, GRID)
