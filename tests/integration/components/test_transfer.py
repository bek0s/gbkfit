"""
Tests for radiative transfer along the line of sight
(see SceneEvaluation): the fields of the light of the emitters, which
the march reads.
"""

import logging

import numpy as np
import pytest

import gbkfit.params
from gbkfit.config import ConfigError
from gbkfit.grid import Coords, Grid, make_grid
from gbkfit.model import (
    Band, ContinuumTracer, DepthUnit, Extras, LinesTracer, Scene,
    SceneState, TransferScenePlan, View, galaxy_parser)
from gbkfit.model._transfer import (
    LineResolution, _ResolutionTracker, warn_resolution)
from gbkfit.model.components.plan import SceneTarget
from gbkfit.observation import (
    Depth, DepthGroup, ObservationGroup, observation_parser)
from gbkfit.observation.sky._scene import depth_axes, plan_scene
from support.components import ROTATION, SECH2, UNIFORM, disk
from support.models import evaluate_cases, group_plan, observation_group


# A spectral axis of velocities (the fields do not depend on it)
SPECTRAL = Grid((11,), Coords((10,), (5,), (0,), 0), 0)

DISK_PARAMS = dict(
    vsys=0, xpos=0.5, ypos=-1, posa=30, incl=60, rpt_a=1, rpt_s=3, rht_s=1,
    vpt_rt=2, vpt_vt=150, dpt_a=20)


def gas_disk(**options):
    """A disk of gas of the given options."""
    return disk(
        'line', dict(max=10, sep=1), rptraits=dict(type='gauss'), **options)


# The options of a thick disk, smooth or of clouds
SMOOTH = dict(rhtraits=SECH2)
CLOUDS = SMOOTH | dict(clouds=dict(type='fixed_count', nclouds=57_000))


def native_grid(size):
    """A grid of voxels of size 1, centred on 0."""
    return dict(
        spat_size=size, spat_step=(1.0, 1.0, 1.0),
        spat_zero=tuple(-(n / 2 - 0.5) for n in size), spat_rota=0.0,
        slab_zero=0, spec_size=SPECTRAL.size[0],
        spec_step=SPECTRAL.coords.step[0], spec_zero=SPECTRAL.zero()[0])


def component_plan(driver, component):
    """
    The plan of the light of a component (of a galaxy of it alone).
    """
    galaxy = galaxy_parser.load(dict(components=[component]))
    return galaxy.components()[0].plan(
        SceneTarget(
            driver, None, SPECTRAL, np.dtype(np.float32),
            View(True, LinesTracer()), None, None),
        True, None, 0.0)


def evaluate_fields(driver, component, params, grid):
    """
    Return the fields of a component on a grid, and its extra outputs.
    """
    plan = component_plan(driver, component)
    fields = driver.mem_alloc_d(
        plan.fields_layout().shape(grid), np.float32)
    extra = {}
    plan.evaluate_fields(params, grid, fields, extra, None)
    return driver.mem_copy_d2h(fields), extra


@pytest.mark.parametrize(
    'options', [SMOOTH, CLOUDS], ids=['smooth', 'clouds'])
def test_the_fields_of_a_thick_disk_are_its_light_and_kinematics(
        driver, options):
    (j, v, s, *_), extra = evaluate_fields(
        driver, gas_disk(**options), DISK_PARAMS,
        native_grid((24, 24, 24)))
    on = extra['bdata'] != 0
    np.testing.assert_allclose(j, extra['bdata'], rtol=1e-5)
    np.testing.assert_allclose(v[on], extra['vdata'][on], atol=1e-3)
    if options is SMOOTH:
        np.testing.assert_allclose(s[on], extra['ddata'][on], rtol=1e-6)
    else:
        # The line of the clouds of a voxel is as wide as the sum of
        # theirs: the spread of their velocities widens it
        assert np.all(s[on] >= extra['ddata'][on] * (1 - 1e-5))
        assert s[on].mean() > extra['ddata'][on].mean() + 0.1


def test_the_clouds_keep_their_dispersion_at_a_large_systemic_velocity(
        driver):
    # Clouds of one velocity: the line of each voxel is theirs (float32
    # would lose it in the moments of velocities of 3000)
    params = DISK_PARAMS | dict(vsys=3000, vpt_vt=0, dpt_a=10)
    (j, v, s), _ = evaluate_fields(
        driver, gas_disk(**CLOUDS), params, native_grid((24, 24, 24)))
    on = j != 0
    np.testing.assert_allclose(v[on], 3000, rtol=1e-6)
    np.testing.assert_allclose(s[on], 10, rtol=1e-4)


def test_the_fields_of_clouds_are_the_same_bits_every_time(driver):
    # The clouds add their moments up in fixed point, in any order
    grid = native_grid((24, 24, 24))
    fields, _ = evaluate_fields(driver, gas_disk(**CLOUDS), DISK_PARAMS, grid)
    again, _ = evaluate_fields(driver, gas_disk(**CLOUDS), DISK_PARAMS, grid)
    assert fields[0].any()
    np.testing.assert_array_equal(again, fields)


def test_a_thin_disk_is_a_layer_where_its_plane_crosses(driver):
    params = DISK_PARAMS | dict(xpos=0, ypos=0, posa=0)
    grid = native_grid((24, 24, 8))
    component = gas_disk()
    (j, v, s, position), extra = evaluate_fields(
        driver, component, params, grid)
    image = driver.mem_alloc_d((24, 24), np.float32)
    driver.mem_fill(image, 0)
    component_plan(driver, component).evaluate_emission(
        params, grid, dict(image=image), None, None)
    np.testing.assert_array_equal(j, driver.mem_copy_d2h(image))
    # The plane of the disk is at the depth |x| tan(incl) from the plane
    # of the sky (x along its minor axis), even beyond the depth axis
    on = j != 0
    x = np.broadcast_to(grid['spat_zero'][0] + np.arange(24), (24, 24))
    depth = grid['spat_zero'][2] + position
    np.testing.assert_allclose(
        np.abs(depth[on]), np.abs(x[on]) * np.tan(np.radians(60)),
        atol=1e-4)
    assert np.abs(depth[on]).max() > 4


def test_a_point_is_a_layer_at_its_depth(driver):
    params = dict(xpos=0.25, ypos=0.5, depth=2, flux=3, vsys=50, disp=-10)
    point = dict(
        type='line_point', kinematics=dict(type='gauss'), depth=True)
    grid = native_grid((6, 6, 8))
    (j, v, s, position), _ = evaluate_fields(driver, point, params, grid)
    on = j != 0
    assert on.sum() == 2 and j.sum() == pytest.approx(3)
    np.testing.assert_array_equal(v[on], 50)
    np.testing.assert_array_equal(s[on], 10)
    np.testing.assert_array_equal(position[on], 2 + 3.5)
    np.testing.assert_array_equal(np.stack((v, s, position))[:, ~on], 0)


# A galaxy of gas, stars and dust, seen through a grid and through
# radiative transfer
GAS = gas_disk(name='gas', rhtraits=SECH2)
THIN_GAS = gas_disk(name='gas')
THIN_GAS_BAR = dict(
    type='line_thin_bar', name='gas', profile=dict(type='ferrers'), rmax=10,
    shape=dict(type='boxy'), vptraits=ROTATION, dptraits=UNIFORM)
DUST = disk(
    'dust', dict(max=10, sep=1), name='dust', rptraits=dict(type='gauss'),
    rhtraits=SECH2)
NUCLEUS = dict(
    type='line_point', name='nucleus', kinematics=dict(type='gauss'),
    depth=True)
OUTFLOW = dict(
    type='line_cone', name='outflow', rnodes=[0, 1, 3, 6],
    rptraits=dict(type='uniform'), rhtraits=dict(type='gauss', zmax=1),
    vptraits=dict(type='uniform', direction='out'),
    dptraits=dict(type='uniform'))

# A cone, a spheroid and a bar of gas, which can absorb their own lines
# too, and their parameters
GAS_CONE = OUTFLOW | dict(name='gas')
GAS_SPHEROID = dict(
    type='line_spheroid', name='gas', rmax=8,
    profile=dict(type='sersic'), shape=dict(type='flattened'),
    vptraits=dict(type='uniform', direction='tan'),
    dptraits=dict(type='uniform'))
GAS_BAR = GAS_SPHEROID | dict(type='line_thick_bar', shape=dict(type='boxy'))
CONE_PARAMS = dict(
    vsys=0, xpos=0.5, ypos=-1, posa=30, incl=60, wall=30, rpt_a=1,
    rht_s=0.4, vpt_vo=200, dpt_a=40)
SPHEROID_PARAMS = dict(
    vsys=0, xpos=0.5, ypos=-1, posa=30, incl=60, ie=1, re=3, n=1.5, q=0.6,
    vpt_vt=150, dpt_a=40)
BAR_PARAMS = SPHEROID_PARAMS | dict(p=0.5, q=0.4, c0=1, azim=30, omega=10)

PROPERTIES = dict(
    gas_vsys=0, gas_xpos=0.5, gas_ypos=-1, gas_posa=30, gas_incl=60,
    gas_rpt_a=1, gas_rpt_s=3, gas_rht_s=1, gas_vpt_rt=2, gas_vpt_vt=150,
    gas_dpt_a=20, dust_xpos=0, dust_ypos=0, dust_posa=40, dust_incl=70,
    dust_rpt_a=0.3, dust_rpt_s=4, dust_rht_s=0.5, nucleus_xpos=0.3,
    nucleus_ypos=0.6, nucleus_depth=0.7, nucleus_flux=20, nucleus_vsys=30,
    nucleus_disp=25)

# Extinction laws whose ratios differ much between halpha and nii6583
LAWS = [
    dict(type='table', wavelengths=[0.65, 0.66], ratios=[2.0, 0.5]),
    dict(type='table', wavelengths=[0.65, 0.66], ratios=[0.5, 2.0])]


def cubes_of(
        force_evaluation, driver, components, properties,
        **observation):
    """
    The model data of a galaxy of the given components seen on a depth
    axis and through radiative transfer (a spectral cube by default).
    """
    observation = dict(observation=dict(
        type='pixel_spectra', size=[24, 24], step=[1, 1],
        spectral=dict(size=31, step=10, convention='relativistic'))
    ) | observation
    models = []
    for evaluation in ('depth', 'transfer'):
        force_evaluation(evaluation)
        case = dict(
            observation, driver=dict(type=driver.type()),
            galaxy=dict(components=components))
        data, _ = evaluate_cases([case], of_model([case], properties))
        models.append(next(iter(data[0].values())).data)
    return models


def of_model(cases, properties):
    """
    Those of the properties that the model of cases has (the tests share
    properties between models with and without some components or
    heights).
    """
    pdescs = observation_group(cases).pdescs()
    return {key: value for key, value in properties.items() if key in pdescs}


def assert_same_model(actual, desired):
    # To 1e-5 of the peak: on a grid, the lines of a point have tails
    # beyond the 5 dispersions where the march, as the disks, cuts them
    np.testing.assert_allclose(
        actual, desired, rtol=1e-5, atol=1e-5 * np.abs(desired).max())


@pytest.mark.parametrize('components', [
    [GAS],
    [GAS, DUST],
    [THIN_GAS, DUST],
    [THIN_GAS_BAR, DUST],
    [NUCLEUS, DUST],
    [GAS, NUCLEUS, DUST, THIN_GAS | dict(name='gas2')]],
    ids=['thick', 'dust', 'thin', 'thin_bar', 'point', 'all'])
def test_transfer_gives_what_a_depth_axis_gives(
        driver, force_evaluation, components):
    properties = PROPERTIES | dict(
        gas_azim=40, gas_i0=1, gas_rout=8, gas_b=2, gas_p=0.5, gas_c0=1,
        gas_omega=10) | {
        key.replace('gas_', 'gas2_'): value
        for key, value in PROPERTIES.items() if key.startswith('gas_')}
    grid, transfer = cubes_of(
        force_evaluation, driver, components, properties)
    assert grid.max() > 0
    assert_same_model(transfer, grid)


def test_transfer_dims_each_line_by_its_law(
        driver, force_evaluation):
    # Two laws and two lines: a cube of opacity for each law, and the
    # light of each line dimmed by its ratios
    gas = GAS | dict(lines=['halpha', 'nii6583'])
    dusts = [DUST | dict(name=f'dust{i}', law=law)
             for i, law in enumerate(LAWS)]
    properties = PROPERTIES | dict(gas_nii6583_ratio=0.5) | {
        f'dust{i}_{key.removeprefix("dust_")}': value
        for i in range(2) for key, value in PROPERTIES.items()
        if key.startswith('dust_')}
    grid, transfer = cubes_of(
        force_evaluation, driver, [gas] + dusts, properties,
        observation=dict(
            type='pixel_spectra', size=[24, 24], step=[1, 1], rval=[0, 0],
            spectral=dict(
                size=81, step=25, rval=500, rest='6564.61 Angstrom')))
    assert_same_model(transfer, grid)


def test_transfer_gives_what_a_depth_axis_gives_for_an_image(
        driver, force_evaluation):
    stars = GAS | dict(type='continuum_thick_disk', name='stars')
    del stars['vptraits'], stars['dptraits']
    properties = PROPERTIES | dict(
        stars_xpos=0.5, stars_ypos=-1, stars_posa=30, stars_incl=60,
        stars_rpt_a=1, stars_rpt_s=3, stars_rht_s=1)
    grid, transfer = cubes_of(
        force_evaluation, driver, [stars, DUST], properties,
        observation=dict(type='pixel_brightness', size=[24, 24]))
    assert_same_model(transfer, grid)


def test_transfer_keeps_the_moments_of_monte_carlo_clouds(
        driver, force_evaluation):
    # The clouds of a voxel become one line of their flux, mean velocity
    # and width: the moments of each spaxel are kept
    gas = GAS | CLOUDS
    grid, transfer = cubes_of(
        force_evaluation, driver, [gas, DUST], PROPERTIES,
        observation=dict(
            type='pixel_spectra', size=[24, 24], step=[1, 1],
            spectral=dict(size=61, step=10, convention='relativistic')))
    velocity = (np.arange(61) - 30) * 10.0
    flux = grid.sum(axis=0)
    on = flux > 1e-3 * flux.max()

    def moments(cube):
        spectra = cube[:, on]
        flux = spectra.sum(axis=0)
        mean = velocity @ spectra / flux
        return flux, mean, np.sqrt(velocity ** 2 @ spectra / flux - mean ** 2)

    for desired, actual, rtol in zip(
            moments(grid), moments(transfer), (1e-5, 1e-5, 1e-4)):
        np.testing.assert_allclose(
            actual, desired, rtol=rtol, atol=rtol * np.abs(desired).max())


def line_opacity(gas, coefficients):
    """
    A component that absorbs its lines (self_absorption), of the given
    coefficient traits.
    """
    return gas | dict(self_absorption=dict(coefficients=coefficients))


def transfer_cube(driver, components, properties):
    """
    The spectral cube of components seen through radiative transfer.
    """
    case = dict(
        driver=dict(type=driver.type()),
        observation=dict(
            type='pixel_spectra', size=[24, 24], step=[1, 1],
            spectral=dict(size=61, step=10, convention='relativistic')),
        galaxy=dict(components=components))
    names = {component['name'] for component in components}
    data, _ = evaluate_cases([case], {
        key: value for key, value in properties.items()
        if key.split('_')[0] in names})
    return data[0]['spectra'].data


@pytest.mark.parametrize(
    'kind', ['smooth', 'clouds', 'cone', 'spheroid', 'bar'])
def test_line_opacity_saturates_at_the_source_function(
        driver, force_evaluation, kind):
    # Each voxel's optical depth at each channel is its light there over
    # S (a uniform coefficient 1/S), so the light of each channel is S
    # (1 - exp(-I / S)), I that without line opacity, whatever the
    # geometry: of a thick disk, smooth or of clouds, a cone, a spheroid
    # or a bar. (I by radiative transfer too, where the clouds of a
    # voxel are one line, as they are with line opacity; a depth axis
    # keeps their lines)
    force_evaluation('transfer')
    gas, properties = dict(
        smooth=(GAS, PROPERTIES),
        clouds=(GAS | CLOUDS, PROPERTIES),
        cone=(GAS_CONE, _prefixed(CONE_PARAMS)),
        spheroid=(GAS_SPHEROID, _prefixed(SPHEROID_PARAMS)),
        bar=(GAS_BAR, _prefixed(BAR_PARAMS)))[kind]
    thin = transfer_cube(driver, [gas], properties)
    source = thin.max() / 3
    for coefficient, expected in (
            (0, thin), (1 / source, source * -np.expm1(-thin / source))):
        cube = transfer_cube(
            driver,
            [line_opacity(gas, dict(type='uniform'))],
            properties | dict(gas_op_a=coefficient))
        assert_same_model(cube, expected)
    assert cube.sum() < 0.8 * thin.sum()


def _prefixed(params):
    """
    The parameters of the component 'gas', by their names in a galaxy.
    """
    return {f'gas_{name}': value for name, value in params.items()}


@pytest.mark.parametrize('component, params', [
    (GAS_CONE, CONE_PARAMS), (GAS_SPHEROID, SPHEROID_PARAMS),
    (GAS_BAR, BAR_PARAMS)], ids=['cone', 'spheroid', 'bar'])
def test_the_fields_of_line_opacity_are_the_light_times_the_coefficient(
        driver, component, params):
    # One field of line opacity after j, v and s, of the one line
    coefficient = 0.25
    (j, _, _, k), extra = evaluate_fields(
        driver, line_opacity(component, dict(type='uniform')),
        params | dict(op_a=coefficient), native_grid((24, 24, 24)))
    assert j.max() > 0
    np.testing.assert_allclose(k, coefficient * j, rtol=1e-6)


@pytest.mark.parametrize('component', [GAS, GAS_CONE, GAS_SPHEROID],
                         ids=['thick', 'cone', 'spheroid'])
def test_an_image_of_lines_cannot_see_line_opacity(driver, component):
    case = dict(
        driver=dict(type=driver.type()),
        observation=dict(
            type='pixel_brightness', size=[24, 24],
            tracer=dict(type='lines')),
        galaxy=dict(components=[
            line_opacity(component, dict(type='uniform'))]))
    with pytest.raises(
            ValueError, match="an image of lines cannot see a component "
                              "with line opacity"):
        group_plan([case])


@pytest.mark.parametrize('separation, dims', [(300, False), (0, True)])
def test_lines_absorb_only_at_their_velocities(
        driver, separation, dims):
    # Two face-on disks (each of one velocity on every line of sight):
    # far apart in velocity, each is seen as if alone; at one velocity,
    # the one behind is dimmed
    disks = [
        line_opacity(GAS | dict(name=name), dict(type='uniform'))
        for name in ('gas', 'gas2')]
    properties = {}
    for name, vsys in (('gas', -separation / 2), ('gas2', separation / 2)):
        properties |= {
            key.replace('gas_', f'{name}_'): value
            for key, value in PROPERTIES.items() if key.startswith('gas_')}
        properties |= {
            f'{name}_vsys': vsys, f'{name}_incl': 0, f'{name}_op_a': 100}
    both = transfer_cube(driver, disks, properties)
    alone = sum(
        transfer_cube(driver, [disk], properties)
        for disk in disks)
    if dims:
        assert both.sum() < 0.95 * alone.sum()
    else:
        assert_same_model(both, alone)


def test_named_lines_take_a_coefficient_each(driver):
    coefficients = dict(
        halpha=dict(type='uniform'),
        nii6583=[dict(type='uniform'), dict(type='exponential')])
    galaxy = galaxy_parser.load(dict(components=[line_opacity(
        GAS | dict(lines=['halpha', 'nii6583']), coefficients)]))
    assert {'gas_op_halpha_a', 'gas_op_nii6583_a', 'gas_op2_nii6583_a',
            'gas_op2_nii6583_s'} <= set(galaxy.pdescs())
    dumped = galaxy_parser.dump(galaxy)
    assert galaxy_parser.dump(galaxy_parser.load(dumped)) == dumped


def test_a_uniform_coefficient_is_not_discouraged(caplog):
    # Unlike a uniform density: one source function is common
    caplog.set_level(logging.WARNING)
    galaxy_parser.load(dict(components=[
        line_opacity(GAS, dict(type='uniform'))]))
    assert 'discouraged' not in caplog.text


@pytest.mark.parametrize('component, message', [
    (line_opacity(GAS, dict(halpha=dict(type='uniform'))),
     "one line without a name"),
    (line_opacity(
        GAS | dict(lines=['halpha', 'nii6583']),
        dict(halpha=dict(type='uniform'))),
     "needs the coefficients of every line"),
    (line_opacity(THIN_GAS, dict(type='uniform')),
     r"options of a thick disk \(e\.g\. type: line_thick_disk\), which a "
     r"thin disk does not take: 'self_absorption'"),
    # A continuum has no lines to absorb
    (line_opacity(
        GAS | dict(type='continuum_thick_disk'), dict(type='uniform')),
     "unknown options: 'self_absorption'"),
    (line_opacity(
        GAS_CONE | dict(type='continuum_cone'), dict(type='uniform')),
     "unknown options: 'self_absorption'"),
    (line_opacity(
        GAS_SPHEROID | dict(type='continuum_spheroid'),
        dict(type='uniform')),
     "unknown options: 'self_absorption'"),
    (line_opacity(
        dict(type='line_jeans_spheroid', name='gas', rmax=8,
             profile=dict(type='sersic')), dict(type='uniform')),
     "unknown options: 'self_absorption'")])
def test_line_opacity_errors(driver, component, message):
    case = dict(
        driver=dict(type=driver.type()),
        observation=dict(
            type='pixel_spectra', size=[24, 24], step=[1, 1],
            spectral=dict(size=31, step=10, convention='relativistic')),
        galaxy=dict(components=[component]))
    with pytest.raises((ConfigError, ValueError), match=message):
        group_plan([case])


@pytest.mark.parametrize(
    'options', [SMOOTH, CLOUDS], ids=['smooth', 'clouds'])
@pytest.mark.parametrize('size', [24, 8])
def test_slabs_give_the_same_model(driver, options, size):
    # A thick disk with line opacity, a thin disk, a point, a cone and
    # dust, on the depth axis at once, a plane at a time, and in slabs
    # of 7 planes; and of a small field, whose depth axis goes on beyond
    # its voxels
    gas = line_opacity(GAS, dict(type='uniform')) | options
    components = [
        gas, NUCLEUS, DUST, THIN_GAS | dict(name='gas2'), OUTFLOW]
    properties = PROPERTIES | dict(gas_op_a=0.5) | {
        key.replace('gas_', 'gas2_'): value
        for key, value in PROPERTIES.items() if key.startswith('gas_')} \
        | dict(
            outflow_vsys=0, outflow_xpos=0.5, outflow_ypos=-1,
            outflow_posa=30, outflow_incl=60, outflow_wall=30,
            outflow_rpt_a=0.2, outflow_rht_s=0.4, outflow_vpt_vo=200,
            outflow_dpt_a=40)
    models = []
    for slab in (None, 1, 7):
        case = dict(
            driver=dict(type=driver.type()),
            **({} if slab is None else dict(depth=dict(slab=slab))),
            observation=dict(
                type='pixel_spectra', size=[size, size], step=[1, 1],
                spectral=dict(size=31, step=10, convention='relativistic')),
            galaxy=dict(components=components))
        data, extra = evaluate_cases([case], of_model([case], properties))
        models.append((data[0]['spectra'].data, extra))
    (cube, extra), *others = models
    for other_cube, other_extra in others:
        assert_same_model(other_cube, cube)
        assert names(other_extra) == names(extra)
        for name, ids in (
                ('odata', dict(component='dust')), ('total_bdata', {}),
                ('vdata', dict(component='gas')),
                ('vdata', dict(component='outflow'))):
            value = extra.get(name, **ids).data
            np.testing.assert_allclose(
                other_extra.get(name, **ids).data, value, rtol=1e-5,
                atol=1e-6 * np.nanmax(np.abs(value)))


def names(extra):
    """Return the names and the ids of the extra outputs."""
    return {(x.name, tuple(sorted(x.ids.items()))) for x in extra}


def galaxies_model(
        driver, galaxies, properties, depth_order=None, with_extras=True,
        kind=None, **observation):
    """
    The model data of an observation of several galaxies through
    radiative transfer, of a kind (its type and options; a spectral cube
    by default) and the given options, front to back in the given order
    (that of the galaxies if None), and its extras (none without
    with_extras: the evaluation of fits). The galaxies take those of the
    properties that they have (see of_model). Its depth axis holds the
    tails of the disks (beyond their last ring) on every line of sight:
    on the default one, the diagonal of the grid, a group of galaxies,
    on an axis as long as theirs together, would hold more of them than
    its galaxies alone.
    """
    kind = kind or dict(
        type='pixel_spectra', size=[24, 24], step=[1, 1],
        spectral=dict(size=31, step=10, convention='relativistic'))
    observation = kind | dict(depth=dict(extent=120)) | observation
    if depth_order is None:
        depth_order = [galaxy['name'] for galaxy in galaxies]
    group = ObservationGroup(
        galaxy_parser.load(galaxies),
        observation_parser.load([observation]), depth_order=depth_order)
    plan = group.plan(driver)
    pdescs = group.pdescs()
    params = gbkfit.params.ParamSpace.from_properties(pdescs, {
        key: value for key, value in properties.items() if key in pdescs})
    extra = Extras() if with_extras else None
    data = plan.model_h(params.evaluate(), extra)
    return next(iter(data[0].values())).data, extra


def galaxy_properties(galaxy, properties):
    """The properties of a galaxy of the given name (prefixed)."""
    return {f'{galaxy}_{key}': value for key, value in properties.items()}


@pytest.mark.parametrize('dust_in_front', [True, False])
def test_the_dust_of_a_galaxy_dims_the_galaxies_behind_it(
        driver, dust_in_front):
    # An image of a face-on disk of stars at z = 1, and a galaxy of
    # face-on dust at z = 0.5 of a law whose ratio is 3 - 2.5
    # (wavelength - 0.2): in front of the stars, the dust dims them at
    # the wavelength of the band in its own rest frame; behind them, not
    # at all
    stars = dict(
        THIN_GAS, type='continuum_thin_disk', name='stars', vptraits=None,
        dptraits=None)
    dust = DUST | dict(law=dict(
        type='table', wavelengths=[0.2, 1.0], ratios=[3.0, 1.0]))
    galaxies = [
        dict(name='back', components=[stars], redshift=1.0),
        dict(name='front', components=[dust], redshift=0.5)]
    properties = galaxy_properties('back', dict(
        stars_xpos=0, stars_ypos=0, stars_posa=0, stars_incl=0,
        stars_rpt_a=1, stars_rpt_s=4))
    properties |= galaxy_properties('front', dict(
        dust_xpos=0, dust_ypos=0, dust_posa=0, dust_incl=0, dust_rpt_a=0.5,
        dust_rpt_s=4, dust_rht_s=1))
    order = ['front', 'back'] if dust_in_front else ['back', 'front']
    image = dict(
        kind=dict(type='pixel_brightness', size=[24, 24]),
        tracer=dict(type='continuum', band=dict(
            name='r', wavelength='6166 Angstrom')))
    clear, _ = galaxies_model(driver, galaxies[:1], properties, **image)
    model, extra = galaxies_model(
        driver, galaxies, properties, order, **image)
    tau = extra.get('odata', galaxy='front', component='dust').data.sum(
        axis=0)
    wavelength = 0.6166
    ratio = 3 - 2.5 * (wavelength / 1.5 - 0.2)
    expected = clear * np.exp(-ratio * tau) if dust_in_front else clear
    assert tau.max() > 0.1
    assert_same_model(model, expected)


def test_line_opacity_continues_into_the_galaxies_behind(driver):
    # Two galaxies of gas at one place on the sky; the one in front has
    # line opacity of a uniform coefficient 1/S, so its light is S (1 -
    # e^-t), t = I / S of its light without line opacity, and that of
    # the one behind is dimmed by e^-t
    # (see test_line_opacity_saturates_at_the_source_function). Swapping
    # their order swaps the roles. (Without extras: the evaluation of
    # fits.)
    gas = line_opacity(GAS, dict(type='uniform'))
    galaxies = [dict(name=name, components=[gas]) for name in ('a', 'b')]
    properties = {}
    for name, posa in (('a', 30), ('b', 120)):
        properties |= galaxy_properties(name, {
            key: value for key, value in PROPERTIES.items()
            if key.startswith('gas_')} | dict(gas_posa=posa, gas_op_a=0))

    def model(order, **values):
        return galaxies_model(
            driver, galaxies, properties | values, order,
            with_extras=False)[0]

    thin_a = model(['a', 'b'], b_gas_rpt_a=0)
    thin_b = model(['a', 'b'], a_gas_rpt_a=0)
    source = thin_a.max() / 3
    dimmed = np.exp(-thin_a / source)
    in_front = model(['a', 'b'], a_gas_op_a=1 / source)
    behind = model(['b', 'a'], a_gas_op_a=1 / source)
    assert_same_model(in_front, source * (1 - dimmed) + dimmed * thin_b)
    assert_same_model(behind, source * (1 - dimmed) + thin_b)
    assert in_front.sum() < 0.95 * behind.sum()


def test_galaxies_without_opacity_add_up_in_any_order(driver):
    # Their light just adds up, in any order, behind a galaxy with dust
    galaxies = [
        dict(name='a', components=[GAS, DUST]),
        dict(name='b', components=[GAS]),
        dict(name='c', components=[GAS])]
    properties = {}
    for name in ('a', 'b', 'c'):
        values = PROPERTIES if name == 'a' else {
            key: value for key, value in PROPERTIES.items()
            if key.startswith('gas_')}
        properties |= galaxy_properties(name, values)
    model, _ = galaxies_model(driver, galaxies, properties, ['a', 'b', 'c'])
    swapped, _ = galaxies_model(
        driver, galaxies, properties, ['a', 'c', 'b'])
    assert_same_model(swapped, model)


def test_a_group_at_one_place_is_a_galaxy_of_all(driver):
    # Two galaxies of a group at separation 0 (gas; and dust with a
    # point in it) are one galaxy of all their components: the dust dims
    # the gas and the point voxel by voxel. The march of the group
    # writes its extras under its name.
    gas = {k: v for k, v in PROPERTIES.items() if k.startswith('gas_')}
    rest = {k: v for k, v in PROPERTIES.items() if k not in gas}
    one, _ = galaxies_model(
        driver, [dict(name='one', components=[GAS, DUST, NUCLEUS])],
        galaxy_properties('one', PROPERTIES))
    galaxies = [
        dict(name='a', components=[GAS]),
        dict(name='b', components=[DUST, NUCLEUS])]
    properties = galaxy_properties('a', gas) \
        | galaxy_properties('b', rest) | dict(b_separation=0)
    pair, extra = galaxies_model(
        driver, galaxies, properties, [DepthGroup('pair', ('a', 'b'))])
    assert_same_model(pair, one)
    assert extra.find('total_unabsorbed', group='pair')
    assert extra.find('bdata', galaxy='a', component='gas')


@pytest.mark.parametrize('separation', [100, -100])
def test_a_group_far_apart_is_its_galaxies_in_order(driver, separation):
    # Far apart (by whole voxels), the galaxies of a group are the
    # galaxies in the order of their separation, and leaving out more of
    # the empty stretch between them changes nothing
    galaxies = [
        dict(name='a', components=[GAS, DUST]),
        dict(name='b', components=[GAS])]
    properties = galaxy_properties('a', PROPERTIES) | galaxy_properties(
        'b', {k: v for k, v in PROPERTIES.items() if k.startswith('gas_')})

    def model(order, **values):
        return galaxies_model(
            driver, galaxies, properties | values, order,
            with_extras=False)[0]

    group = [DepthGroup('pair', ('a', 'b'))]
    ordered = model(['a', 'b'] if separation > 0 else ['b', 'a'])
    assert_same_model(model(group, b_separation=separation), ordered)
    assert_same_model(model(group, b_separation=3 * separation), ordered)


@pytest.mark.parametrize('gas', [
    GAS, GAS | dict(clouds=dict(type='fixed_count', nclouds=200_000)),
    THIN_GAS, GAS_CONE, GAS_SPHEROID, line_opacity(GAS, dict(type='uniform')),
    NUCLEUS | dict(name='gas')], ids=[
        'smooth', 'clouds', 'thin', 'cone', 'spheroid', 'line_opacity',
        'point'])
@pytest.mark.parametrize('separation', [0, 7.3, 60])
def test_a_group_in_a_small_field_has_all_its_light(driver, gas, separation):
    # Inclined galaxies deeper than the field of 8 arcsec, over one
    # another, close and apart: what voxels that go on far enough give
    galaxies = [
        dict(name=name, components=[gas, DUST]) for name in ('a', 'b')]
    values = PROPERTIES | dict(
        gas_wall=30, gas_vpt_vo=200, gas_ie=1, gas_re=3, gas_n=1.5,
        gas_q=0.6, gas_op_a=0.5, gas_xpos=0, gas_ypos=0, gas_flux=20,
        gas_disp=25, gas_depth=8, gas_rpt_s=5, dust_rpt_s=6)
    properties = dict(b_separation=separation)
    for name, incl in (('a', 78), ('b', 60)):
        properties |= galaxy_properties(
            name, values | dict(gas_incl=incl, dust_incl=incl))
    kind = dict(
        type='pixel_spectra', size=[8, 8], step=[1, 1],
        spectral=dict(size=31, step=20, convention='relativistic'))

    def image(**depth):
        cube, _ = galaxies_model(
            driver, galaxies, properties,
            [DepthGroup('pair', ('a', 'b'))], False, kind, depth=depth)
        return cube.sum(axis=0)
    data, whole = image(), image(extent=160, step=1)
    assert data.sum() == pytest.approx(whole.sum(), rel=0.003)
    np.testing.assert_allclose(data, whole, atol=0.01 * whole.max())


def test_the_galaxies_of_a_group_move_from_one_evaluation_to_the_next(driver):
    # As in a fit: one plan gives what a plan for each separation does,
    # with more planes and with fewer than before
    galaxies = galaxy_parser.load([
        dict(name=name, components=[GAS, DUST]) for name in ('a', 'b')])
    group = ObservationGroup(
        galaxies, observation_parser.load([dict(
            type='pixel_spectra', size=[8, 8], step=[1, 1],
            spectral=dict(size=31, step=20, convention='relativistic'),
            depth=dict(slab=5))]),
        depth_order=[DepthGroup('pair', ('a', 'b'))])
    values = galaxy_properties('a', PROPERTIES) \
        | galaxy_properties('b', PROPERTIES)
    values = {name: values.get(name, 0) for name in group.pdescs()}

    def model(plan, separation):
        data = plan.model_h(values | dict(b_separation=separation))
        return next(iter(data[0].values())).data
    plan = group.plan(driver)
    for separation in (0, 90, 7.3, -40, 0):
        np.testing.assert_array_equal(
            model(plan, separation), model(group.plan(driver), separation))


@pytest.mark.parametrize('depth_order, message', [
    (['a'], r"must place the galaxies \['b'\]"),
    (['a', 'c'], r"names unknown galaxies \['c'\]"),
    (['a', 'b', 'a'], "repeats galaxies"),
    ([DepthGroup('pair', ('a',)), 'b'], "at least two galaxies"),
    ([DepthGroup('a', ('a', 'b'))], "the name of a galaxy")])
def test_several_galaxies_errors(driver, depth_order, message):
    galaxies = [
        dict(name='a', components=[GAS, DUST]),
        dict(name='b', components=[DUST])]
    with pytest.raises(ValueError, match=message):
        galaxies_model(driver, galaxies, {}, depth_order)


def transfer_case(driver, components, nchannels=31, step=10, **depth):
    """
    A case of a spectral cube of components, of the given options of its
    depth axis, if any (e.g. of radiative transfer, which line opacity
    needs).
    """
    return dict(
        driver=dict(type=driver.type()),
        **({} if not depth else dict(depth=depth)),
        observation=dict(
            type='pixel_spectra', size=[24, 24], step=[1, 1],
            spectral=dict(
                size=nchannels, step=step, convention='relativistic')),
        galaxy=dict(components=components))


def evaluate_transfer(case, properties):
    """The spectral cube and the extras of a case of transfer_case."""
    names = {component['name'] for component in case['galaxy']['components']}
    data, extra = evaluate_cases([case], {
        key: value for key, value in properties.items()
        if key.split('_')[0] in names})
    return data[0]['spectra'].data, extra


def test_subchannels_march_each_channel_at_finer_channels(
        driver):
    # A face-on disk of narrow lines with line opacity of a uniform
    # coefficient 1/S (each channel is S (1 - exp(-I / S)),
    # see test_line_opacity_saturates_at_the_source_function): with 4
    # sub-channels, each channel is the mean of 4 channels 4 times
    # narrower; light without line opacity is the same with any number
    gas = line_opacity(GAS, dict(type='uniform'))
    properties = PROPERTIES | dict(gas_incl=0, gas_dpt_a=4)

    def cube(nchannels, step, subchannels, coefficient):
        return evaluate_transfer(transfer_case(
            driver, [gas], nchannels, step, subchannels=subchannels),
            properties | dict(gas_op_a=coefficient))[0]
    fine_thin = cube(31 * 4, 2.5, 1, 0)
    source = fine_thin.max() / 3
    expected = (source * -np.expm1(-fine_thin / source)).reshape(
        (31, 4) + fine_thin.shape[1:]).mean(axis=1)
    assert_same_model(cube(31, 10, 4, 1 / source), expected)
    assert np.abs(cube(31, 10, 1, 1 / source) - expected).max() \
        > 0.01 * expected.max()
    assert_same_model(cube(31, 10, 4, 0), cube(31, 10, 1, 0))


def test_transfer_extras(driver):
    # Gas with line opacity of a uniform coefficient 1/S, and dust: the
    # light without opacity is that of the gas alone, and the optical
    # depth of its lines at each channel is that light over S
    thin, _ = evaluate_transfer(
        transfer_case(driver, [GAS]), PROPERTIES)
    source = thin.max() / 3
    _, extra = evaluate_transfer(transfer_case(
        driver, [line_opacity(GAS, dict(type='uniform')), DUST],
        subchannels=2), PROPERTIES | dict(gas_op_a=1 / source))
    unabsorbed = extra.get('total_unabsorbed')
    line_tau = extra.get('total_line_tau')
    assert unabsorbed.spectral_axis == line_tau.spectral_axis == 2
    assert_same_model(unabsorbed.data, thin)
    assert_same_model(line_tau.data, thin / source)
    assert not extra.find('total_obdata')


def test_subchannels_option():
    assert Depth(subchannels=4).dump()['subchannels'] == 4
    for subchannels, error, message in (
            (0, ValueError, "at least 1 and at most 64"),
            (65, ValueError, "at least 1 and at most 64"),
            (2.5, TypeError, "of type int")):
        with pytest.raises(error, match=message):
            Depth(subchannels=subchannels)


@pytest.mark.parametrize('incl, dispersion, subchannels, warnings', [
    (0, 20, 1, []),
    (0, 4, 1, ["raise the option subchannels of the observation (depth: "
               "{subchannels: ...}) to 4"]),
    (0, 4, 4, []),
    (90, 5, 4, ["does not resolve line opacity along the line of sight"])])
def test_a_coarse_march_of_line_opacity_warns(
        driver, caplog, incl, dispersion, subchannels,
        warnings):
    # Optically thick lines in channels of 10 km/s. Face-on (one
    # velocity on each line of sight), lines narrower than the channels
    # need sub-channels; edge-on, of a rotation curve flat almost from
    # the centre, the velocity changes along the line of sight by more
    # than the dispersion between adjacent voxels
    properties = PROPERTIES | dict(
        gas_incl=incl, gas_dpt_a=dispersion, gas_vpt_rt=0.5)
    thin, _ = evaluate_transfer(
        transfer_case(driver, [GAS]), properties)
    caplog.set_level(logging.WARNING)
    evaluate_transfer(transfer_case(
        driver, [line_opacity(GAS, dict(type='uniform'))],
        subchannels=subchannels), properties | dict(gas_op_a=3 / thin.max()))
    logged = [
        record.getMessage() for record in caplog.records
        if 'radiative transfer does not resolve' in record.getMessage()]
    assert len(logged) == len(warnings)
    for warning, message in zip(warnings, logged):
        assert warning in message


def test_the_resolution_is_that_of_voxels_of_light_and_opacity():
    # A line of sight of 5 voxels in channels of 10, whose velocity
    # jumps by 100 at each. The second emits nothing and the fourth has
    # no opacity, both of narrow lines: they do not count, so that no
    # two that count are neighbours
    emission, velocity, dispersion, opacity = np.array([
        [0.5, 0, 0.5, 0.5, 0.5], [0, 100, 200, 300, 400],
        [10, 1, 10, 1, 20], [2, 2, 2, 0, 2]])
    fields = np.stack((emission, velocity, dispersion, opacity))
    everywhere = np.ones((1, 1), dtype=bool)

    def resolution(*slabs):
        tracker = _ResolutionTracker(10.0, (1, 1))
        for slab in slabs:
            tracker.add((0, 0), slab[:, :, None, None], np.ones(1))
        return tracker.resolution(everywhere)
    assert resolution(fields) == (1.0, 0.0)
    # The last after the third, in one slab or in the next
    assert resolution(fields[:, [2, 4]]) == (1.0, 20.0)
    assert resolution(fields[:, [2]], fields[:, [4]]) == (1.0, 20.0)


def test_beyond_the_most_sub_channels_the_warning_says_to_oversample(
        caplog):
    # Channels 100 times as wide as the lines need 134 sub-channels,
    # more than the march takes: the rest is oversampling of the axis
    caplog.set_level(logging.WARNING)
    warn_resolution(LineResolution(100.0, 0.0, 0.0), 10.0, 1, 1.0)
    message, = [record.getMessage() for record in caplog.records]
    assert "to 64, the most, and oversample the spectral axis 3 times" \
        in message


@pytest.mark.parametrize('incl, depth_step, lsf_sigma, warns', [
    (90, None, None, True),
    (90, 0.05, None, False),
    (90, None, 100, False),
    (0, None, None, False)])
def test_a_coarse_depth_axis_warns_about_the_light(
        driver, caplog, incl, depth_step, lsf_sigma, warns):
    # Lines narrower than the change of the velocity between adjacent
    # voxels add up as a comb (edge-on, of a rotation curve flat almost
    # from the centre), unless a finer depth axis resolves it or the
    # instrument smooths it; face-on, each line of sight has one
    # velocity
    # On a depth axis: gas without opacity
    case = transfer_case(driver, [GAS])
    if depth_step is not None:
        case['depth'] = dict(step=depth_step)
    if lsf_sigma is not None:
        case['observation'] |= dict(lsf=dict(
            type='gauss', sigma=f'{lsf_sigma} km/s'))
    caplog.set_level(logging.WARNING)
    evaluate_transfer(case, PROPERTIES | dict(
        gas_incl=incl, gas_dpt_a=5, gas_vpt_rt=0.5))
    assert warns == ('does not resolve the velocity of the light'
                     in caplog.text)


def test_lines_of_zero_dispersion_are_left_out_of_the_checks(
        driver):
    # No resolution resolves them: the checks of an evaluation with
    # extras (which divide by the dispersion) leave out optically thick
    # lines of zero dispersion
    gas = line_opacity(GAS, dict(type='uniform'))
    _, extra = evaluate_transfer(
        transfer_case(driver, [gas]),
        PROPERTIES | dict(gas_op_a=50, gas_dpt_a=0))
    assert extra.get('total_line_tau').data.max() > 1


# The transmission of a scene for the light from behind it (e.g. of the
# planes behind a lens plane): that of the whole column of its galaxies,
# as the light of a galaxy marched behind them is dimmed

def plan_galaxies(
        driver, galaxies, emitters, view, grid, behind=False, subchannels=1):
    """
    Return the galaxies of the given configurations (with names), the
    names of their parameters (each prefixed by the name of its galaxy)
    and the plan of their scene on a grid (see plan_scene): of the light
    of the given components of each (emitters, by index), front to back
    in their order, with light from behind it or not, of the given
    number of sub-channels of the march.
    """
    loaded = galaxy_parser.load(galaxies)
    mappings = [
        {name: f'{galaxy.name()}_{name}' for name in galaxy.pdescs()}
        for galaxy in loaded]
    scene = Scene(
        loaded, mappings, [galaxy.name() for galaxy in loaded], emitters,
        view, [DepthUnit((g,)) for g in range(len(loaded))], None, behind)
    depth = Depth(extent=120, subchannels=subchannels)
    plan = plan_scene(
        scene, depth, depth_axes(scene, depth, grid), driver, grid,
        np.dtype(np.float64), None if grid.spectral_axis is None else 20.0)
    return loaded, mappings, plan


def evaluate_galaxies(driver, planned, properties):
    """
    Return the model of a scene of galaxies planned by plan_galaxies (an
    image of one channel, or a spectral cube) at the given values of
    their parameters (the defaults of the others), and the transmission
    of its column (see ScenePlan.transmission; None if none).
    """
    loaded, mappings, plan = planned
    pdescs = {
        mapping[name]: pdesc for galaxy, mapping in zip(loaded, mappings)
        for name, pdesc in galaxy.pdescs().items()}
    params = gbkfit.params.ParamSpace.from_properties(pdescs, {
        key: value for key, value in properties.items()
        if key in pdescs}).evaluate()
    states = [
        galaxy.plan_stage(driver=driver).evaluate(
            {name: params[full] for name, full in mapping.items()})
        for galaxy, mapping in zip(loaded, mappings)]
    grid = plan._spatial
    nchannels = plan._spectral.size[0]
    data = driver.mem_alloc_d(
        (nchannels, grid.size[1], grid.size[0]), np.float64)
    driver.mem_fill(data, 0)
    plan.evaluate(params, SceneState(tuple(states), {}), data, None)
    transmission = plan.transmission()
    return driver.mem_copy_d2h(data), None if transmission is None \
        else driver.mem_copy_d2h(transmission)


# Galaxies of stars whose light is in a band, and of dust, face-on
STARS = dict(THIN_GAS, type='continuum_thin_disk', name='stars') | dict(
    vptraits=None, dptraits=None)
FACE_ON = dict(
    stars_xpos=0, stars_ypos=0, stars_posa=0, stars_incl=0, stars_rpt_a=1,
    stars_rpt_s=4, dust_xpos=0.5, dust_ypos=0, dust_posa=0, dust_incl=0,
    dust_rpt_a=0.5, dust_rpt_s=4, dust_rht_s=1)


def dust_of(law):
    """The configuration of dust of an extinction law (grey if None)."""
    return DUST | dict(law=law)


@pytest.mark.parametrize('law', [
    None, dict(type='table', wavelengths=[0.2, 1.0], ratios=[3.0, 1.0])])
def test_the_transmission_of_a_scene_dims_the_light_behind_it(driver, law):
    # An image of a galaxy of stars and dust at z = 0.5 in front of one
    # of stars at z = 1: the light of both is that of the one in front,
    # plus that of the one behind through the transmission of the column
    # of the one in front, alone with light from behind; that of a law
    # is that of grey dust at the ratio of the law at the band in the
    # rest frame of the dust, exp(-tau(lambda / (1 + z)))
    band = Band('r', '6166 Angstrom')
    view = View(False, ContinuumTracer(band))
    grid = make_grid((24, 24))
    front = dict(name='front', components=[STARS, dust_of(law)], redshift=0.5)
    back = dict(name='back', components=[STARS], redshift=1.0)
    properties = galaxy_properties('front', FACE_ON) | galaxy_properties(
        'back', FACE_ON | dict(stars_rpt_a=2, stars_xpos=-1))

    def model(galaxies, emitters, behind=False, galaxy_law=law):
        galaxies = [
            g | dict(components=[STARS, dust_of(galaxy_law)])
            if g['name'] == 'front' else g for g in galaxies]
        return evaluate_galaxies(driver, plan_galaxies(
            driver, galaxies, emitters, view, grid, behind), properties)
    both, none = model([front, back], [(0,), (0,)])
    light, transmission = model([front], [(0,)], behind=True)
    behind, _ = model([back], [(0,)])
    assert none is None and transmission.shape == (1, 24, 24)
    assert transmission.min() < 0.8
    assert_same_model(both, light + transmission * behind)
    _, grey = model([front], [(0,)], behind=True, galaxy_law=None)
    wavelength = band.wavelength().to_value('um') / 1.5
    ratio = 1.0 if law is None else 3 - 2.5 * (wavelength - 0.2)
    np.testing.assert_allclose(
        np.log(transmission), ratio * np.log(grey), rtol=1e-9)


def test_the_transmission_of_a_cube_is_at_each_channel(driver):
    # The dust of a law at z = 0.3 dims the light from behind at each
    # channel at its wavelength in the rest frame of the dust: lambda /
    # 1.3 (a cube of optical velocities about the observed halpha of a
    # galaxy at z = 0.3, in vacuum)
    rest = 6564.61e-4 * 1.3
    grid = make_grid(
        (24, 24, 31), step=(1, 1, 10), spectral_axis=2,
        rest=f'{rest} um', medium='vacuum', convention='optical')
    law = dict(type='table', wavelengths=[0.6560, 0.6570], ratios=[3.0, 0.5])
    gas = GAS | dict(lines=['halpha'])
    properties = galaxy_properties('front', PROPERTIES | FACE_ON)

    def transmission(dust_law):
        galaxies = [dict(
            name='front', components=[gas, dust_of(dust_law)],
            redshift=0.3)]
        return evaluate_galaxies(driver, plan_galaxies(
            driver, galaxies, [(0,)], View(True, LinesTracer()), grid, True),
            properties)[1]
    grey = transmission(None)
    dimmed = transmission(law)
    velocities = (np.arange(31) - 15) * 10.0
    wavelengths = rest * (1 + velocities / 299792.458) / 1.3
    ratios = np.interp(wavelengths, [0.6560, 0.6570], [3.0, 0.5])
    assert grey.shape == (31, 24, 24) and grey.min() < 0.8
    np.testing.assert_allclose(
        np.log(dimmed), ratios[:, None, None] * np.log(grey), rtol=1e-9)
    assert ratios.max() - ratios.min() > 0.1


def test_the_transmission_of_line_opacity_is_at_each_subchannel(driver):
    # Gas with line opacity in front of thin gas behind it: the light of
    # both, marched at 4 sub-channels, is that of the gas in front plus
    # the mean over the sub-channels of each channel of its transmission
    # (at each sub-channel) times the light behind on channels 4 times
    # narrower
    gas = line_opacity(GAS, dict(type='uniform'))
    front = dict(name='front', components=[gas])
    back = dict(name='back', components=[THIN_GAS])
    properties = galaxy_properties('front', PROPERTIES | dict(
        gas_incl=0, gas_dpt_a=4, gas_op_a=0)) | galaxy_properties(
        'back', PROPERTIES | dict(gas_posa=120, gas_dpt_a=8))

    def model(galaxies, nchannels, step, behind=False, subchannels=1):
        grid = make_grid(
            (24, 24, nchannels), step=(1, 1, step), spectral_axis=2,
            convention='relativistic')
        return evaluate_galaxies(driver, plan_galaxies(
            driver, galaxies, [(0,)] * len(galaxies),
            View(True, LinesTracer()), grid, behind, subchannels),
            properties)
    thin, _ = model([front], 31, 10, subchannels=4)
    properties |= dict(front_gas_op_a=3 / thin.max())
    both, _ = model([front, back], 31, 10, subchannels=4)
    light, transmission = model([front], 31, 10, True, subchannels=4)
    behind, _ = model([back], 31 * 4, 2.5)
    assert transmission.shape == (31 * 4, 24, 24)
    assert transmission.min() < 0.5
    passed = (transmission * behind).reshape((31, 4, 24, 24)).mean(axis=1)
    assert_same_model(both, light + passed)


@pytest.mark.parametrize('components, behind, evaluation', [
    ([STARS], True, 'plane'),
    ([STARS, DUST], False, 'depth'),
    ([STARS, DUST], True, 'transfer')])
def test_light_from_behind_needs_the_column_of_the_opacity(
        components, behind, evaluation):
    # A scene without opacity lets the light from behind through whole;
    # one with opacity is marched by radiative transfer, for its whole
    # column
    galaxy = galaxy_parser.load(dict(components=components))
    scene = Scene(
        [galaxy], [{}], ['galaxy'], [(0,)],
        View(False, ContinuumTracer()), behind=behind)
    assert scene.evaluation().value == evaluation
    assert scene.behind() is behind and not scene.line_opacity()


def test_a_scene_without_light_from_behind_has_no_transmission(driver):
    galaxies = [dict(name='front', components=[STARS, DUST])]
    for behind in (False, True):
        _, transmission = evaluate_galaxies(driver, plan_galaxies(
            driver, galaxies, [(0,)], View(False, ContinuumTracer()),
            make_grid((24, 24)), behind), galaxy_properties('front', FACE_ON))
        assert (transmission is None) is not behind


def test_light_from_behind_needs_a_known_wavelength():
    # Dust of a law dims the light from behind at its wavelength: an
    # image needs its band
    galaxy = galaxy_parser.load(dict(components=[
        STARS, dust_of(dict(type='ccm'))], redshift=0.5))
    scene = Scene(
        [galaxy], [{}], ['galaxy'], [()], View(False, ContinuumTracer()),
        behind=True)
    with pytest.raises(ValueError, match="an image needs its band"):
        TransferScenePlan.check(scene)
