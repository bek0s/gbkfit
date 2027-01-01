"""
Tests for the height traits: of velocity and dispersion (e.g. lags), and
of density (the Moffat profile, and zmax, the height above the midplane
that holds the density); for the vertical distortion that lifts the
midplane; and for the radial range selection trait (e.g. truncations).
"""

import copy
import logging

import numpy as np
import pytest

import gbkfit.params
from gbkfit.config import ConfigError
from gbkfit.model import Extras, component_parser, galaxy_parser
from support.models import evaluate_model, group_plan


DISK = dict(
    type='line_thick_disk',
    rnodes=list(range(0, 14)),
    rptraits=dict(type='gauss'),
    rhtraits=dict(type='sech2', zmax=8),
    vptraits=dict(type='arctan', direction='tan'),
    dptraits=dict(type='uniform'))
# The disk, thin
THIN_DISK = {key: value for key, value in DISK.items() if key != 'rhtraits'} \
    | dict(type='line_thin_disk')

PROPERTIES = dict(
    vsys=0, xpos=0.3, ypos=-0.6, posa=50, incl=75,
    rpt_a=1, rpt_s=4, rht_s=1, vpt_rt=2, vpt_vt=150, dpt_a=20)

SCUBE = dict(
    type='pixel_spectra', size=[32, 41], step=[1, 1],
    spectral=dict(size=51, step=20, convention='relativistic'))


def observe(driver, component, dtype=None):
    """
    A spectral cube of a galaxy of the component, on a grid (of the
    given floating type; float32 by default).
    """
    observation = copy.deepcopy(SCUBE)
    if dtype is not None:
        observation |= dict(dtype=dtype, fft_dtype=dtype)
    return group_plan([dict(
        driver=dict(type=driver.type()), observation=observation,
        galaxy=dict(components=[component]))])


def evaluate(driver, component, properties):
    return evaluate_model(
        driver, dict(components=[component]), SCUBE, properties)['spectra']


def with_density(**traits):
    """The disk with the given density traits instead of its own."""
    return DISK | dict(traits)


def with_kinematics(**traits):
    """The disk with the given kinematics traits instead of its own."""
    return DISK | dict(traits)


def with_second(key, polar, height, polar_values, height_values):
    """
    The disk with a second velocity or dispersion trait (key 'v' or 'd')
    and its height trait, and the properties of the parameters (those of
    the second traits are prefixed vpt1_ and vht1_, or dpt1_ and dht1_).
    """
    first = DISK[f'{key}ptraits']
    component = with_kinematics(**{
        f'{key}ptraits': [first, polar],
        f'{key}htraits': [dict(type='one'), height]})
    return component, PROPERTIES | polar_values | height_values


@pytest.mark.parametrize('key, polar, values', [
    ('v', dict(type='uniform', direction='tan'), dict(vpt2_vt=-30)),
    ('d', dict(type='uniform'), dict(dpt2_a=15))])
def test_linear_height_trait_above_the_disk_changes_nothing(
        driver, key, polar, values):
    # A lag (or a dispersion gradient) that starts above the disk (its
    # sech2 profile is truncated at zmax) changes nothing
    plain = evaluate(driver, DISK, PROPERTIES)
    component, properties = with_second(
        key, polar, dict(type='linear'), values, {f'{key}ht2_z0': 1e6})
    np.testing.assert_allclose(
        evaluate(driver, component, properties), plain, rtol=1e-5,
        atol=1e-7 * plain.max())


@pytest.mark.parametrize('key, polar, values', [
    ('v', dict(type='uniform', direction='tan'), dict(vpt2_vt=-30)),
    ('d', dict(type='uniform'), dict(dpt2_a=15))])
def test_linear_height_trait_changes_the_model(driver, key, polar, values):
    # A lag from the mid-plane changes the model, and is equal to the
    # same lag from a height of 0 given node-wise
    plain = evaluate(driver, DISK, PROPERTIES)
    component, properties = with_second(
        key, polar, dict(type='linear'), values, {f'{key}ht2_z0': 0})
    lagged = evaluate(driver, component, properties)
    assert np.abs(lagged - plain).max() > 1e-3 * plain.max()
    component, properties = with_second(
        key, polar, dict(type='linear', nodewise=True), values,
        {f'{key}ht2_z0': [0] * len(DISK['rnodes'])})
    np.testing.assert_allclose(
        evaluate(driver, component, properties), lagged, rtol=1e-5,
        atol=1e-7 * plain.max())
    # A flux-conserving change: the total flux is the same
    np.testing.assert_allclose(lagged.sum(), plain.sum(), rtol=1e-4)


@pytest.mark.parametrize('trait', ['exponential', 'gauss'])
def test_falling_height_traits_of_a_large_scale_are_one(driver, trait):
    plain = evaluate(driver, DISK, PROPERTIES)
    component = with_kinematics(vhtraits=dict(type=trait))
    properties = PROPERTIES | dict(vht_s=1e8)
    np.testing.assert_allclose(
        evaluate(driver, component, properties), plain, rtol=1e-5,
        atol=1e-7 * plain.max())


@pytest.mark.parametrize('zmax', [30, 2], ids=['wide', 'truncated'])
def test_moffat_height_of_shape_1_is_lorentz(driver, zmax):
    # (1 + (z / s)^2)^-1 is the Lorentz profile: the same pdf, and the
    # same cdf, which normalises the profile truncated at zmax
    lorentz = evaluate(
        driver, with_density(rhtraits=dict(type='lorentz', zmax=zmax)),
        PROPERTIES)
    moffat = evaluate(
        driver, with_density(rhtraits=dict(type='moffat', zmax=zmax)),
        PROPERTIES | dict(rht_b=1))
    np.testing.assert_allclose(
        moffat, lorentz, rtol=1e-5, atol=1e-6 * lorentz.max())


def test_radial_range_truncates_the_disk(driver):
    plain = evaluate(driver, DISK, PROPERTIES)
    component = DISK | dict(sptraits=dict(type='rrange'))
    # A range that covers the disk changes nothing
    covering = evaluate(
        driver, component, PROPERTIES | dict(spt_rmin=0, spt_rmax=1e6))
    np.testing.assert_allclose(
        covering, plain, rtol=1e-5, atol=1e-7 * plain.max())
    # An inner hole and an outer edge remove light
    ring = evaluate(
        driver, component, PROPERTIES | dict(spt_rmin=2, spt_rmax=6))
    assert 0.2 * plain.sum() < ring.sum() < 0.9 * plain.sum()
    inner = evaluate(
        driver, component, PROPERTIES | dict(spt_rmin=0, spt_rmax=2))
    outer = evaluate(
        driver, component, PROPERTIES | dict(spt_rmin=6, spt_rmax=1e6))
    np.testing.assert_allclose(
        inner + ring + outer, plain, rtol=1e-5, atol=1e-7 * plain.max())


def test_selections_keep_what_every_trait_selects(driver):
    # A ring and the receding half of the disk select the half of the
    # ring: half the light of the ring of a symmetric disk
    component = DISK | dict(sptraits=[
        dict(type='rrange'), dict(type='azrange')])
    ring = dict(spt_rmin=2, spt_rmax=6)
    half = dict(spt2_p=0, spt2_s=180)
    half_ring = evaluate(driver, component, PROPERTIES | ring | half)
    whole_ring = evaluate(
        driver, component, PROPERTIES | ring | dict(spt2_p=0, spt2_s=360))
    assert half_ring.sum() == pytest.approx(0.5 * whole_ring.sum(), rel=0.05)


def face_on_heights(data):
    """
    The heights of the light of the voxels of the extra output of the
    face-on disk (of DISK and PROPERTIES), and which of them are within
    zmax of its plane. A voxel takes the traits of the disk at the mean
    height of the light over its depth: of the sech2 density, truncated
    at zmax.
    """
    coords = data.coords
    nz = data.data.shape[0]
    z = coords.rval[2] + (np.arange(nz) - coords.rpix[2]) * coords.step[2]
    zmax = DISK['rhtraits']['zmax']
    lo = np.clip(z - coords.step[2] / 2, -zmax, zmax)
    hi = np.clip(z + coords.step[2] / 2, -zmax, zmax)
    # The integrals of sech2(z / s) and of z sech2(z / s)
    s = PROPERTIES['rht_s']

    def mass(z):
        return s * np.tanh(z / s)

    def moment(z):
        return s * z * np.tanh(z / s) - s ** 2 * np.log(np.cosh(z / s))

    heights = (moment(hi) - moment(lo)) / (mass(hi) - mass(lo))
    return heights, np.abs(z) < zmax


@pytest.mark.parametrize('height, values, factor', [
    (dict(type='linear'), dict(dht2_z0=1),
     lambda z: np.maximum(0, np.abs(z) - 1)),
    (dict(type='exponential'), dict(dht2_s=2),
     lambda z: np.exp(-np.abs(z) / 2)),
    (dict(type='gauss'), dict(dht2_s=2),
     lambda z: np.exp(-0.5 * (z / 2) ** 2))])
def test_height_traits_at_each_height(driver, height, values, factor):
    # A face-on thick disk, whose voxels are at the heights of their
    # light: its dispersion is 20, plus 5 times the factor of the height
    # trait (the velocity height traits have the same factors)
    component, properties = with_second(
        'd', dict(type='uniform'), height, dict(dpt2_a=5), values)
    plan = observe(driver, component)
    params = gbkfit.params.ParamSpace.from_properties(
        plan.group().pdescs(), properties | dict(incl=0))
    extra = Extras()
    plan.model_h(params.evaluate(), extra)
    ddata = extra.get('ddata', component='component0')
    z, within = face_on_heights(ddata)
    # The spaxel nearest the centre of the disk, at pixel (15.8, 19.4),
    # where it has density: within zmax of its plane
    centre = ddata.data[:, 19, 16]
    np.testing.assert_allclose(
        centre[within], 20 + 5 * factor(z[within]), rtol=1e-5)


def observe_depth(driver, component, depth):
    """
    A spectral cube of a galaxy of the component, on a grid of the given
    depth axis (the options of Depth).
    """
    return group_plan([dict(
        driver=dict(type=driver.type()), observation=copy.deepcopy(SCUBE),
        depth=depth,
        galaxy=dict(components=[component]))])


def evaluate_with(plan, properties, out_extra=None):
    """The spectral cube of a plan of a group of one observation."""
    params = gbkfit.params.ParamSpace.from_properties(
        plan.group().pdescs(), properties)
    return plan.model_h(
        params.evaluate(), out_extra)[0]['spectra'].data


def flux(plan, properties, out_extra=None):
    """
    The total of the spectral cube of a plan of a group of one
    observation.
    """
    return evaluate_with(plan, properties, out_extra).sum()


CONE = {key: value for key, value in DISK.items() if key != 'vptraits'} \
    | dict(type='line_cone', vptraits=dict(type='uniform', direction='out'))
CLOUDS = DISK | dict(clouds=dict(type='fixed_count', nclouds=200_000))
WARP = DISK | dict(tilted=True)
BULGE = dict(
    type='line_spheroid', rmax=3, rnodes=[0, 1, 2, 3],
    profile=dict(type='sersic'), vptraits=dict(type='uniform', direction='tan'),
    dptraits=dict(type='uniform'))
DUST = {
    key: value for key, value in DISK.items()
    if key not in ('vptraits', 'dptraits')} | dict(type='dust_thick_disk')
SHARP = dict(ie=1, re=2, n=4, vpt_v=50)
OF_A_SMALL_FIELD = dict(
    disk=([DISK], {}),
    warp=([WARP], dict(incl=np.linspace(68, 75, 14))),
    clouds=([CLOUDS], {}),
    cone=([CONE], dict(wall=40, vpt_vo=50, incl=35)),
    dust=([DISK, DUST], {}),
    bulge=([BULGE, DUST], SHARP),
    gas=([DISK | dict(
        self_absorption=dict(coefficients=dict(type='uniform')))],
        dict(op_a=5)))


def of_components(components, values):
    """
    The components, named, and the values of their parameters: those
    given, or else PROPERTIES.
    """
    components = [
        component | dict(name=f'c{i}')
        for i, component in enumerate(components)]
    values = PROPERTIES | dict(xpos=0, ypos=0, posa=0) | values
    names = galaxy_parser.load(dict(components=components)).pdescs()
    return components, {
        name: np.broadcast_to(values[name[3:]], pdesc.size())
        if pdesc.type() == 'vector' else values[name[3:]]
        for name, pdesc in names.items()}


@pytest.mark.parametrize(
    'components, values', OF_A_SMALL_FIELD.values(), ids=OF_A_SMALL_FIELD)
def test_a_small_field_sees_all_the_light_in_front_and_behind(
        driver, components, values):
    # The lines of sight of a field of 8 arcsec cross the disk, or a
    # wall of the cone, up to 15 arcsec in front of its centre and
    # behind it: twice as far as its diagonal. They see what voxels that
    # go that far do
    components, properties = of_components(components, values)

    def image(extent):
        plan = group_plan([dict(
            driver=dict(type=driver.type()),
            observation=SCUBE | dict(size=[8, 8]), depth=dict(extent=extent),
            galaxy=dict(components=components))])
        return evaluate_with(plan, properties).sum(axis=0)
    data, whole = image('galaxy'), image(80)
    assert data.sum() == pytest.approx(whole.sum(), rel=0.003)
    np.testing.assert_allclose(data, whole, atol=0.02 * whole.max())


@pytest.mark.parametrize('name', ['disk', 'dust', 'gas'])
def test_the_extra_outputs_are_of_the_voxels(driver, name):
    # Not of the planes beyond them: those of the depth axis without
    components, properties = of_components(*OF_A_SMALL_FIELD[name])

    def evaluated(depth):
        out_extra = Extras()
        plan = group_plan([dict(
            driver=dict(type=driver.type()),
            observation=SCUBE | dict(size=[8, 8]), depth=depth,
            galaxy=dict(components=components))])
        return evaluate_with(plan, properties, out_extra), out_extra
    cube, extra = evaluated({})
    shorter, expected = evaluated(dict(extent='diagonal'))
    assert shorter.sum() < 0.95 * cube.sum()
    for key in ('bdata', 'vdata', 'ddata', 'vxdata'):
        data, without = (
            x.get(key, component='c0') for x in (extra, expected))
        assert data.coords == without.coords
        scale = np.nanmax(np.abs(without.data))
        np.testing.assert_allclose(
            data.data, without.data, atol=1e-5 * scale)


def test_a_depth_axis_shorter_than_the_diagonal_warns(driver, caplog):
    # A disk does not end at its last ring: the default depth axis is at
    # least the diagonal of the grid (the longest line across the field,
    # 52 arcsec here). A shorter one loses some of the light of a fat
    # disk at an inclination of 45 degrees, and a warning says so
    properties = PROPERTIES | dict(incl=45, rht_s=3, rpt_s=8)
    caplog.set_level(logging.WARNING)
    default = flux(observe_depth(driver, DISK, {}), properties)
    assert 'shorter than the galaxies need' not in caplog.text
    shorter = flux(observe_depth(driver, DISK, dict(extent=25)), properties)
    assert shorter < (1 - 1e-4) * default
    assert 'shorter than the galaxies need' in caplog.text


@pytest.mark.parametrize('scale, warns', [(1, False), (4, True)])
def test_a_profile_wide_for_its_zmax_warns(driver, caplog, scale, warns):
    # zmax (8) cuts 2e-7 of a sech2 profile of scale height 1, and 3.6%
    # of one of 4 (said with extra outputs)
    caplog.set_level(logging.WARNING)
    flux(observe(driver, DISK), PROPERTIES | dict(rht_s=scale), Extras())
    assert ('the largest height cuts' in caplog.text) == warns


@pytest.mark.parametrize('zmax, warns', [(8, False), (2, True)])
def test_the_zmax_of_an_equilibrium_is_checked_at_its_heights(
        driver, caplog, zmax, warns):
    # The scale heights of a thickness in the equilibrium of its
    # rotation are those its galaxy computes (h = sigma / Omega: 0.42 to
    # 1.9 here, wide at the outer rings for a zmax of 2)
    disk = DISK | dict(rhtraits=dict(
        type='equilibrium', gravity='rotation', zmax=zmax))
    properties = {
        key: value for key, value in PROPERTIES.items() if key != 'rht_s'}
    caplog.set_level(logging.WARNING)
    flux(observe(driver, disk), properties, Extras())
    assert ('the largest height cuts' in caplog.text) == warns


@pytest.mark.parametrize('trait, values', [
    ('uniform', {}), ('exponential', {}), ('gauss', {}),
    ('ggauss', dict(rht_b=1.5)), ('lorentz', {}), ('moffat', dict(rht_b=2.5)),
    ('sech2', {})])
def test_the_cdf_of_each_density_height_trait(driver, trait, values):
    # The cdf (with which the share of the profile within zmax is
    # checked) is the integral of the profile the kernels evaluate,
    # which they renormalise within zmax (here 40)
    galaxy = galaxy_parser.load(dict(components=[
        with_density(rhtraits=dict(type=trait, zmax=40))]))
    disk = galaxy.components()[0].density_disk()
    plan = disk.plan(driver, 0, np.dtype(np.float32))
    z = np.linspace(-40, 40, 160001)
    params = PROPERTIES | dict(rht_s=1.5) | values
    pdf = plan.evaluate_height_traits(params, 'rht', 5.0, z)[0]
    integral = np.concatenate([[0], np.cumsum((pdf[1:] + pdf[:-1]) / 2)]) \
        * (z[1] - z[0])
    trait_ = disk.traits('rht')[0]
    cdf = trait_.cdf(z, disk.trait_values('rht', params)[0])
    expected = (cdf - cdf[0]) / (cdf[-1] - cdf[0])
    # The trapezoids are off by about 2e-4 at the steps of uniform
    np.testing.assert_allclose(integral, expected, atol=1e-3)


def mean_depth(bdata):
    """The mean depth of the light of the extra output of a disk."""
    coords = bdata.coords
    z = coords.rval[2] \
        + (np.arange(bdata.data.shape[0]) - coords.rpix[2]) * coords.step[2]
    light = bdata.data.sum(axis=(1, 2))
    return (z * light).sum() / light.sum()


@pytest.mark.parametrize('disk_type', ['smooth', 'clouds'])
def test_a_lifted_midplane_carries_its_light(driver, caplog, disk_type):
    # A face-on disk whose midplane a vertical distortion lifts by 12:
    # beyond the zmax of its density (8, above the midplane) but within
    # its own (20). The light moves with the midplane, and the depth
    # axis holds it: each column keeps its light (exactly for the
    # clouds; the smooth disk samples its profile at the centres of the
    # voxels). The clouds are evaluated in float64: they add to their
    # voxels with atomics, in an order that changes from run to run,
    # which in float32 moves a voxel of many clouds by about 1e-5
    # between two evaluations and hid the exactness this checks
    component = DISK | dict(
        type='line_thick_disk', zptraits=dict(type='nw_uniform', zmax=20))
    dtype = None
    if disk_type == 'clouds':
        component |= dict(clouds=dict(type='fixed_count', nclouds=100_000))
        dtype = 'float64'
    plan = observe(driver, component, dtype)
    properties = PROPERTIES | dict(incl=0)
    flat = flux(plan, properties | dict(zpt_a=[0] * 14))
    extra = Extras()
    lifted = flux(plan, properties | dict(zpt_a=[12] * 14), extra)
    np.testing.assert_allclose(lifted, flat, rtol=1e-5)
    bdata = extra.get('bdata', component='component0')
    assert mean_depth(bdata) == pytest.approx(12, abs=0.05)
    # zmax is the valid range of the amplitude: a lift of 30 is not a
    # valid value. The kernels limit the displacement to zmax all the
    # same (e.g. where an interpolation of the amplitude overshoots it):
    # given past the parameters, a lift of 30 stops at 20, and a warning
    # says so
    with pytest.raises(ConfigError, match="outside its valid range"):
        gbkfit.params.ParamSpace.from_properties(
            plan.group().pdescs(), properties | dict(zpt_a=[30] * 14))
    at_zmax = evaluate_with(plan, properties | dict(zpt_a=[20] * 14))
    values = gbkfit.params.ParamSpace.from_properties(
        plan.group().pdescs(), properties | dict(zpt_a=[20] * 14)).evaluate()
    caplog.set_level(logging.WARNING)
    limited = plan.model_h(
        values | dict(zpt_a=np.full(14, 30.0)), Extras())[0]['spectra'].data
    assert 'zmax shapes the disk' in caplog.text
    np.testing.assert_allclose(
        limited, at_zmax, rtol=1e-5, atol=1e-7 * at_zmax.max())


def test_outward_speeds_of_a_thin_disk_are_radial(driver):
    # In its plane, the radius of the sphere is that of the disk
    thin = THIN_DISK
    properties = {
        key: value for key, value in PROPERTIES.items()
        if key not in ('rht_s', 'vpt_rt', 'vpt_vt')}

    def cube(direction, speed):
        disk = thin | dict(
            vptraits=dict(type='uniform', direction=direction))
        return evaluate(driver, disk, properties | {speed: 40})
    # To rounding: r / sqrt(r^2) is not 1 in floats
    np.testing.assert_allclose(
        cube('out', 'vpt_vo'), cube('rad', 'vpt_vr'), rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize('direction, name, along_the_axis', [
    # Along the radius of the sphere
    ('out', 'vpt_vo', lambda R, z: z / np.hypot(R, z)),
    # Away from the midplane (TiRiFiC's VVER)
    ('away', 'vpt_va', lambda R, z: np.sign(z))])
def test_speeds_out_of_a_thick_disk_leave_both_faces(
        driver, direction, name, along_the_axis):
    # Face-on, the part of the speed along the axis is seen: away from
    # the viewer above the plane, towards them below it
    disk = with_kinematics(vptraits=dict(type='uniform', direction=direction))
    properties = {
        key: value for key, value in PROPERTIES.items()
        if key not in ('vpt_rt', 'vpt_vt')} | {name: 40, 'incl': 0}
    plan = observe(driver, disk)
    params = gbkfit.params.ParamSpace.from_properties(
        plan.group().pdescs(), properties)
    extra = Extras()
    plan.model_h(params.evaluate(), extra)
    vdata = extra.get('vdata', component='component0')
    z, within = face_on_heights(vdata)
    # The spaxel (20, 19), 4.2 and 0.4 arcsec from the centre of the
    # disk, at the pixel (15.8, 19.4); within zmax of its plane
    R = np.hypot(20 - 15.8, 19 - 19.4)
    np.testing.assert_allclose(
        vdata.data[within, 19, 20], 40 * along_the_axis(R, z[within]),
        rtol=1e-5, atol=1e-4)


def test_speeds_away_from_the_plane_need_a_thick_disk():
    thin = THIN_DISK | dict(vptraits=dict(type='uniform', direction='away'))
    with pytest.raises(
            ValueError, match=r"a thin disk takes velocity traits along "
                              r"\['tan', 'rad', 'ver', 'out', 'los', "
                              r"'plane'\]; .* is along 'away'"):
        component_parser.load(thin)
