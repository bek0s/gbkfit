"""
Tests of the functions of galaxies (see GalaxyFunctions), which the
derived values of their parameters use: the circular velocity of their
mass, and the rotation and dispersion of their disks, at any radius.
"""

import copy

import numpy as np
import pytest

from gbkfit.config import ConfigError
from gbkfit.grid import SpectralAxis
from gbkfit.model import Extras, galaxy_parser


# The gravitational constant (kpc (km/s)^2 / Msun)
G = 4.30091727e-6

# The length of an arcsec (kpc) at 10 Mpc
KPC_PER_ARCSEC = 1e4 * np.pi / 648000

# The vertical equilibrium of a disk in the gravity of its galaxy
EQUILIBRIUM = dict(gravity='galaxy')

# A thick gas disk in the mass of a black hole and a halo: its rotation
# in that gravity, with jeans pressure support, and its dispersion with
# that of its equilibrium in that gravity
GAS = dict(
    type='line_thick_disk', name='gas', loose=False, tilted=False,
    rnodes=list(range(0, 21, 2)), rstep=0.5,
    rptraits=dict(type='exponential'),
    rhtraits=dict(type='gauss', zmax=10),
    vptraits=dict(type='mass'),
    dptraits=[dict(type='uniform')], equilibrium=EQUILIBRIUM,
    pressure_support=dict(type='jeans'))
MASS = [
    dict(type='point', name='bh'),
    dict(type='halo', name='halo', profile=dict(type='nfw'))]
PARAMS = dict(
    gas_xpos=0, gas_ypos=0, gas_posa=30, gas_incl=60, gas_vsys=0,
    gas_rpt_a=1, gas_rpt_s=4, gas_rht_s=0.5, gas_dpt_a=10, distance=10,
    mass_bh_log_m=10, mass_halo_log_m=12, mass_halo_c=8)

# A disk without mass: its rotation of arctan traits
DISK = dict(
    type='line_thin_disk', loose=False, tilted=False,
    rnodes=list(range(0, 21, 2)),
    rptraits=dict(type='exponential'),
    vptraits=dict(type='arctan', direction='tan'),
    dptraits=dict(type='uniform'))
DISK_PARAMS = dict(
    xpos=0, ypos=0, posa=30, incl=60, vsys=0, rpt_a=1, rpt_s=4, vpt_rt=3,
    vpt_vt=200, dpt_a=20)


def gas_galaxy(**info):
    """The galaxy of the gas disk in its mass."""
    return galaxy_parser.load(dict(
        components=[copy.deepcopy(GAS)], mass=copy.deepcopy(MASS),
        distance=dict(type='parameter')) | info)


def test_circular_velocity_of_the_mass():
    galaxy = gas_galaxy()
    functions = galaxy.plan_functions()
    assert functions.names() == (
        'vcirc', 'vnewton', 'vcirc_bh', 'vcirc_halo', 'mass', 'mass_bh',
        'mass_halo', 'slope', 'slope_bh', 'slope_halo', 'm200c_halo',
        'r200c_halo', 'v200c_halo', 'c200c_halo', 'rhos_halo', 'rs_halo',
        'kpc_per_arcsec', 'redshift_at', 'rotation_gas', 'speed_gas',
        'dispersion_gas', 'density_gas', 'orientation_gas', 'flux',
        'flux_gas')
    bound = functions.bind(PARAMS)
    R = np.array([0.5, 2.0, 8.0])
    np.testing.assert_allclose(
        bound['vcirc_bh'](R), np.sqrt(G * 1e10 / R), rtol=1e-9)
    np.testing.assert_allclose(
        bound['vcirc'](R) ** 2,
        bound['vcirc_bh'](R) ** 2 + bound['vcirc_halo'](R) ** 2, rtol=1e-12)
    assert bound['kpc_per_arcsec'] == pytest.approx(KPC_PER_ARCSEC, rel=1e-9)
    # The enclosed masses, in total and of each component
    np.testing.assert_allclose(bound['mass_bh'](R), 1e10)
    np.testing.assert_allclose(
        bound['mass'](R), bound['mass_bh'](R) + bound['mass_halo'](R),
        rtol=1e-12)
    # A number gives an array of no dimensions
    assert bound['vcirc'](2.0).shape == ()
    # The same as the rotation table of the gravity
    extra = Extras()
    galaxy.plan_stage().evaluate(PARAMS, extra)
    table = extra.get('vpt_vt_rotation', component='gas')
    np.testing.assert_array_equal(bound['vnewton'](R), bound['vcirc'](R))
    for name in ('vcirc', 'vnewton', 'vcirc_bh', 'vcirc_halo'):
        np.testing.assert_allclose(
            bound[name](table['radius_kpc'].value), table[name].value,
            rtol=1e-12)


def halo_scales(profile, params, **options):
    """
    The scales of a halo of the profile and of the values of its
    parameters, about the black hole of the galaxy of the gas disk, by
    their names without that of the halo; and its functions.
    """
    halo = dict(type='halo', name='halo', profile=profile) | options
    values = {k: v for k, v in PARAMS.items()
              if not k.startswith('mass_halo')}
    values |= {f'mass_halo_{k}': v for k, v in params.items()}
    functions = gas_galaxy(mass=[MASS[0], halo]).plan_functions()
    bound = functions.bind(values)
    return {
        name.removesuffix('_halo'): bound[name]
        for name in functions.halo_scales()['halo']}, bound


@pytest.mark.parametrize('kind, shape', [
    ('nfw', {}), ('burkert', {}), ('einasto', dict(alpha=0.2)),
    ('core_nfw', dict(rc=3, n=0.7)), ('truncated_nfw', dict(rt=60))])
def test_scales_of_a_halo_in_every_parameterisation(kind, shape):
    # A halo of a mass and a concentration, given by its other scales,
    # is the same: also one whose core or truncation is not part of its
    # mass
    def scales(parameterisation, **params):
        return halo_scales(
            dict(type=kind, parameterisation=parameterisation),
            params | shape)[0]
    given = scales('mass_concentration', log_m=12, c=8)
    assert list(given) == ['m200c', 'r200c', 'v200c', 'c200c', 'rhos', 'rs']
    assert given['m200c'] == pytest.approx(1e12, rel=1e-10)
    assert given['c200c'] == pytest.approx(8, rel=1e-10)
    assert given['r200c'] == pytest.approx(8 * given['rs'], rel=1e-10)
    assert given['v200c'] == pytest.approx(
        np.sqrt(G * 1e12 / given['r200c']), rel=1e-7)
    assert scales('velocity_concentration', v=given['v200c'], c=8) \
        == pytest.approx(given, rel=1e-9)
    assert scales(
        'density_radius', log_rho=np.log10(given['rhos']), rs=given['rs']
    ) == pytest.approx(given, rel=1e-9)


def test_scales_of_a_halo_of_an_overdensity_and_of_a_dark_fraction():
    # The mass within the radius of its overdensity
    profile = dict(type='nfw', parameterisation='density_radius')
    given = dict(log_rho=7, rs=12)
    scales, bound = halo_scales(profile, given, overdensity='500c')
    assert list(scales)[:4] == ['m500c', 'r500c', 'v500c', 'c500c']
    assert bound['mass_halo'](scales['r500c']) == pytest.approx(
        scales['m500c'], rel=1e-9)
    assert bound['vcirc_halo'](scales['r500c']) == pytest.approx(
        scales['v500c'], rel=1e-7)
    wider = halo_scales(profile, given, overdensity='200c')[0]
    assert wider['r200c'] > scales['r500c']
    # Of a dark fraction, those that it sets
    scales, bound = halo_scales(
        dict(type='nfw', parameterisation='dark_fraction_concentration'),
        dict(fdm=0.5, rfdm=10, c=8), baryons=['bh'])
    assert scales['c200c'] == pytest.approx(8, rel=1e-9)
    assert bound['mass_halo'](scales['r200c']) == pytest.approx(
        scales['m200c'], rel=1e-9)
    # A core below the overdensity has no mass of it
    scales, _ = halo_scales(
        dict(type='burkert', parameterisation='density_radius'),
        dict(log_rho=1, rs=12))
    assert np.isnan([scales[k] for k in ('m200c', 'r200c', 'c200c')]).all()
    assert scales['rhos'] == pytest.approx(10)


def test_density_slopes_of_the_mass():
    # Of a halo, the slope of its density: -1 - 2 x / (1 + x) of an NFW
    # halo (x = r / r_s); of a point mass, none (no density away from
    # it); of both, that of the halo (the point mass adds mass, not
    # density)
    mass = [MASS[0], dict(
        type='halo', name='halo',
        profile=dict(type='nfw', parameterisation='density_radius'))]
    params = {k: v for k, v in PARAMS.items()
              if not k.startswith('mass_halo')}
    params |= dict(mass_halo_log_rho=7, mass_halo_rs=12)
    bound = gas_galaxy(mass=copy.deepcopy(mass)).plan_functions().bind(params)
    r = np.array([0.5, 3.0, 12.0, 40.0])
    x = r / 12
    np.testing.assert_allclose(
        bound['slope_halo'](r), -1 - 2 * x / (1 + x), rtol=1e-5)
    assert np.isnan(bound['slope_bh'](r)).all()
    np.testing.assert_allclose(
        bound['slope'](r), bound['slope_halo'](r), rtol=1e-4)
    with pytest.raises(ValueError, match="finite and positive"):
        bound['slope'](0.0)


def test_rotation_and_dispersion_as_the_gravity_gives_them():
    # At the subnodes, the rotation of the disk is that of its rotation
    # table (with pressure support), and its dispersion is its
    # dispersion traits with that of its equilibrium in quadrature;
    # between them, both are interpolated linearly, as the disk is
    # evaluated (in a halo alone, at 100 Mpc: next to a black hole, the
    # pressure exceeds the gravity at a subnode, whose rotation is NaN)
    galaxy = gas_galaxy(mass=[copy.deepcopy(MASS[1])])
    params = PARAMS | dict(distance=100)
    bound = galaxy.plan_functions().bind(params)
    extra = Extras()
    galaxy.plan_stage().evaluate(params, extra)
    rotation = extra.get('vpt_vt_rotation', component='gas')
    radii = rotation['radius'].value
    assert np.all(np.isfinite(rotation['vrot']))
    assert np.any(rotation['pressure'].value != 0)
    np.testing.assert_allclose(
        bound['rotation_gas'](radii), rotation['vrot'].value, rtol=1e-12)
    middle = (radii[1:] + radii[:-1]) / 2
    np.testing.assert_allclose(
        bound['rotation_gas'](middle),
        (rotation['vrot'].value[1:] + rotation['vrot'].value[:-1]) / 2,
        rtol=1e-12)
    # The equilibrium at the subnodes, the first radii of the rotation
    sigma = extra.get('equilibrium', component='gas')['sigma'].value
    subrnodes, middle = radii[:len(sigma)], middle[:len(sigma) - 1]
    np.testing.assert_allclose(
        bound['dispersion_gas'](subrnodes), np.hypot(10, sigma), rtol=1e-12)
    np.testing.assert_allclose(
        bound['dispersion_gas'](middle),
        np.hypot(10, (sigma[1:] + sigma[:-1]) / 2), rtol=1e-12)


def test_pressure_support_of_the_velocity_ellipsoid():
    # The radial Jeans equation of the velocity ellipsoid: the pressure
    # of sigma_R, and sigma_R^2 - sigma_phi^2 (each with the dispersion
    # of the equilibrium in quadrature), at the subnodes; the same
    # dispersion along every direction is isotropic
    def with_dispersion(dptraits):
        gas = copy.deepcopy(GAS)
        gas['dptraits'] = dptraits
        return gas_galaxy(components=[gas], mass=[copy.deepcopy(MASS[1])])

    def rotation_table(galaxy, params):
        extra = Extras()
        galaxy.plan_stage().evaluate(params, extra)
        return extra.get('vpt_vt_rotation', component='gas'), extra

    directions = [
        dict(type='uniform', direction=direction)
        for direction in ('rad', 'tan', 'ver')]
    params = PARAMS | dict(distance=100, gas_dpt_a=30)
    isotropic, extra = rotation_table(
        with_dispersion([dict(type='uniform')]), params)
    expected = isotropic['pressure'].value
    same, _ = rotation_table(
        with_dispersion(directions),
        params | dict(gas_dpt2_a=30, gas_dpt3_a=30))
    np.testing.assert_array_equal(same['pressure'].value, expected)
    values = params | dict(gas_dpt2_a=20, gas_dpt3_a=10)
    ellipsoid, _ = rotation_table(with_dispersion(directions), values)
    np.testing.assert_allclose(
        ellipsoid['pressure'].value, expected + 30 ** 2 - 20 ** 2,
        rtol=1e-12)
    # Its dispersion along each direction (at the subnodes, where the
    # equilibrium is)
    sigma = extra.get('equilibrium', component='gas')['sigma'].value
    radii = isotropic['radius'].value[:len(sigma)]
    bound = with_dispersion(directions).plan_functions().bind(values)
    for direction, value in dict(rad=30, tan=20, ver=10).items():
        np.testing.assert_allclose(
            bound['dispersion_gas'](radii, direction),
            np.hypot(value, sigma), rtol=1e-12)
    with pytest.raises(ValueError, match='give its direction'):
        bound['dispersion_gas'](radii)


def test_functions_of_a_disk_without_mass():
    # Its functions are named after no component; its rotation is that
    # of its traits at any radius
    galaxy = galaxy_parser.load(dict(components=[copy.deepcopy(DISK)]))
    functions = galaxy.plan_functions()
    assert functions.names() == (
        'redshift_at', 'rotation', 'speed', 'dispersion', 'density',
        'orientation', 'flux')
    bound = functions.bind(DISK_PARAMS)
    R = np.array([[0.0, 1.3], [7.1, 20.0]])
    np.testing.assert_allclose(
        bound['rotation'](R), 200 * 2 / np.pi * np.arctan(R / 3),
        rtol=1e-12)
    np.testing.assert_allclose(bound['dispersion'](R), 20, rtol=1e-12)
    # Its speed along a direction: its rotation along the tangent, none
    # along others it has no traits along; its density, its exponential
    np.testing.assert_allclose(
        bound['speed'](R, 'tan'), bound['rotation'](R), rtol=1e-12)
    np.testing.assert_array_equal(bound['speed'](R, 'rad'), 0)
    np.testing.assert_allclose(
        bound['density'](R), np.exp(-R / 4), rtol=1e-12)
    # Its orientation, the same at every radius
    np.testing.assert_array_equal(bound['orientation'](R, 'posa'), 30)
    np.testing.assert_array_equal(bound['orientation'](R, 'incl'), 60)
    with pytest.raises(ValueError, match='which must be one of'):
        bound['orientation'](R, 'tilt')


def test_an_unknown_direction_is_refused():
    # A misspelt direction is an error, not a speed of 0
    for component, params in ((DISK, DISK_PARAMS), (CONE, CONE_PARAMS)):
        galaxy = galaxy_parser.load(
            dict(components=[copy.deepcopy(component)]))
        bound = galaxy.plan_functions().bind(params)
        with pytest.raises(ValueError, match="direction must be one of"):
            bound['speed'](1.0, 'radial')
        with pytest.raises(ValueError, match="direction must be one of"):
            bound['dispersion'](1.0, 'radial')


def test_a_point_is_kept_where_every_selection_trait_keeps_it():
    # As the kernels keep it: two wedges keep their overlap alone
    def density(sptraits, **values):
        disk = copy.deepcopy(DISK) | dict(
            rptraits=dict(type='uniform'), sptraits=sptraits)
        galaxy = galaxy_parser.load(dict(components=[disk]))
        params = dict(DISK_PARAMS, **values)
        del params['rpt_s']
        return galaxy.plan_functions().bind(params)['density'](R)
    R = np.array([3.0, 7.0])
    wedge = dict(type='azrange')
    np.testing.assert_allclose(
        density([wedge], spt_p=45, spt_s=90), 0.25, rtol=1e-12)
    np.testing.assert_allclose(
        density([wedge, wedge], spt_p=45, spt_s=90, spt2_p=90, spt2_s=90),
        0.125, rtol=1e-12)
    np.testing.assert_array_equal(
        density([wedge, wedge], spt_p=45, spt_s=90, spt2_p=225, spt2_s=90),
        0)


def test_a_disk_of_the_dispersion_of_its_equilibrium_alone():
    # Without dispersion traits, as with one of none: the dispersion of
    # its vertical equilibrium, along the vertical alone, and its
    # pressure support
    def galaxy(dptraits):
        gas = copy.deepcopy(GAS) | dict(
            equilibrium=dict(gravity='galaxy', direction='ver'))
        if dptraits is None:
            del gas['dptraits']
        else:
            gas['dptraits'] = dptraits
        return gas_galaxy(components=[gas])
    params = PARAMS | dict(gas_dpt_a=0)
    alone = galaxy(None).plan_functions().bind(params)
    zero = galaxy([dict(type='uniform')]).plan_functions().bind(params)
    R = np.array([1.0, 4.0, 9.5])
    assert np.all(alone['dispersion_gas'](R, 'ver') > 0)
    for direction in ('rad', 'tan', 'ver'):
        np.testing.assert_array_equal(
            alone['dispersion_gas'](R, direction),
            zero['dispersion_gas'](R, direction))
    np.testing.assert_array_equal(alone['dispersion_gas'](R, 'rad'), 0)
    np.testing.assert_array_equal(
        alone['rotation_gas'](R), zero['rotation_gas'](R))


def test_the_orientation_of_a_tilted_disk_is_as_it_is_evaluated():
    # Its angles at its nodes, interpolated to its subnodes and linearly
    # between them; beyond them, their last values
    disk = copy.deepcopy(DISK) | dict(tilted=True, rstep=0.5)
    galaxy = galaxy_parser.load(dict(components=[disk]))
    rnodes = np.arange(0, 21, 2.0)
    posa, incl = 30 + rnodes ** 1.5, 60 - rnodes
    bound = galaxy.plan_functions().bind(
        DISK_PARAMS | dict(posa=posa, incl=incl))
    subrnodes = np.array(galaxy.components()[0].density_disk().subrnodes())
    R = np.array([0.0, 3.3, 9.0, 19.7, 25.0])
    for which, values in (('posa', posa), ('incl', incl)):
        np.testing.assert_allclose(
            bound['orientation'](R, which),
            np.interp(R, subrnodes, np.interp(subrnodes, rnodes, values)),
            rtol=1e-12)


# A cone of an outflow: its traits along the distance from its apex
CONE = dict(
    type='line_cone', rnodes=list(range(0, 21, 2)),
    rptraits=dict(type='exponential'), rhtraits=dict(type='gauss', zmax=4),
    vptraits=dict(type='uniform', direction='out'),
    dptraits=dict(type='uniform'))
CONE_PARAMS = dict(
    xpos=0, ypos=0, posa=30, incl=60, wall=35, vsys=0, rpt_a=1, rpt_s=4,
    rht_s=1, vpt_vo=150, dpt_a=12)


def test_functions_of_a_cone():
    # Those of its traits, at the mid-surface of its walls
    galaxy = galaxy_parser.load(dict(components=[copy.deepcopy(CONE)]))
    functions = galaxy.plan_functions()
    assert functions.names() == (
        'redshift_at', 'rotation', 'speed', 'dispersion', 'density',
        'orientation')
    bound = functions.bind(CONE_PARAMS)
    R = np.array([0.5, 3.0, 11.0, 24.0])
    np.testing.assert_allclose(bound['speed'](R, 'out'), 150, rtol=1e-12)
    np.testing.assert_array_equal(bound['rotation'](R), 0)
    np.testing.assert_allclose(bound['dispersion'](R), 12, rtol=1e-12)
    np.testing.assert_allclose(
        bound['density'](R), np.exp(-R / 4), rtol=1e-12)
    np.testing.assert_array_equal(bound['orientation'](R, 'incl'), 60)


# A spheroid of starlight, of the Sersic profile
SPHEROID = dict(
    type='continuum_spheroid', rmax=30, profile=dict(type='sersic'))
SPHEROID_PARAMS = dict(xpos=0, ypos=0, ie=2.5, re=4, n=2)


def test_functions_of_a_spheroid_of_traits():
    # Its density seen face-on (its surface brightness at its effective
    # radius, ie), and those of its traits at its midplane
    spheroid = copy.deepcopy(SPHEROID) | dict(
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'))
    galaxy = galaxy_parser.load(dict(components=[spheroid]))
    functions = galaxy.plan_functions()
    assert functions.names() == (
        'redshift_at', 'rotation', 'speed', 'dispersion', 'density',
        'orientation', 'flux')
    bound = functions.bind(SPHEROID_PARAMS | dict(
        posa=30, incl=60, vsys=0, vpt_rt=3, vpt_vt=200, dpt_a=20))
    R = np.array([0.0, 1.3, 7.1, 20.0])
    np.testing.assert_allclose(
        bound['rotation'](R), 200 * 2 / np.pi * np.arctan(R / 3),
        rtol=1e-12)
    np.testing.assert_allclose(bound['dispersion'](R), 20, rtol=1e-12)
    np.testing.assert_allclose(bound['density'](4.0), 2.5, rtol=1e-9)
    assert np.all(np.diff(bound['density'](R)) < 0)
    # Its motion within its rmax, where it has stars
    assert galaxy.function_radius_range('rotation') == (0.0, 30)
    assert galaxy.function_radius_range('density') == (0.0, np.inf)
    assert np.isnan(bound['rotation'](31.0))
    # The names of the functions of its component, by family
    assert galaxy.component_function(0, 'rotation') == 'rotation'
    # Without kinematics, its density alone
    galaxy = galaxy_parser.load(dict(components=[copy.deepcopy(SPHEROID)]))
    functions = galaxy.plan_functions()
    assert functions.names() == ('redshift_at', 'density', 'flux')
    assert galaxy.component_function(0, 'rotation') is None
    assert galaxy.component_function(0, 'density') == 'density'
    np.testing.assert_allclose(
        functions.bind(SPHEROID_PARAMS)['density'](4.0), 2.5, rtol=1e-9)


def test_functions_of_a_spheroid_of_jeans_kinematics():
    # Those of its Jeans tables at its midplane: it rotates, as kappa
    # says, and has no other speed; its dispersion is along a direction
    # (sigma_R = sigma_z where beta_z = 0)
    bulge = copy.deepcopy(SPHEROID) | dict(
        type='continuum_jeans_spheroid', name='bulge',
        shape=dict(type='flattened'),
        alignment='cylindrical')
    galaxy = galaxy_parser.load(dict(
        components=[bulge],
        mass=[dict(type='traced_spheroid', name='bulge', component='bulge')],
        distance=dict(type='parameter')))
    assert galaxy.moved_by_mass() == (0,)
    functions = galaxy.plan_functions()
    assert {'rotation_bulge', 'speed_bulge', 'dispersion_bulge',
            'density_bulge', 'orientation_bulge'} <= set(functions.names())
    params = {f'bulge_{k}': v for k, v in SPHEROID_PARAMS.items()} | dict(
        bulge_posa=0, bulge_incl=60, bulge_vsys=0, bulge_q=0.6,
        bulge_beta_z=0, bulge_kappa=0, distance=10, mass_bulge_upsilon=1)
    R = np.array([1.0, 4.0, 10.0])
    still = functions.bind(params)
    np.testing.assert_array_equal(still['rotation_bulge'](R), 0)
    np.testing.assert_array_equal(still['speed_bulge'](R, 'rad'), 0)
    np.testing.assert_allclose(
        still['dispersion_bulge'](R, 'rad'),
        still['dispersion_bulge'](R, 'ver'), rtol=1e-9)
    assert np.all(still['dispersion_bulge'](R, 'rad') > 0)
    with pytest.raises(ValueError, match="give its direction"):
        still['dispersion_bulge'](R)
    with pytest.raises(ValueError, match="direction must be one of"):
        still['speed_bulge'](R, 'radial')
    turning = functions.bind(params | dict(bulge_kappa=1))
    assert np.all(turning['rotation_bulge'](R) > 0)
    np.testing.assert_allclose(
        turning['speed_bulge'](R, 'tan'), turning['rotation_bulge'](R),
        rtol=1e-12)


def test_the_speeds_of_a_disk_are_along_each_direction():
    # An inflow along the radius beside its rotation, which the speed
    # along the radius gives alone
    disk = copy.deepcopy(DISK) | dict(vptraits=[
        dict(type='arctan', direction='tan'),
        dict(type='uniform', direction='rad')])
    galaxy = galaxy_parser.load(dict(components=[disk]))
    bound = galaxy.plan_functions().bind(DISK_PARAMS | dict(vpt2_vr=-8))
    R = np.array([1.0, 5.0, 12.0])
    np.testing.assert_allclose(bound['speed'](R, 'rad'), -8, rtol=1e-12)
    np.testing.assert_allclose(
        bound['speed'](R, 'tan'), 200 * 2 / np.pi * np.arctan(R / 3),
        rtol=1e-12)


def test_functions_of_a_galaxy_of_mass_alone():
    # (e.g. for its rotation curve) Its parameters are those of its mass
    # and its distance; observations on the sky see nothing of it
    from gbkfit.observation import (
        ObservationGroup)
    from gbkfit.observation import ObservationPixelBrightness
    info = dict(mass=copy.deepcopy(MASS), distance=dict(type='parameter'))
    galaxy = galaxy_parser.load(copy.deepcopy(info))
    assert galaxy.components() == ()
    assert set(galaxy.pdescs()) == {
        'distance', 'mass_bh_log_m', 'mass_halo_log_m', 'mass_halo_c'}
    dumped = galaxy_parser.dump(galaxy)
    assert 'components' not in dumped
    assert galaxy_parser.load(dumped).pdescs().keys() == galaxy.pdescs().keys()
    bound = galaxy.plan_functions().bind(PARAMS)
    np.testing.assert_allclose(
        bound['vcirc_bh'](2.0), np.sqrt(G * 1e10 / 2.0), rtol=1e-9)
    with pytest.raises(ValueError, match="it sees none"):
        ObservationGroup(
            galaxy,
            ObservationPixelBrightness(size=(4, 4))
        ).plan()
    # A mistake of the configuration, at its components
    with pytest.raises(ConfigError, match="at least one component, or mass"):
        galaxy_parser.load(dict())


@pytest.mark.parametrize('radius', [-1, np.nan, np.inf])
def test_radii_outside_refused(radius):
    # By every function, of a component or of the mass, by one rule
    bound = gas_galaxy().plan_functions().bind(PARAMS)
    for name in ('rotation_gas', 'density_gas', 'vcirc_halo', 'mass'):
        with pytest.raises(ValueError, match=(
                f'{name}: the radii must be finite and at least 0')):
            bound[name](radius)


def test_functions_of_a_group_prefixed():
    from gbkfit.observation import (
        ObservationGroup, ObservationPixelSpectra)
    galaxy = gas_galaxy(name='north')
    group = ObservationGroup([galaxy], [ObservationPixelSpectra(
        size=(8, 8), step=(1, 1),
        spectral=SpectralAxis(
            size=5, step=10, convention='relativistic'))])
    functions = group.plan().functions()
    assert functions.names() == group.function_names() == ('G',) + tuple(
        f'north_{name}' for name in galaxy.plan_functions().names())
    bound = functions.bind({f'north_{k}': v for k, v in PARAMS.items()})
    assert bound['G'] == pytest.approx(G, rel=1e-6)
    own = galaxy.plan_functions().bind(PARAMS)
    R = np.array([1.0, 5.0])
    np.testing.assert_array_equal(bound['north_vcirc'](R), own['vcirc'](R))
    np.testing.assert_array_equal(
        bound['north_rotation_gas'](R), own['rotation_gas'](R))


def test_derived_values_of_a_group():
    # The derived values of a configuration read the functions of its
    # galaxies (see ParamSpace)
    from gbkfit.observation import (
        ObservationGroup, ObservationPixelSpectra)
    from gbkfit.params import param_space_parser
    group = ObservationGroup([gas_galaxy()], [ObservationPixelSpectra(
        size=(8, 8), step=(1, 1),
        spectral=SpectralAxis(
            size=5, step=10, convention='relativistic'))])
    params = param_space_parser.load(
        dict(properties=PARAMS, derived=dict(
            v_bh='vcirc_bh(2.0)', m_bh='v_bh ** 2 * 2.0 / G',
            log_m='np.log10(m200c_halo)',
            v_sigma='rotation_gas(10) / dispersion_gas(10)')),
        pdescs=group.pdescs(), constants=group.constants(),
        function_names=group.function_names())
    derived = params.derived_values(params.evaluate(), group.plan().functions())
    assert derived['v_bh'] == pytest.approx(np.sqrt(G * 1e10 / 2), rel=1e-9)
    assert derived['m_bh'] == pytest.approx(1e10, rel=1e-9)
    assert derived['log_m'] == pytest.approx(
        PARAMS['mass_halo_log_m'], rel=1e-12)
    bound = gas_galaxy().plan_functions().bind(PARAMS)
    assert derived['v_sigma'] == pytest.approx(
        float(bound['rotation_gas'](10) / bound['dispersion_gas'](10)),
        rel=1e-12)
    # The constants of the epoch: a concentration of the relation of
    # Dutton & Maccio at the redshift of the galaxy, in its cosmology;
    # its redshift at the systemic velocity of its disk
    from gbkfit import relations
    params = param_space_parser.load(
        dict(properties=PARAMS, derived=dict(
            c200='relations.c200_dutton14(12, redshift, cosmology_h)',
            z_sys='redshift_at(gas_vsys)')),
        pdescs=group.pdescs(), constants=group.constants(),
        function_names=group.function_names())
    derived = params.derived_values(params.evaluate(), group.plan().functions())
    assert derived['c200'] == pytest.approx(
        float(relations.c200_dutton14(12, 0, 0.6766)), rel=1e-12)
    assert derived['z_sys'] == pytest.approx(
        float(bound['redshift_at'](PARAMS['gas_vsys'])), rel=1e-12)
