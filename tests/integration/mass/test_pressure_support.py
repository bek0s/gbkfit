"""
Tests for the rotation of a gas held up by its pressure too, against
the Jeans equation.
"""

import copy

import numpy as np
import pytest

from gbkfit.config import ConfigError
from gbkfit.model import Extras, LineThinDisk, galaxy_parser
from gbkfit.model.components import traits
from gbkfit.model.components._nodal import subring_radii
from gbkfit.model.components.disks._profiles import pressure_support
from support.mass import (
    CONTEXT, DISK, DISK_PROPERTIES, DISTANCE, KPC_PER_ARCSEC, MASS,
    MASS_PROPERTIES, SHEET, G, disk_galaxy, evaluate, mass_model, with_traits)


def test_pressure_support_is_the_jeans_equation(driver):
    # An exponential density (scale 4) and dispersion (scale 10) of a
    # thin disk: (R / rho) d(rho sigma^2)/dR = -sigma^2 R (1 / 4 + 2 /
    # 10), to the precision of the three-point derivative on the
    # subnodes
    component = LineThinDisk.load(dict(
        rnodes=list(range(0, 21, 2)), rstep=0.5,
        rptraits=dict(type='exponential'),
        vptraits=dict(type='mass'), dptraits=dict(type='exponential')))
    params = dict(
        xpos=0, ypos=0, posa=30, incl=60, vsys=0, rpt_a=1, rpt_s=4,
        dpt_a=30, dpt_s=10)
    plan = component.density_disk().plan(driver, 0, np.dtype(np.float32))
    disk = component.density_disk()
    radius = np.array(disk.subrnodes())
    np.testing.assert_allclose(
        pressure_support(disk, plan, params, radius),
        -(30 * np.exp(-radius / 10)) ** 2 * radius * (1 / 4 + 2 / 10),
        rtol=1e-2, atol=1e-3)


@pytest.mark.parametrize('ptrait, surface', [
    (dict(type='exponential'), lambda r: np.exp(-r / 4)),
    (dict(type='ggauss'), lambda r: np.exp(-(r / 4) ** 1.5))])
def test_pressure_support_of_self_gravitating_disks(driver, ptrait, surface):
    # Of a thin disk in the equilibrium 'sheet' of its own surface
    # density S (Sigma = upsilon S, of a mass disk that follows it, of
    # any upsilon), R d(S^2)/dR sigma^2 / S^2, with the three-point
    # derivative on the subnodes, as the disk takes it: its limit 2
    # sigma^2 dln S / dln R is, of an exponential S (scale 4), -2
    # sigma^2 R / 4 (DysmalPy's type 1, -3.36 sigma^2 R / R_e with R_e =
    # 1.678 x 4), and of a Sersic one (a ggauss of shape 1.5 = 1 / n),
    # -2 sigma^2 1.5 (R / 4)^1.5 (type 2), here of a dispersion of scale
    # 10
    component = LineThinDisk.load(dict(
        rnodes=list(range(0, 21, 2)), rstep=0.5,
        rptraits=ptrait, rhtraits=SHEET['rhtraits'],
        vptraits=dict(type='mass'), dptraits=dict(type='exponential'),
        pressure_support=SHEET['pressure_support']))
    params = dict(
        xpos=0, ypos=0, posa=30, incl=60, vsys=0, rpt_a=1, rpt_s=4,
        dpt_a=30, dpt_s=10) | (dict(rpt_b=1.5) if 'rpt_b' in component.pdescs()
                               else {})
    plan = component.density_disk().plan(driver, 0, np.dtype(np.float64))
    disk = component.density_disk()
    (name, support), = disk.pressure_supported_params().items()
    assert name == 'vpt_vt' and support.type() == 'jeans' \
        and disk.fluid() == ()
    radius = np.array(disk.subrnodes())
    squared = surface(radius) ** 2
    sigma2 = (30 * np.exp(-radius / 10)) ** 2
    z0 = sigma2 / (np.pi * G * 1e8 * surface(radius))
    np.testing.assert_allclose(
        pressure_support(
            disk, plan, params, radius,
            midplane=disk.height_equilibrium().midplane_density(z0)),
        radius * np.gradient(squared, radius, edge_order=2) * sigma2
        / squared, rtol=1e-10)


@pytest.mark.parametrize('thickness', ['thin', 'thick'])
def test_mass_trait_with_pressure_support(driver, thickness):
    # The trait 'mass' with pressure support is the node-wise velocity
    # sqrt(v_c^2 + (R / rho) d(rho sigma^2)/dR) at the subnodes, with
    # the derivative by the three-point formula: thin, rho is the
    # surface density; thick and flaring (sech2, node-wise scale height
    # s), rho is the surface density / (2 s)
    rnodes = list(range(0, 21, 2))
    flaring = np.linspace(0.5, 2, 11)
    disk = with_traits(DISK, dptraits=dict(type='exponential'))
    # A disk of no light that matters beyond its last ring, where the
    # one given at the subnodes keeps its last value
    properties = DISK_PROPERTIES | dict(rpt_s=1.2, dpt_a=30, dpt_s=10)
    subrnodes = np.array(subring_radii(rnodes, DISK['rstep']))
    density = np.exp(-subrnodes / 1.2)
    if thickness == 'thick':
        disk = with_traits(
            disk, rhtraits=dict(type='sech2', zmax=8, nodewise=True))
        properties |= dict(rht_s=flaring)
        density /= 2 * np.interp(subrnodes, rnodes, flaring)
    pressure = density * (30 * np.exp(-subrnodes / 10)) ** 2
    support = subrnodes * np.gradient(pressure, subrnodes, edge_order=2) \
        / density
    vcirc2 = mass_model(MASS).vcirc2(
        subrnodes * KPC_PER_ARCSEC, MASS_PROPERTIES, CONTEXT)
    supported = galaxy_parser.load(dict(
        components=[with_traits(
            disk, vptraits=dict(type='mass'),
            pressure_support=dict(type='jeans'))],
        mass=copy.deepcopy(MASS), distance=copy.deepcopy(DISTANCE)))
    given = galaxy_parser.load(dict(components=[with_traits(
        disk, vptraits=dict(
            type='nw_uniform', direction='tan', sampling='subrings'))]))
    assert np.all(vcirc2 + support >= 0) and np.max(-support) > 500
    np.testing.assert_allclose(
        evaluate(
            driver, supported, properties | MASS_PROPERTIES),
        evaluate(driver, given, properties | dict(
            vpt_vt=np.sqrt(vcirc2 + support))),
        rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize('thickness, disk_type', [
    ('thin', 'smooth'),
    ('thick', 'smooth'),
    ('thick', 'clouds')])
def test_pressure_support_corrects_fitted_tangential_traits(
        driver, thickness, disk_type):
    # Without the trait 'mass', the pressure support corrects the sum of
    # the tangential traits, a fitted circular velocity v_c, at each
    # point (no mass needed): sign(v_c) sqrt(v_c^2 + P), P = (R / rho)
    # d(rho sigma^2)/dR at the subnodes, linear between them; as the
    # disk whose node-wise speed at its subnodes is the corrected one,
    # up to the interpolation between them (small for a flat curve)
    thick = thickness == 'thick'
    subrnodes = np.array(subring_radii(DISK['rnodes'], DISK['rstep']))
    vcirc = np.full_like(subrnodes, 150)
    disk = dict(dptraits=dict(type='exponential'))
    properties = DISK_PROPERTIES | dict(rpt_s=1.2, dpt_a=30, dpt_s=10)
    if thick:
        properties |= dict(rht_s=1)
    density = np.exp(-subrnodes / 1.2)
    support = subrnodes * np.gradient(
        density * (30 * np.exp(-subrnodes / 10)) ** 2, subrnodes,
        edge_order=2) / density
    assert np.all(vcirc ** 2 + support >= 0) and np.max(-support) > 500
    nodewise = dict(type='nw_uniform', direction='tan', sampling='subrings')
    supported = disk_galaxy(
        disk_type, nodewise, thick=thick,
        pressure_support=dict(type='jeans'), **disk)
    given = disk_galaxy(disk_type, nodewise, thick=thick, **disk)
    expected = evaluate(driver, given, properties | dict(
        vpt_vt=np.sqrt(vcirc ** 2 + support)))
    np.testing.assert_allclose(
        evaluate(driver, supported, properties | dict(
            vpt_vt=vcirc)),
        expected, rtol=0, atol=2e-5 * np.max(expected))


def test_the_rotation_function_is_corrected_for_the_pressure():
    # The rotation of the galaxy's functions is the corrected curve that
    # the kernels draw, linear in the support between the subnodes
    subrnodes = np.array(subring_radii(DISK['rnodes'], DISK['rstep']))
    density = np.exp(-subrnodes / 1.2)
    support = subrnodes * np.gradient(
        density * (30 * np.exp(-subrnodes / 10)) ** 2, subrnodes,
        edge_order=2) / density
    galaxy = disk_galaxy(
        'smooth', dict(type='uniform', direction='tan'),
        pressure_support=dict(type='jeans'),
        dptraits=dict(type='exponential'))
    bound = galaxy.plan_functions().bind(DISK_PROPERTIES | dict(
        rpt_s=1.2, dpt_a=30, dpt_s=10, vpt_vt=150))
    radii = np.linspace(0.1, 19.9, 50)
    np.testing.assert_allclose(
        bound['rotation'](radii),
        np.sqrt(150 ** 2 + np.interp(radii, subrnodes, support)),
        rtol=1e-10)


def test_a_fluid_needs_the_mass():
    # As the pressure of a fitted curve, which needs no mass, takes it
    with pytest.raises(ValueError, match="it needs the mass of its galaxy"):
        disk_galaxy(
            'smooth', dict(type='uniform', direction='tan'),
            pressure_support=dict(type='jeans'), fluid='gas')


def test_pressure_support_option():
    # An option of the disk, with the fluid whose densities it takes;
    # the velocity trait 'mass' takes none
    disk = DISK | dict(vptraits=dict(type='mass'))
    supported = disk | dict(pressure_support=dict(type='jeans'))
    assert LineThinDisk.load(supported).dump()['pressure_support'] \
        == dict(type='jeans')
    assert 'pressure_support' not in LineThinDisk.load(disk).dump()
    assert traits.vpt_parser.dump(traits.VPTraitMass()) \
        == dict(type='mass')
    with pytest.raises(ConfigError, match="unknown option"):
        traits.vpt_parser.load(
            dict(type='mass', pressure_support=dict(type='jeans')))
    with pytest.raises(ConfigError, match="unknown type 'asymmetric'"):
        LineThinDisk.load(
            disk | dict(pressure_support=dict(type='asymmetric')))
    with pytest.raises(ConfigError, match="unknown option"):
        LineThinDisk.load(disk | dict(
            pressure_support=dict(type='jeans', mass='gas')))
    for fluid in ('gas', ['hi', 'h2']):
        given = supported | dict(fluid=fluid)
        assert LineThinDisk.load(given).dump()['fluid'] == fluid
    with pytest.raises(ValueError, match="each once"):
        LineThinDisk.load(supported | dict(fluid=['hi', 'hi']))


@pytest.mark.parametrize('sheet', [False, True])
def test_pressure_support_takes_the_density_of_a_mass_component(sheet):
    # The density at its midplane of the fluid of a thick disk, a thick
    # exponential gas disk of the scale length 1 kpc (as DysmalPy's type
    # 3), or of a thin disk in the equilibrium 'sheet' of its fluid, its
    # surface density / (2 z0) (as its types 1 and 2 with the effective
    # radius of the mass disk): (R / rho) d(rho sigma^2)/dR on the
    # subnodes, with rho ~ exp(-R), or ~ exp(-2 R) / sigma^2, for the
    # dispersion of the disk
    mass = [
        dict(type='disk', name='gas', surface=dict(type='exponential'),
             vertical=dict(type='sech2')),
        dict(type='halo', name='halo', profile=dict(
            type='pseudo_isothermal', parameterisation='density_radius'))]
    options = SHEET if sheet else dict(pressure_support=dict(type='jeans'))
    galaxy = disk_galaxy(
        'smooth', dict(type='mass'), mass, DISTANCE, thick=not sheet,
        fluid='gas', **options)
    params = DISK_PROPERTIES | dict(
        distance=10, mass_gas_log_m=9, mass_gas_rd=1, mass_gas_hz=0.1,
        mass_halo_log_rho=7, mass_halo_rs=3) | (
            {} if sheet else dict(rht_s=1))
    extra = Extras()
    galaxy.plan_stage().evaluate(params, extra)
    table = extra.get('vpt_vt_rotation', component='component0')
    r = np.asarray(table['radius'])
    profile = np.exp(-np.asarray(table['radius_kpc'])) ** (2 if sheet else 1)
    np.testing.assert_allclose(
        table['pressure'], DISK_PROPERTIES['dpt_a'] ** 2 * r
        * np.gradient(profile, r, edge_order=2) / profile, rtol=1e-5)


@pytest.mark.parametrize('thick', [False, True])
def test_pressure_support_adds_the_densities_of_mass_components(thick):
    # Two thick exponential gas disks of one thickness (e.g. the atomic
    # and the molecular gas), of the scale lengths 2 and 1 kpc: the
    # 'jeans' pressure of the sum of their densities at their midplane
    # (of a thick disk), or of their surface densities (of a thin one),
    # alike ~ M_hi / rd_hi^2 exp(-R / rd_hi) + M_h2 / rd_h2^2 exp(-R /
    # rd_h2)
    mass = [
        dict(type='disk', name=name, surface=dict(type='exponential'),
             vertical=dict(type='sech2')) for name in ('hi', 'h2')] + [
        dict(type='halo', name='halo', profile=dict(
            type='pseudo_isothermal', parameterisation='density_radius'))]
    galaxy = disk_galaxy(
        'smooth', dict(type='mass'), mass, DISTANCE, thick=thick,
        pressure_support=dict(type='jeans'), fluid=['hi', 'h2'])
    params = DISK_PROPERTIES | dict(
        distance=10, mass_hi_log_m=9.5, mass_hi_rd=2, mass_hi_hz=0.1,
        mass_h2_log_m=9, mass_h2_rd=1, mass_h2_hz=0.1, mass_halo_log_rho=7,
        mass_halo_rs=3) | (dict(rht_s=1) if thick else {})
    extra = Extras()
    galaxy.plan_stage().evaluate(params, extra)
    table = extra.get('vpt_vt_rotation', component='component0')
    r, R = np.asarray(table['radius']), np.asarray(table['radius_kpc'])
    profile = 10 ** 9.5 / 4 * np.exp(-R / 2) + 10 ** 9 * np.exp(-R)
    np.testing.assert_allclose(
        table['pressure'], DISK_PROPERTIES['dpt_a'] ** 2 * r
        * np.gradient(profile, r, edge_order=2) / profile, rtol=1e-5)


@pytest.mark.parametrize('sheet', [False, True])
def test_pressure_support_takes_the_density_of_a_mass_disk_of_its_disk(
        sheet):
    # A mass disk that follows the disk (its surface density and
    # vertical structure) has its density at its subnodes, upsilon times
    # it, which the pressure does not see: the support of the density of
    # the disk, thick, or thin in the equilibrium 'sheet' (of the mass
    # disk)
    disk = with_traits(DISK, vptraits=dict(type='mass')) | (
        SHEET if sheet else dict(
            type='line_thick_disk', rhtraits=dict(type='sech2', zmax=8),
            pressure_support=dict(type='jeans'))) | dict(name='gas')
    mass = [
        dict(type='traced_disk', name='hi', component='gas'),
        dict(type='halo', name='halo', profile=dict(
            type='pseudo_isothermal', parameterisation='density_radius'))]

    def rotation(fluid):
        galaxy = galaxy_parser.load(dict(
            components=[disk | fluid], mass=copy.deepcopy(mass),
            distance=copy.deepcopy(DISTANCE)))
        params = {f'gas_{key}': value
                  for key, value in DISK_PROPERTIES.items()} | dict(
            distance=10, mass_hi_upsilon=1e8, mass_halo_log_rho=7,
            mass_halo_rs=3) | ({} if sheet else dict(gas_rht_s=0.5))
        state = galaxy.plan_stage().evaluate(params).states[0]
        return state.rotation['vpt_vt']
    np.testing.assert_allclose(
        rotation(dict(fluid='hi')), rotation({}), rtol=1e-10)


def test_pressure_density_is_a_mass_component_that_gives_it():
    def galaxy(fluid):
        return disk_galaxy(
            'smooth', dict(type='mass'), MASS, DISTANCE, thick=True,
            pressure_support=dict(type='jeans'), fluid=fluid)
    with pytest.raises(ValueError, match="'dust' is no mass component"):
        galaxy('dust')
    # A thin mass disk has no density at its midplane, which the
    # pressure of a thick disk takes: refused at load, not at the first
    # evaluation of a fit
    with pytest.raises(
            ValueError, match="takes the density of the mass component "
            "'stars', which does not give its density"):
        galaxy('stars')
