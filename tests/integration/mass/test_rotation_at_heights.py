"""
Tests for the rotation of a thick disk at each height in the mass of
its galaxy.
"""

import copy

import numpy as np
import pytest

from gbkfit.model import galaxy_parser
from gbkfit.model.components import traits
from support.mass import (
    DISK, DISK_PROPERTIES, DISTANCE, KPC_PER_ARCSEC, MASS, G, with_traits)


def rotation_at_heights(mass, params, **options):
    """
    The galaxy of a thick disk (DISK, of sech2 height traits to zmax 8,
    unless the options give others) of the velocity polar and height
    traits 'mass' and the given options (e.g. its pressure support), and
    of the given mass, and what its gravity gives the disk (its state)
    at the values params of its parameters.
    """
    disk = with_traits(
        DISK, vptraits=dict(type='mass'),
        rhtraits=dict(type='sech2', zmax=8)) | options
    disk |= dict(vhtraits=dict(type='mass', zmax=8))
    galaxy = galaxy_parser.load(dict(
        components=[disk], mass=copy.deepcopy(mass),
        distance=copy.deepcopy(DISTANCE)))
    return galaxy, galaxy.plan_stage().evaluate(params).states[0]


@pytest.mark.parametrize('fluid, message', [
    ('halo', "names mass disks; 'halo' is a halo"),
    ('bulge', "names mass disks; 'bulge' is a spheroid")])
def test_the_fluid_is_of_mass_disks(fluid, message):
    # The fluid whose surface density the pressure takes is gas: a halo,
    # e.g. an NFW one without a surface density, or a spheroid is
    # refused at load, not at the first evaluation of a fit
    disk = with_traits(
        DISK, vptraits=dict(type='mass'),
        pressure_support=dict(type='jeans'), fluid=fluid) | dict(name='gas')
    with pytest.raises(ValueError, match=message):
        galaxy_parser.load(dict(
            components=[disk], mass=[
                dict(type='halo', name='halo', profile=dict(type='nfw')),
                dict(type='spheroid', name='bulge',
                     profile=dict(type='sersic'))],
            distance=copy.deepcopy(DISTANCE)))


def test_the_table_of_rotation_at_heights_stays_within_the_density():
    # Above the zmax of the density height traits, pressure support
    # divided by a density of 0: the table was NaN there, and the disk
    # with it
    disk = with_traits(
        DISK, vptraits=dict(type='mass'), pressure_support=dict(type='jeans'),
        rhtraits=dict(type='sech2', zmax=6))
    disk |= dict(vhtraits=dict(type='mass', zmax=7))
    with pytest.raises(ValueError, match="must not be above the zmax"):
        galaxy_parser.load(dict(
            components=[disk], mass=[dict(
                type='point', name='bh')], distance=copy.deepcopy(DISTANCE)))


def test_rotation_at_each_height_of_a_point_mass(driver):
    # v(R, z)^2 = G M R^2 / r^3, plus the jeans pressure support of the
    # disk, of a constant height profile and a uniform dispersion: R
    # d(rho sigma^2)/dR / rho at every height, of the exponential
    # surface density (by the three-point derivative on the subnodes, as
    # the disk takes it); v = 0 where v^2 < 0 (the pressure exceeds the
    # gravity), at the midplane and at the heights; the factors v(R, z)
    # / v(R, 0) at the subnodes and the 33 heights of the table (1 where
    # v(R, 0) = 0), which the disk interpolates linearly
    params = DISK_PROPERTIES | dict(
        rht_s=1, dpt_a=100, distance=10, mass_bh_log_m=10)
    galaxy, state = rotation_at_heights(
        [dict(type='point', name='bh')], params,
        pressure_support=dict(type='jeans'))
    component = galaxy.components()[0]
    r = np.array(component.density_disk().subrnodes())[:, None]
    z = np.linspace(0, 8, 33)
    density = np.exp(-r / 4)
    support = r * np.gradient(
        density * 100 ** 2, r[:, 0], axis=0, edge_order=2) / density
    R = r[1:] * KPC_PER_ARCSEC
    v2 = G * 1e10 * R ** 2 / np.hypot(R, z * KPC_PER_ARCSEC) ** 3 \
        + support[1:]
    v = np.sqrt(np.maximum(v2, 0))
    assert np.any(v2[:, 0] < 0) and np.any((v2[:, 0] > 0) & (v2[:, -1] < 0))
    np.testing.assert_allclose(
        state.rotation['vpt_vt'][1:len(r)], v[:, 0], rtol=1e-8)
    factors = np.array(
        [state.rotation_factors[f'vht_f{k}'] for k in range(33)]).T
    np.testing.assert_allclose(
        factors[1:], np.divide(
            v, v[:, :1], out=np.ones_like(v), where=v[:, :1] > 0),
        rtol=1e-8, atol=1e-7)
    np.testing.assert_array_equal(factors[0], 1)
    plan = component.density_disk().plan(driver, 0, np.dtype(np.float64))
    values = {p: params[p] for p in component.pdescs()} | state.inputs()
    heights = [0.125, 4.125, 7.875, 9]
    np.testing.assert_allclose(
        plan.evaluate_height_traits(values, 'vht', r[10], heights)[0],
        np.interp(heights, z, factors[10]), rtol=1e-12)
    radius = (r[10] + r[11]) / 2
    np.testing.assert_allclose(
        plan.evaluate_height_traits(values, 'vht', radius, z[5])[0],
        (factors[10, 5] + factors[11, 5]) / 2, rtol=1e-12)


def test_self_gravitating_rotation_at_each_height():
    # In the isothermal sheet that the disk draws (its equilibrium
    # 'sheet') of its surface density S (an exponential of the scale
    # length 1 kpc, that of a thin mass disk that follows it, upsilon S:
    # of a vertical structure of its own, as no mass yet takes the
    # thickness its gravity sets) and a uniform dispersion sigma, rho
    # sigma^2 ~ S^2 sech^2(z / z0), z0 = sigma^2 / (pi G S): R d(rho
    # sigma^2)/dR / rho = sigma^2 R (-2 + 2 u tanh(u)), u = z / z0, R in
    # kpc, to the precision of the three-point derivative on the
    # subnodes
    params = {f'gas_{key}': value
              for key, value in DISK_PROPERTIES.items()} | dict(
        gas_rpt_s=1 / KPC_PER_ARCSEC, distance=10,
        mass_gas_upsilon=10 ** 9.5 / (2 * np.pi), mass_bh_log_m=10.5)
    mass = [
        dict(type='traced_disk', name='gas', component='gas',
             vertical=dict(type='thin')),
        dict(type='point', name='bh')]
    galaxy, state = rotation_at_heights(
        mass, params, name='gas',
        rhtraits=dict(type='equilibrium', gravity='sheet', zmax=8),
        pressure_support=dict(type='jeans'))
    disk = galaxy.components()[0].density_disk()
    R = np.array(disk.subrnodes())[1:, None] * KPC_PER_ARCSEC
    z = np.linspace(0, 8, 33) * KPC_PER_ARCSEC
    surface = 10 ** 9.5 / (2 * np.pi) * np.exp(-R)
    u = np.pi * G * surface * z / 15 ** 2
    force_R = galaxy.plan_stage().mass(params).field.forces(R, z)[0]
    v2 = -R * force_R + 15 ** 2 * R * (-2 + 2 * u * np.tanh(u))
    factors = np.array(
        [state.rotation_factors[f'vht_f{k}'] for k in range(33)]).T[1:]
    assert np.all(v2 > 0) and np.max(u) > 1
    np.testing.assert_allclose(
        factors, np.sqrt(v2 / v2[:, :1]), rtol=2e-3)


@pytest.mark.parametrize('options, user, message', [
    (dict(vptraits=dict(type='arctan', direction='tan')), False,
     "pairs with the velocity trait 'mass' only, not 'arctan'"),
    (dict(vptraits=dict(type='mass'),
          rhtraits=dict(type='equilibrium', gravity='sheet', zmax=8),
          pressure_support=dict(type='jeans')), False,
     "give it a fluid, or a mass disk that follows it"),
    (dict(vptraits=dict(type='mass')), True,
     r"\['mine'\] do not give their forces off their plane")])
def test_rotation_at_each_height_is_checked(
        tmp_path, options, user, message):
    (tmp_path / 'curve.py').write_text(
        "def vcirc2(R, params):\n    return 100 * R\n")
    mass = [dict(
        type='user', name='mine', file=str(tmp_path / 'curve.py'),
        func='vcirc2')] if user else MASS
    disk = with_traits(
        DISK, **(dict(rhtraits=dict(type='sech2', zmax=8)) | options))
    disk |= dict(vhtraits=dict(type='mass', zmax=8))
    with pytest.raises(ValueError, match=message):
        galaxy_parser.load(dict(
            components=[disk], mass=copy.deepcopy(mass),
            distance=copy.deepcopy(DISTANCE)))


def test_rotation_at_each_height_option():
    trait = traits.vht_parser.load(dict(type='mass', zmax=3))
    assert traits.vht_parser.dump(trait) == dict(type='mass', zmax=3.0)
    assert trait.from_galaxy().heights[-1] == 3.0
    with pytest.raises(
            ValueError, match="zmax: must be greater than 0"):
        traits.VHTraitMass(0)
