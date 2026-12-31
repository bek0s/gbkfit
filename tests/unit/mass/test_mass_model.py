"""
Tests for the model of the mass of a galaxy: components of the user,
the sum of its components, its distance and its epoch.
"""

import copy

import astropy.cosmology
import numpy as np
import pytest

import gbkfit.cosmology
from gbkfit.model import galaxy_parser
from gbkfit.model.distance import DistanceCosmological, DistanceParameter
from gbkfit.model.mass import (
    Halo, MassDisk, MassModel, MassPoint, MassUser, ProfileNFW,
    SurfaceExponential, VerticalThin)
from support.mass import (
    CONTEXT, DISK, DISK_PROPERTIES, DISTANCE, MASS, MASS_PROPERTIES, G,
    exponential_disk)


def test_user_component_gives_its_enclosed_mass_by_a_function(tmp_path):
    (tmp_path / 'point.py').write_text(
        "import numpy as np\n"
        "def vcirc2(R, params):\n"
        "    return params['gm'] / R\n"
        "def mass(r, params):\n"
        "    return np.full_like(r, params['gm'] / 4.30091727e-6)\n")
    path = str(tmp_path / 'point.py')
    component = MassUser.from_file('mine', path, 'vcirc2', ['gm'], mass='mass')
    assert component.gives_enclosed_mass()
    np.testing.assert_allclose(component.enclosed_mass(
        np.array([1.0, 3.0]), dict(gm=G * 1e10), CONTEXT), 1e10)
    without = MassUser.from_file('mine', path, 'vcirc2', ['gm'])
    assert not without.gives_enclosed_mass()
    with pytest.raises(NotImplementedError, match="no function"):
        without.enclosed_mass(np.array([1.0]), dict(gm=1), CONTEXT)


def test_user_component_is_its_function(tmp_path):
    (tmp_path / 'curve.py').write_text(
        "def vcirc2(R, params):\n"
        "    return params['v'] ** 2 * R / (R + params['r'])\n")
    component = MassUser.from_file(
        'mine', str(tmp_path / 'curve.py'), 'vcirc2', ['v', 'r'])
    assert list(component.pdescs()) == ['v', 'r']
    radius = np.array([0, 1, 10])
    np.testing.assert_allclose(
        component.vcirc2(radius, dict(v=100, r=1), CONTEXT),
        1e4 * radius / (radius + 1))
    with pytest.raises(ValueError, match="does not define a function"):
        MassUser.from_file('mine', str(tmp_path / 'curve.py'), 'other')


def test_user_component_gives_its_forces_by_a_function(tmp_path):
    # Those of a point mass; without the function, in the plane only
    (tmp_path / 'point.py').write_text(
        "import numpy as np\n"
        "def vcirc2(R, params):\n"
        "    return params['gm'] / R\n"
        "def forces(R, z, params):\n"
        "    scale = -params['gm'] / np.hypot(R, z) ** 3\n"
        "    return scale * R, scale * z\n")
    path = str(tmp_path / 'point.py')
    component = MassUser.from_file(
        'mine', path, 'vcirc2', ['gm'], forces='forces')
    params = dict(gm=G * 1e10)
    R, z = np.array([1.0, 3.0]), np.array([0.5, -2.0])
    expected = MassPoint('bh').forces(R, z, dict(log_m=10), CONTEXT)
    np.testing.assert_allclose(
        component.forces(R, z, params, CONTEXT), expected, rtol=1e-10)
    assert component.gives_forces()
    in_plane = MassUser.from_file('mine', path, 'vcirc2', ['gm'])
    assert not in_plane.gives_forces()
    with pytest.raises(NotImplementedError, match="in its plane"):
        in_plane.forces(R, z, params, CONTEXT)


def test_mass_model_adds_its_components():
    model = MassModel([
        MassDisk('stars', SurfaceExponential(), VerticalThin()),
        Halo('halo', ProfileNFW())])
    assert list(model.pdescs()) == [
        'mass_stars_log_m', 'mass_stars_rd', 'mass_halo_log_m', 'mass_halo_c']
    params = dict(
        mass_stars_log_m=10.5, mass_stars_rd=3, mass_halo_log_m=12,
        mass_halo_c=8)
    radius = np.array([0, 1, 5, 20])
    expected = (
        exponential_disk().vcirc2(radius, dict(log_m=10.5, rd=3), CONTEXT)
        + Halo('h', ProfileNFW()).vcirc2(
            radius, dict(log_m=12, c=8), CONTEXT))
    np.testing.assert_allclose(
        model.vcirc2(radius, params, CONTEXT), expected, rtol=1e-12)


def test_distances_give_the_length_of_an_arcsec():
    # At 10 Mpc, an arcsec is 48.48 pc; cosmological, at the angular
    # diameter distance of the redshift of the galaxy in the cosmology;
    # a distance sets no redshift
    parameter = DistanceParameter()
    assert list(parameter.pdescs()) == ['distance']
    planck = gbkfit.cosmology.DEFAULT
    assert parameter.kpc_per_arcsec(dict(distance=10), 0.5, planck) \
        == pytest.approx(0.0484813681)
    cosmological = DistanceCosmological()
    assert cosmological.pdescs() == {}
    wmap = gbkfit.cosmology.CosmologyPublished('WMAP9')
    distance = astropy.cosmology.WMAP9.angular_diameter_distance(0.5)
    assert cosmological.kpc_per_arcsec({}, 0.5, wmap) == pytest.approx(
        distance.to_value('kpc') * np.pi / (180 * 3600))
    # Of a galaxy without a redshift, or blueshifted: no length
    for redshift in ({}, dict(redshift=-0.001)):
        with pytest.raises(ValueError, match="needs the galaxy to have"):
            galaxy_parser.load(dict(
                components=[], mass=[dict(type='point', name='bh')],
                distance=dict(type='cosmological')) | redshift)


def test_cosmologies_give_their_epochs():
    # Published (Planck18 by default), or flat Lambda-CDM of given
    # parameters, as astropy's; Omega_m with the massive neutrinos, as
    # Planck's
    planck = gbkfit.cosmology.cosmology_parser.load(dict(type='published'))
    assert planck.dump() == dict(type='published', name='Planck18')
    reference = astropy.cosmology.Planck18
    assert planck.omega_m(0.0) == pytest.approx(
        reference.Om0 + reference.Onu0)
    assert planck.critical_density(1.5) == pytest.approx(
        reference.critical_density(1.5).to_value('solMass / kpc3'))
    info = dict(type='flat_lambda_cdm', hubble_constant=70,
                omega_matter=0.3, omega_baryon=0.05)
    flat = gbkfit.cosmology.cosmology_parser.load(copy.deepcopy(info))
    assert flat.dump() == info
    assert flat.h() == pytest.approx(0.7)
    assert flat.baryon_fraction() == pytest.approx(0.05 / 0.3)
    reference = astropy.cosmology.FlatLambdaCDM(H0=70, Om0=0.3)
    assert flat.angular_diameter_distance(0.5) == pytest.approx(
        reference.angular_diameter_distance(0.5).to_value('Mpc'))
    # 8 pi G (rho_m + 4 rho_Lambda) / c^2, of Lambda-CDM
    density = reference.critical_density(0.5).to_value('solMass / kpc3') * (
        reference.Om(0.5) + 4 * reference.Ode(0.5))
    assert flat.ricci_scalar(0.5) == pytest.approx(
        8 * np.pi * G * density / 299792.458 ** 2, rel=1e-6)
    assert gbkfit.cosmology.CosmologyFlatLambdaCDM(
        70, 0.3).baryon_fraction() is None
    with pytest.raises(ValueError, match="cannot exceed omega_matter"):
        gbkfit.cosmology.CosmologyFlatLambdaCDM(70, 0.3, 0.4)
    with pytest.raises(ValueError, match="name: must be one of"):
        gbkfit.cosmology.CosmologyPublished('Planck99')


def test_the_mass_of_a_galaxy_is_of_its_epoch():
    # The critical density that defines its halos is that of its
    # redshift (5.5 times that of today at z = 1.5), in its cosmology
    # (Planck18 by default)
    galaxy = galaxy_parser.load(dict(
        components=[DISK | dict(
            type='line_thin_disk', vptraits=dict(type='mass'),
            dptraits=dict(type='uniform'))],
        mass=copy.deepcopy(MASS), distance=copy.deepcopy(DISTANCE),
        redshift=1.5))
    mass = galaxy.plan_stage().mass(DISK_PROPERTIES | MASS_PROPERTIES)
    planck = astropy.cosmology.Planck18
    assert mass.context.critical_density == pytest.approx(
        planck.critical_density(1.5).to_value('solMass / kpc3'))
    # Omega_m with the massive neutrinos, as Planck's: 0.3111 today
    assert mass.context.omega_m == pytest.approx(
        planck.Om(1.5) + planck.Onu(1.5))
    assert planck.Om0 + planck.Onu0 == pytest.approx(0.3111, abs=1e-4)
    assert mass.context.baryon_fraction == pytest.approx(
        planck.Ob0 / (planck.Om0 + planck.Onu0))
    # In the cosmology of its setup
    wmap = gbkfit.cosmology.CosmologyPublished('WMAP9')
    mass = galaxy.plan_stage(cosmology=wmap).mass(
        DISK_PROPERTIES | MASS_PROPERTIES)
    assert mass.context.critical_density == pytest.approx(
        astropy.cosmology.WMAP9.critical_density(1.5).to_value(
            'solMass / kpc3'))
