"""
Tests for the spheroids of mass and the profiles of halos: their
densities, potentials and forces against each other and against
independent integrals.
"""

import copy

import numpy as np
import pytest
import scipy.integrate
import scipy.special

from gbkfit.config import ConfigError
from gbkfit.math.curves import sersic_b
from gbkfit.model.mass import (
    Halo, MassPoint, MassSpheroid, ProfileCoreNFW, ProfileNFW, ProfileNodewise,
    ProfileNodewiseHalo, ProfileSersic, ProfileTruncatedNFW, ShapeFlattened,
    mass_component_parser)
from gbkfit.model.mass.profiles import SphericalDensity
from gbkfit.params import ModelEvaluationError
from support.mass import (
    BARYONS, BARYON_VALUES, CONTEXT, DENSITY_200C, SPHERES, G, at,
    exponential_disk, mass_model, responding_halo, spheroid)


def test_cored_and_truncated_nfw_halos_change_the_nfw_halo():
    # Of the scales of the NFW halo of their parameters: cored (Read et
    # al. 2016), its mass times tanh(r / r_c)^n, the NFW halo without a
    # core (n = 0); truncated, the NFW halo far within r_t
    nfw = ProfileNFW()
    params = dict(log_m=12, c=8)
    radius = np.array([0.3, 2, 15, 80])
    core = ProfileCoreNFW()
    for n in (0.0, 0.7):
        cored = params | dict(rc=2.0, n=n)
        assert core.scales(cored, DENSITY_200C) \
            == nfw.scales(params, DENSITY_200C)
        np.testing.assert_allclose(
            at(core, cored).enclosed_mass(radius),
            at(nfw, params).enclosed_mass(radius) * np.tanh(radius / 2) ** n,
            rtol=1e-12)
    np.testing.assert_allclose(
        at(ProfileTruncatedNFW(), params | dict(rt=1e7)).enclosed_mass(radius),
        at(nfw, params).enclosed_mass(radius), rtol=1e-5)


@pytest.mark.parametrize('profile, params', SPHERES)
def test_spheres_are_their_densities(profile, params):
    # Their enclosed mass is the integral of their density (including
    # radii where the halos use their series), and their circular
    # velocity G M(<r) / r
    sphere = spheroid(profile)
    density = at(profile, params)
    radius = np.array([1e-4, 5e-4, 2e-3, 0.5, 2, 10, 100])
    expected = [
        scipy.integrate.quad(
            lambda r: 4 * np.pi * r ** 2 * float(density.density(
                np.array(r))),
            0, radius_, points=[1e-5, 1e-3, 0.1, 0.5, 2, 8, 30], limit=400)[0]
        for radius_ in radius]
    np.testing.assert_allclose(
        density.enclosed_mass(radius), expected, rtol=1e-6)
    np.testing.assert_allclose(
        sphere.vcirc2(radius, params, CONTEXT),
        G * np.array(expected) / radius, rtol=1e-6)


@pytest.mark.parametrize('sphere, params', [
    (MassPoint('p'), dict(log_m=8))] + [
        (spheroid(profile), params) for profile, params in SPHERES])
def test_spheres_are_their_potentials(sphere, params):
    # The forces are -grad(potential), off the plane too
    R, z, step = np.array([0.7, 3, 12]), np.array([0.4, 2, 5]), 1e-4

    def potential(R, z):
        return sphere.potential(R, z, params, CONTEXT)
    force_R, force_z = sphere.forces(R, z, params, CONTEXT)
    np.testing.assert_allclose(
        force_R, -(potential(R + step, z) - potential(R - step, z))
        / (2 * step), rtol=1e-5)
    np.testing.assert_allclose(
        force_z, -(potential(R, z + step) - potential(R, z - step))
        / (2 * step), rtol=1e-5)


@pytest.mark.parametrize('profile, params', [
    SPHERES[-1], SPHERES[2],
    (SPHERES[-1][0], dict(log_rho=[8.5, 7.6, 6.5, 6])),
    (SPHERES[4][0], dict(log_rho=6.5, rs=8, alpha=1, beta=2, gamma=0.5))])
def test_potentials_are_zero_at_infinity_or_at_the_centre(profile, params):
    # 0 at infinity: -int_r^inf G M / s^2 ds; of a mass that grows so
    # fast that this is infinite (the pseudo-isothermal halo, a nodewise
    # halo whose density falls less steeply than r^-2 beyond its last
    # node, and a Zhao halo of an outer slope of 2 or less), 0 at the
    # centre: int_0^r G M / s^2 ds
    halo = at(profile, params)
    radius = np.array([0.1, 0.7, 3, 20, 60])

    def pull(s):
        return G * float(halo.enclosed_mass(np.array(s))) / s ** 2
    if halo.zero_at_infinity():
        expected = [-scipy.integrate.quad(
            pull, r, np.inf, epsrel=1e-12, limit=400)[0] for r in radius]
    else:
        expected = [scipy.integrate.quad(
            pull, 0, r, points=[0.5, 2, 8, 30], epsrel=1e-12, limit=400)[0]
            for r in radius]
        assert halo.potential(np.array([0.0]))[0] == 0
    assert halo.zero_at_infinity() == (params is SPHERES[-1][1])
    np.testing.assert_allclose(halo.potential(radius), expected, rtol=1e-9)


def test_flattened_nodewise_spheroids_bend_at_their_nodes():
    # Round, the sphere: of a linear nodewise profile too, whose density
    # bends at the nodes (as a square root), where its quadrature splits
    # (and a point at a node)
    profile = ProfileNodewise([0, 1, 2, 5])
    params = dict(log_sigma=[8, 7.5, 7])
    flat = MassSpheroid('s', profile, shape=ShapeFlattened())
    sphere = MassSpheroid('s', profile)
    R, z = np.array([0.5, 1, 1.5, 2.5, 4, 4.9]), np.full(6, 0.7)
    np.testing.assert_allclose(
        flat.vcirc2(R, params | dict(q=1.0), CONTEXT),
        sphere.vcirc2(R, params, CONTEXT), rtol=2e-4)
    np.testing.assert_allclose(
        flat.forces(R, z, params | dict(q=1.0), CONTEXT),
        sphere.forces(R, z, params, CONTEXT), rtol=2e-4)


def test_tables_do_not_overshoot():
    # Between steep and flat radii, V |V| stays between its values there
    # (monotone cubic), and positive from the centre
    model = mass_model([dict(
        type='table', name='gas',
        radii=dict(value=[0.5, 1, 2, 4, 8], unit='kpc'),
        velocities=[80, 150, 160, 160, 160])])
    R = np.linspace(0, 8, 801)
    v2 = model.vcirc2(R, dict(mass_gas_upsilon=1), CONTEXT)
    assert np.all(v2 >= 0) and np.max(v2) == pytest.approx(160 ** 2)


def test_potentials_infinite_everywhere_are_errors():
    # Infinite at infinity and at the centre: a Zhao halo of beta <= 2
    # and gamma >= 2, and a nodewise halo as steep as r^-2 within its
    # first node and less steep than r^-2 beyond its last
    zhao = at(SPHERES[4][0], dict(
        log_rho=6.5, rs=8, alpha=1, beta=2, gamma=2))
    nodewise = at(SPHERES[-1][0].__class__([0.5, 2, 8]),
                  dict(log_rho=[9, 7.6, 7.6]))
    for halo in (zhao, nodewise):
        with pytest.raises(ModelEvaluationError, match="infinite potential"):
            halo.potential(np.array([1.0]))


def test_nodewise_halos_are_power_laws_between_their_nodes():
    # Its density at its nodes, a power law between them, continued
    # within the first node and beyond the last
    profile, params = SPHERES[-1]
    halo = at(profile, params)
    nodes, log_rho = profile.nodes(), np.array(params['log_rho'], float)
    np.testing.assert_allclose(
        np.log10(halo.density(nodes)), log_rho, rtol=1e-12)
    np.testing.assert_allclose(
        np.log10(halo.density(np.sqrt(nodes[:-1] * nodes[1:]))),
        (log_rho[:-1] + log_rho[1:]) / 2, rtol=1e-12)
    slope = (log_rho[1] - log_rho[0]) / np.log10(nodes[1] / nodes[0])
    assert halo.density(np.array([0.05]))[0] == pytest.approx(
        10 ** log_rho[0] * 0.1 ** slope, rel=1e-12)
    slope = (log_rho[-1] - log_rho[-2]) / np.log10(nodes[-1] / nodes[-2])
    assert halo.density(np.array([300.0]))[0] == pytest.approx(
        10 ** log_rho[-1] * 10 ** slope, rel=1e-12)
    info = dict(type='halo', name='h',
                profile=dict(type='nodewise', nodes=[0.5, 2, 8, 30]))
    loaded = mass_component_parser.load(copy.deepcopy(info))
    assert mass_component_parser.dump(loaded)['profile'] == info['profile']
    assert loaded.pdescs()['log_rho'].size() == 4
    for nodes, message in (
            ([0, 1], r"item \[0\] must be greater than 0"),
            ([2, 1], "nodes: the radii must be increasing"),
            ([1], "a list of at least 2 values")):
        with pytest.raises(ValueError, match=message):
            ProfileNodewiseHalo(nodes)
    # A density that falls as r^-3 or steeper has no finite mass
    with pytest.raises(ModelEvaluationError, match="infinite mass"):
        profile.at(dict(log_rho=[9, 5, 4, 3]), DENSITY_200C)


def test_sersic_of_index_1_is_the_deprojected_exponential():
    # The Abel deprojection of an exponential surface density S0
    # exp(-R / rd) is S0 / (pi rd) K0(r / rd) (Binney & Tremaine 2.6),
    # and the total mass is that of the surface density
    b = scipy.special.gammaincinv(2, 0.5)
    mass, re = 1e10, 2.0
    rd = re / b
    sigma0 = mass / (2 * np.pi * rd ** 2)
    radius = np.geomspace(1e-3, 10, 9)
    params = dict(log_m=np.log10(mass), re=re, n=1)
    sersic = ProfileSersic().at(params)
    np.testing.assert_allclose(
        sersic.density(radius),
        sigma0 / (np.pi * rd) * scipy.special.k0(radius / rd), rtol=1e-6)
    assert sersic.enclosed_mass(1e3) == pytest.approx(mass, rel=1e-8)


NODEWISE_NODES = [0, 0.5, 1.5, 3, 6]


NODEWISE_PARAMS = dict(log_sigma=[9.5, 9.0, 8.4, 7.6])


@pytest.mark.parametrize('interp', ['linear', 'pchip'])
def test_nodewise_spheroids_are_the_deprojections_of_their_profile(interp):
    # Projected again, its density is its surface density; its mass is
    # the integral of its density, and in all that of its surface
    # density; its potential pulls with G M(<r) / r^2, and is -G M / r
    # beyond its nodes; linear between the nodes, or a cubic (pchip: an
    # Akima spline rises between these steeply falling values, of a
    # negative density)
    sphere = ProfileNodewise(NODEWISE_NODES, interp).at(NODEWISE_PARAMS)

    def density(r):
        return float(sphere.density(np.array([r]))[0])
    for R in (0.2, 1.0, 4.0):
        projected = scipy.integrate.quad(
            lambda t: 2 * R * np.cosh(t) * density(R * np.cosh(t)),
            0, np.arccosh(6 / R), epsrel=1e-10, limit=400)[0]
        assert projected == pytest.approx(sphere.surface_density(R), rel=1e-7)
    for r in (0.7, 2.5):
        mass = scipy.integrate.quad(
            lambda s: 4 * np.pi * s ** 2 * density(s), 0, r,
            points=[n for n in NODEWISE_NODES if n < r], epsrel=1e-10,
            limit=400)[0]
        assert sphere.enclosed_mass(r) == pytest.approx(mass, rel=1e-7)
    total = scipy.integrate.quad(
        lambda R: 2 * np.pi * R * sphere.surface_density(R),
        0, 6, points=NODEWISE_NODES, epsrel=1e-12)[0]
    assert sphere.enclosed_mass(10.0) == pytest.approx(total, rel=1e-10)
    r, step = np.array([0.3, 2.0, 5.0]), 1e-5
    pull = (sphere.potential(r + step) - sphere.potential(r - step)) \
        / (2 * step)
    np.testing.assert_allclose(
        pull, G * sphere.enclosed_mass(r) / r ** 2, rtol=1e-6)
    assert sphere.potential(np.array([20.0]))[0] \
        == pytest.approx(-G * total / 20, rel=1e-10)


def test_nodewise_spheroids_of_a_sampled_sersic_are_the_sersic():
    # Of its projected density at 400 nodes (to 20 re), the Sersic
    # spheroid (to the linear sampling), spherical and flattened
    sersic = dict(log_m=10.5, re=1.5, n=2.0)
    nodes = np.concatenate(([0], np.geomspace(1e-3, 30, 400)))
    params = dict(log_sigma=np.log10(
        ProfileSersic().at(sersic).surface_density(nodes[:-1])))
    radius = np.array([0.2, 1, 3, 8])
    for shape, q in ((None, {}), (ShapeFlattened(), dict(q=0.6))):
        np.testing.assert_allclose(
            MassSpheroid('b', ProfileNodewise(nodes), shape).vcirc2(
                radius, params | q, CONTEXT),
            MassSpheroid('b', ProfileSersic(), shape).vcirc2(
                radius, sersic | q, CONTEXT), rtol=1e-3)


def test_nodewise_spheroids_load_and_check_their_nodes():
    info = dict(type='spheroid', name='bulge',
                profile=dict(type='nodewise', nodes=NODEWISE_NODES))
    spheroid = mass_component_parser.load(copy.deepcopy(info))
    assert mass_component_parser.dump(spheroid)['profile'] \
        == info['profile'] | dict(interp='linear')
    assert spheroid.pdescs()['log_sigma'].size() == 4
    for nodes, message in (
            ([0.5, 1], "nodes: the radii must be from 0, increasing"),
            ([0, 2, 1], "nodes: the radii must be from 0, increasing"),
            ([0], "a list of at least 2 values")):
        with pytest.raises(ValueError, match=message):
            ProfileNodewise(nodes)


def test_flattened_spheroids_of_axis_ratio_1_are_spheres():
    # To 1e-11 for the halos; the tables of the Sersic profile, of its
    # density and of its mass, agree to about 2e-8; the kinks of the
    # nodewise halo at its nodes, to some 1e-3
    radius = np.array([0.01, 0.3, 2, 15, 120])
    for profile, params in SPHERES:
        sphere = spheroid(profile)
        flat = spheroid(profile, ShapeFlattened())
        np.testing.assert_allclose(
            flat.vcirc2(radius, params | dict(q=1), CONTEXT),
            sphere.vcirc2(radius, params, CONTEXT),
            rtol=1e-3 if isinstance(profile, ProfileNodewiseHalo) else 1e-7)


def test_flattened_spheroids_are_their_potential_integrals():
    # The circular velocity of a homoeoid density rho(m) / q (Binney &
    # Tremaine 2.88): v^2 = 2 pi G R^2 int_0^inf rho(R / sqrt(1 + u)) du
    # / ((1 + u)^2 sqrt(q^2 + u)), against the integral over m, oblate
    # and prolate
    profile, params = SPHERES[1]
    density = at(profile, params)
    radius = np.array([0.5, 4, 30])
    for q in (0.3, 2.0):
        flat = spheroid(profile, ShapeFlattened())

        def vcirc2(R):
            return 2 * np.pi * G * R ** 2 * scipy.integrate.quad(
                lambda u: float(density.density(
                    np.array(R / np.sqrt(1 + u))))
                / ((1 + u) ** 2 * np.sqrt(q ** 2 + u)), 0, np.inf,
                epsabs=0, epsrel=1e-10, limit=400)[0]
        np.testing.assert_allclose(
            flat.vcirc2(radius, params | dict(q=q), CONTEXT),
            [vcirc2(R) for R in radius], rtol=1e-7)


@pytest.mark.parametrize('profile, params', [SPHERES[1], SPHERES[8]])
@pytest.mark.parametrize('q', [0.3, 1.0, 2.0])
def test_flattened_spheroids_give_their_forces_anywhere(q, profile, params):
    # Off their plane, those of a homoeoid density rho(m) / q (Binney &
    # Tremaine 2.140): F_R = -2 pi G R int rho du / ((1 + u)^2 (q^2 +
    # u)^(1/2)) and F_z = -2 pi G z int rho du / ((1 + u) (q^2 +
    # u)^(3/2)), m^2 = R^2 / (1 + u) + z^2 / (q^2 + u); a sphere at q =
    # 1; of a density by a formula, and of a table (native)
    density = at(profile, params)
    flat = spheroid(profile, ShapeFlattened())
    R, z = np.array([0.5, 4, 30, 3]), np.array([0.2, 3, 10, 0])

    def force(R, z, power, axis):
        def integrand(u):
            m = np.sqrt(R ** 2 / (1 + u) + z ** 2 / (q ** 2 + u))
            return float(density.density(np.array(m))) \
                / ((1 + u) ** (2.5 - power) * (q ** 2 + u) ** power)
        return -2 * np.pi * G * axis * scipy.integrate.quad(
            integrand, 0, np.inf, epsabs=0, epsrel=1e-10, limit=400)[0]
    force_R, force_z = flat.forces(R, z, params | dict(q=q), CONTEXT)
    np.testing.assert_allclose(
        force_R, [force(*point, 0.5, point[0]) for point in zip(R, z)],
        rtol=1e-7)
    np.testing.assert_allclose(
        force_z, [force(*point, 1.5, point[1]) for point in zip(R, z)],
        rtol=1e-7, atol=1e-12)
    if q == 1:
        sphere = spheroid(profile).forces(R, z, params, CONTEXT)
        np.testing.assert_allclose(force_R, sphere[0], rtol=1e-7)
        np.testing.assert_allclose(force_z, sphere[1], rtol=1e-7)


class Untabled(SphericalDensity):
    """A sphere that does not say that its density is a table."""

    def __init__(self, sphere):
        self._sphere = sphere

    def density(self, r):
        return self._sphere.density(r)

    def enclosed_mass(self, r):
        return self._sphere.enclosed_mass(r)


@pytest.mark.parametrize('q', [0.05, 0.8, 3.0])
@pytest.mark.parametrize('n', [0.5, 1, 6])
def test_native_forces_of_flattened_spheroids_are_those_of_python(n, q):
    # From far within the table of the density to far beyond it, in the
    # plane, on the axis and at the centre
    sphere = ProfileSersic().at(dict(log_m=10, re=1.5, n=n))
    assert sphere.density_table() is not None
    points = np.concatenate(([0], np.geomspace(1e-9, 1e6, 40)))
    R, z = np.meshgrid(points, points)
    shape, params = ShapeFlattened(), dict(q=q)
    native = shape.forces(R, z, sphere, params)
    python = shape.forces(R, z, Untabled(sphere), params)
    assert native[0][0, 0] == native[1][0, 0] == 0
    np.testing.assert_allclose(native, python, rtol=1e-10)


@pytest.mark.filterwarnings('error')
def test_flattened_spheroids_without_mass_pull_nothing():
    # E.g. one that follows light of the brightness 0
    sphere = ProfileSersic().at(dict(log_m=-np.inf, re=1.5, n=2))
    R, z = np.array([0, 1e-9, 1, 1e6]), 0.5
    forces = ShapeFlattened().forces(R, z, sphere, dict(q=0.5))
    np.testing.assert_array_equal(forces, np.zeros((2, 4)))


def test_contracted_halos_pull_toward_their_centre():
    # Spherical shells: -v^2(r) / r^2 toward the centre, of the
    # contracted circular velocity at the spherical radius r
    model = mass_model(
        BARYONS + [responding_halo(contraction=dict(type='blumenthal86'))])
    halo = model.component('halo')
    values = BARYON_VALUES | dict(mass_halo_log_m=12, mass_halo_c=5)
    params = model.component_params('halo', values)
    context = model._context(halo, values, CONTEXT)
    R, z = np.array([0.5, 3, 20]), np.array([0.3, 4, 0])
    r = np.hypot(R, z)
    force_R, force_z = halo.forces(R, z, params, context)
    scale = -halo.vcirc2(r, params, context) / r ** 2
    np.testing.assert_allclose(force_R, scale * R, rtol=1e-12)
    np.testing.assert_allclose(force_z, scale * z, rtol=1e-12)


@pytest.mark.parametrize('responses', [
    dict(contraction=dict(type='blumenthal86')),
    dict(contraction=dict(type='gnedin04'), sidm=True, baryons=['stars']),
    dict(contraction=dict(type='blumenthal86'),
         profile=dict(type='pseudo_isothermal'))])
def test_responding_halos_have_their_density_and_potential(responses):
    # Of their mass within spheres: their density, dM/dr / (4 pi r^2),
    # whose integral is their mass (to the precision of the spline of
    # the mass of an SIDM core, some 1e-5); their potential, whose
    # gradient is v^2 / r (to some 3e-6 of SIDM, of the edge of its core
    # on the grid of the integral), and that far out of the halo before
    # (0 at infinity, or at the centre for the pseudo-isothermal halo)
    model = mass_model(BARYONS + [responding_halo(**responses)])
    halo = model.component('halo')
    values = BARYON_VALUES | {
        name: desc.default() for name, desc in model.pdescs().items()
        if name.startswith('mass_halo_')} | dict(
        mass_halo_log_m=12, mass_halo_c=5)
    params = model.component_params('halo', values)
    context = model._context(halo, values, CONTEXT)
    radii = np.geomspace(1e-5, 200, 4000)
    density = halo.density(radii, np.zeros_like(radii), params, context)
    mass = scipy.integrate.cumulative_simpson(
        4 * np.pi * radii ** 3 * density, x=np.log(radii), initial=0)
    r = np.array([0.3, 2, 10, 50])
    np.testing.assert_allclose(
        np.interp(r, radii, mass), halo.enclosed_mass(r, params, context),
        rtol=1e-4 if halo.sidm() else 1e-5)
    step = 1e-5

    def potential(radius):
        return halo.potential(radius, np.zeros_like(radius), params, context)
    pull = (potential(r * np.exp(step)) - potential(r * np.exp(-step))) \
        / (2 * np.sinh(step) * r)
    np.testing.assert_allclose(
        pull, halo.vcirc2(r, params, context) / r,
        rtol=1e-5 if halo.sidm() else 1e-6)
    # 0 at infinity: far out, where the halo barely responds; from the
    # centre, that far out differs by the integral of the difference
    if at(halo.profile(), params).zero_at_infinity():
        far = np.array([1e4])
        assert potential(far)[0] == pytest.approx(
            spheroid(halo.profile()).potential(far, 0, params, context)[0],
            rel=1e-3)


def test_flat_sersic_spheroids_are_thin_disks():
    # Squashed to a sheet, a Sersic spheroid of index 1 is the thin
    # exponential disk of its mass and of the scale length re / b(1):
    # seen face-on, it is its profile at any axis ratio
    params = dict(log_m=10, re=3, n=1)
    flat = MassSpheroid('b', ProfileSersic(), ShapeFlattened())
    radius = np.array([0.5, 2, 5, 12, 30])
    np.testing.assert_allclose(
        flat.vcirc2(radius, params | dict(q=1e-6), CONTEXT),
        exponential_disk().vcirc2(
            radius, dict(log_m=10, rd=3 / sersic_b(1)), CONTEXT),
        rtol=1e-4)
    column = scipy.integrate.quad(
        lambda z: float(flat.density(2.0, z, params | dict(q=0.4), CONTEXT)),
        -np.inf, np.inf, epsrel=1e-10)[0]
    sphere = scipy.integrate.quad(
        lambda z: float(ProfileSersic().at(params).density(
            np.hypot(2.0, z))), -np.inf, np.inf,
        epsrel=1e-10)[0]
    assert column == pytest.approx(sphere, rel=1e-6)


def test_spheroid_shapes_load_and_dump():
    info = dict(
        type='spheroid', name='bulge', profile=dict(type='sersic'),
        shape=dict(type='flattened'))
    bulge = mass_component_parser.load(copy.deepcopy(info))
    assert mass_component_parser.dump(bulge) == info
    assert list(bulge.pdescs()) == ['log_m', 're', 'n', 'q']
    assert not bulge.spherical()
    assert Halo('halo', ProfileNFW()).spherical()


def test_halos_and_spheroids_take_their_own_profiles():
    # No NFW bulge, no Sersic halo
    with pytest.raises(ConfigError, match="unknown type 'nfw'"):
        mass_component_parser.load(
            dict(type='spheroid', name='b', profile=dict(type='nfw')))
    with pytest.raises(ConfigError, match="unknown type 'sersic'"):
        mass_component_parser.load(
            dict(type='halo', name='h', profile=dict(type='sersic')))
