"""
Tests for the halos: their masses and concentrations, and their
responses to the baryons (contraction, cores of self-interacting dark
matter).
"""

import copy
import dataclasses

import numpy as np
import pytest
import scipy.integrate

import gbkfit.cosmology
from gbkfit.model import galaxy_parser
from gbkfit.model.mass import (
    ContractionBlumenthal86, ContractionGnedin04, Halo, Overdensity,
    ProfileBurkert, ProfileDekelZhao, ProfileEinasto, ProfileNFW,
    ProfilePseudoIsothermal, ProfileZhao, ShapeFlattened,
    mass_component_parser)
from gbkfit.model.mass.responses import sidm_core
from gbkfit.params import ModelEvaluationError
from support.mass import (
    BARYONS, BARYON_VALUES, CONTEXT, DENSITY_200C, G, at, mass_model,
    responding_halo)


# A thin Gaussian ring of gas, of a hole within 5 kpc
RING = dict(type='disk', name='gas', surface=dict(type='gauss_ring'),
            vertical=dict(type='thin'))


RING_VALUES = dict(mass_gas_log_m=10, mass_gas_r_peak=8, mass_gas_fwhm=2)


def virial_radius(halo_mass, context):
    """
    The radius (kpc) within which the mean density of a halo of the mass
    halo_mass(r) (G M, of the radius) is 180 times the mean matter
    density of the context, by root finding.
    """
    target = 180 * context.omega_m * context.critical_density
    return scipy.optimize.brentq(
        lambda r: 3 * halo_mass(r) / (4 * np.pi * G * r ** 3) - target,
        1.0, 1e4, xtol=1e-12, rtol=1e-15)


def test_contracted_halos_keep_the_dark_matter_of_their_shells():
    # Within r, the dark matter the halo had within r', with r' M(r') /
    # (1 - f_b) = r (M(r') + M_b(r)) (in units of G: M = v^2 r of the
    # halo, and the mass of the baryons within the sphere; f_b the share
    # of the baryons within the virial radius, of 180 times the mean
    # matter density), against r' found by root finding at each radius
    model = mass_model(
        BARYONS + [responding_halo(contraction=dict(type='blumenthal86'))])
    params = BARYON_VALUES | dict(mass_halo_log_m=12, mass_halo_c=5)
    radius = np.array([0.5, 2, 5, 20, 100])
    parts = model.vcirc2_components(radius, params, CONTEXT)
    halo = Halo('h', ProfileNFW())

    def halo_mass(r):
        return float(halo.vcirc2(
            np.array([r]), dict(log_m=12, c=5), CONTEXT)[0]) * r
    r_vir = virial_radius(halo_mass, CONTEXT)

    def baryons_at(r):
        masses = model.enclosed_mass_components(
            np.array([r]), params, CONTEXT)
        return G * float(masses['stars'][0] + masses['bulge'][0])
    keep = 1 - baryons_at(r_vir) / (baryons_at(r_vir) + halo_mass(r_vir))
    assert 0.9 < keep < 1
    for r, v2 in zip(radius, parts['halo']):
        baryon = baryons_at(r)
        initial = scipy.optimize.brentq(
            lambda x: x * halo_mass(x) / keep - r * (halo_mass(x) + baryon),
            r, 1e4 * r, xtol=1e-14, rtol=1e-15)
        assert v2 == pytest.approx(halo_mass(initial) / r, rel=1e-9)


def test_contracted_halos_expand_about_holes_and_end_at_the_virial_radius():
    # Of baryons that hold less than their share within r (inside a
    # ring), the shells move out, r' < r, as the same equation gives;
    # beyond the virial radius, where f_b is not defined, the halo is as
    # before
    model = mass_model([RING, responding_halo(
        baryons=['gas'], contraction=dict(type='blumenthal86'))])
    params = RING_VALUES | dict(mass_halo_log_m=12, mass_halo_c=5)
    halo = Halo('h', ProfileNFW())

    def halo_mass(r):
        return float(halo.vcirc2(
            np.array([r]), dict(log_m=12, c=5), CONTEXT)[0]) * r
    r_vir = virial_radius(halo_mass, CONTEXT)

    def baryons_at(r):
        return G * float(model.enclosed_mass_components(
            np.array([r]), params, CONTEXT)['gas'][0])
    keep = 1 - baryons_at(r_vir) / (baryons_at(r_vir) + halo_mass(r_vir))
    radius = np.array([1, 3, 20, 1.5 * r_vir, 10 * r_vir])
    parts = model.vcirc2_components(radius, params, CONTEXT)
    for r, v2 in zip(radius, parts['halo']):
        if r >= r_vir:
            assert v2 == pytest.approx(halo_mass(r) / r, rel=1e-12)
            continue
        baryon = baryons_at(r)
        initial = scipy.optimize.brentq(
            lambda x: x * halo_mass(x) / keep - r * (halo_mass(x) + baryon),
            1e-3 * r, 1e4 * r, xtol=1e-14, rtol=1e-15)
        assert v2 == pytest.approx(halo_mass(initial) / r, rel=1e-9)
    assert parts['halo'][0] < halo_mass(1.0)


def test_dark_fractions_need_baryons_that_pull():
    # Inside a ring, its pull is outwards: no share of dark matter there
    model = mass_model([RING, dict(
        type='halo', name='halo', baryons=['gas'],
        profile=dict(type='nfw', parameterisation='dark_fraction_radius'))])
    params = RING_VALUES | dict(
        mass_halo_fdm=0.5, mass_halo_rfdm=2, mass_halo_rs=10)
    with pytest.raises(ModelEvaluationError, match="pull nothing inwards"):
        model.vcirc2(np.array([5.0]), params, CONTEXT)


@pytest.mark.parametrize('a0, w', [(0.85, 0.8), (1.6, 0.7)])
def test_gnedin_and_cautun_contractions(a0, w):
    # Gnedin et al. (2004; 2011, Eqs. 2 and 7): within R, the dark
    # matter the halo had within r', with r' M(r_bar') / (1 - f_b) =
    # R (M(r_bar') + M_b(R_bar)), r_bar = a0 r_vir (r / r_vir)^w (by
    # default 0.85 and 0.8), of the virial radius of their calibration
    # (180 times the mean matter density), for any parameterisation,
    # against r' found by root finding; by default, it contracts the
    # halo less than Blumenthal et al. Cautun et al. (2020): its
    # formula, of the baryon fraction of the context
    params = BARYON_VALUES | dict(
        mass_halo_log_m=12, mass_halo_c=5, mass_halo_a0=a0, mass_halo_w=w)
    radius = np.array([0.5, 2, 5, 20])
    context = dataclasses.replace(CONTEXT, baryon_fraction=0.16)
    models = {
        name: mass_model(BARYONS + [
            responding_halo(contraction=dict(type=name))])
        for name in ('blumenthal86', 'gnedin04', 'cautun20')}
    parts = {
        name: model.vcirc2_components(
            radius, {key: value for key, value in params.items()
                     if key in model.pdescs()}, context)
        for name, model in models.items()}
    halo, halo_params = Halo('h', ProfileNFW()), dict(log_m=12, c=5)

    def halo_mass(r):
        return float(halo.vcirc2(np.array([r]), halo_params, context)[0]) * r
    r_vir = virial_radius(halo_mass, context)

    def averaged(r):
        return a0 * r_vir * (r / r_vir) ** w

    def mass(r):
        return halo_mass(averaged(r))

    def baryons_at(r):
        masses = models['gnedin04'].enclosed_mass_components(
            np.array([r]), params, context)
        return G * float(masses['stars'][0] + masses['bulge'][0])
    keep = 1 - baryons_at(r_vir) / (baryons_at(r_vir) + halo_mass(r_vir))
    for R, v2 in zip(radius, parts['gnedin04']['halo']):
        baryon = baryons_at(averaged(R))
        initial = scipy.optimize.brentq(
            lambda x: x * mass(x) / keep - R * (mass(x) + baryon),
            R, 1e4 * R, xtol=1e-14, rtol=1e-15)
        assert v2 == pytest.approx(halo_mass(initial) / R, rel=1e-9)
    before = halo.vcirc2(radius, halo_params, context)
    if (a0, w) == (0.85, 0.8):
        assert np.all(before < parts['gnedin04']['halo'])
        assert np.all(
            parts['gnedin04']['halo'] < parts['blumenthal86']['halo'])
    baryons = np.array([baryons_at(R) for R in radius])
    eta = baryons / radius * 0.84 / (0.16 * before)
    np.testing.assert_allclose(
        parts['cautun20']['halo'],
        before * (0.45 + 0.38 * (eta + 1.16) ** 0.53), rtol=1e-10)
    # Of a cosmology of Omega_b: when the galaxy is planned
    galaxy = galaxy_parser.load(dict(
        mass=BARYONS + [responding_halo(contraction=dict(type='cautun20'))],
        distance=dict(type='parameter')))
    with pytest.raises(ValueError, match="take the cosmic baryon fraction"):
        galaxy.plan_stage(
            cosmology=gbkfit.cosmology.CosmologyFlatLambdaCDM(70, 0.3))
    # Any parameterisation: the virial radius is that of the profile
    Halo('h', ProfileNFW('density_radius'), baryons=['stars'],
         contraction=ContractionGnedin04())


@pytest.mark.parametrize('profile, parameterisation, given', [
    ('nfw', 'dark_fraction_concentration', dict(mass_halo_c=8)),
    ('burkert', 'dark_fraction_radius', dict(mass_halo_rs=6))])
@pytest.mark.parametrize(
    'responses', [{}, dict(contraction=dict(type='blumenthal86'))])
def test_dark_fractions_set_the_scale_of_the_halo(
        profile, parameterisation, given, responses):
    # The scale that gives the fraction: the mass of the halo at its
    # concentration, or its scale density at its scale radius, of the
    # halo after its contraction if it has one
    model = mass_model(BARYONS + [responding_halo(profile=dict(
        type=profile, parameterisation=parameterisation)) | responses])
    names = set(model.pdescs())
    assert {'mass_halo_fdm', 'mass_halo_rfdm'} <= names
    assert not {'mass_halo_log_m', 'mass_halo_log_rho'} & names
    params = BARYON_VALUES | given | dict(mass_halo_fdm=0.3, mass_halo_rfdm=5)
    parts = model.vcirc2_components(np.array([5.0]), params, CONTEXT)
    v2, baryon_v2 = parts['halo'][0], parts['stars'][0] + parts['bulge'][0]
    assert v2 / (v2 + baryon_v2) == pytest.approx(0.3, rel=1e-10)
    # Where no halo gives it, no model: a point fitters cannot
    # evaluate
    for fdm in (0.0, 1.0):
        with pytest.raises(ModelEvaluationError, match=r"within \(0, 1\)"):
            model.vcirc2(
                np.array([5.0]), params | dict(mass_halo_fdm=fdm), CONTEXT)


def test_responding_halos_are_checked(tmp_path):
    # Of baryons that give their masses within spheres: not those of
    # user components without a function of it, nor tables
    (tmp_path / 'curve.py').write_text(
        "def vcirc2(R, params):\n    return 100 * R\n")
    with pytest.raises(ValueError, match=r"\['mine'\] do not give them"):
        mass_model([
            dict(type='user', name='mine', file=str(tmp_path / 'curve.py'),
                 func='vcirc2'),
            responding_halo(
                baryons=['mine'], contraction=dict(type='blumenthal86'))])
    with pytest.raises(ValueError, match="a contraction needs the baryons"):
        Halo('h', ProfileNFW(), contraction=ContractionBlumenthal86())
    with pytest.raises(ValueError, match="a dark fraction needs the baryons"):
        Halo('h', ProfileNFW('dark_fraction_radius'))
    for options in (dict(baryons=['stars'],
                         contraction=ContractionBlumenthal86()),
                    dict(sidm=True)):
        with pytest.raises(ValueError, match="spherical shape"):
            Halo('h', ProfileNFW(), shape=ShapeFlattened(), **options)
    with pytest.raises(ValueError, match="does not have"):
        mass_model([responding_halo(contraction=dict(type='blumenthal86'))])
    with pytest.raises(ValueError, match="in a loop"):
        mass_model([
            responding_halo(name='a', baryons=['b'],
                            contraction=dict(type='blumenthal86')),
            responding_halo(name='b', baryons=['a'],
                            contraction=dict(type='blumenthal86'))])
    # Baryons that nothing uses
    with pytest.raises(ValueError, match="it has none of these"):
        Halo('h', ProfileNFW(), baryons=['stars'])

    class Clash(ContractionBlumenthal86):
        def pdescs(self):
            return dict(c=ProfileNFW().pdescs()['c'])
    with pytest.raises(ValueError, match=r"repeat: \['c'\]"):
        Halo('h', ProfileNFW(), baryons=['stars'], contraction=Clash())
    # SIDM of dark matter alone
    assert 'sigma_m' in Halo('h', ProfileNFW(), sidm=True).pdescs()
    info = responding_halo(
        profile=dict(type='nfw',
                     parameterisation='dark_fraction_concentration'),
        overdensity='200m', contraction=dict(type='gnedin04'), sidm=True)
    dumped = mass_component_parser.dump(
        mass_component_parser.load(copy.deepcopy(info)))
    assert dumped == info | dict(shape=dict(type='sphere'))
    assert mass_component_parser.dump(
        mass_component_parser.load(copy.deepcopy(dumped))) == dumped


# The units of the scattering of SIDM: cm^2/g in kpc^2/Msun, and km/s
# times Gyr in kpc
SIGMA_UNIT = 2.0883573729600e-10


TIME_UNIT = 1.0227121650456948


@pytest.mark.parametrize('profile, sigma_m, baryons', [
    (ProfileNFW, 1, []), (ProfileNFW, 1, BARYONS[:1]),
    # In a halo of a flat centre, a core over twice as hot as it
    (ProfileBurkert, 0.08, BARYONS)])
def test_sidm_cores(profile, sigma_m, baryons):
    # The isothermal core of SIDM (Jiang et al. 2023): at r1, one
    # scattering in the age, (4 / sqrt(pi)) rho v sigma_m age = 1 (rho
    # and the Jeans velocity dispersion v of the halo before, in the
    # potential of the halo and of the baryons); within, the isothermal
    # Jeans-Poisson equation (solved here by solve_ivp), of the density
    # and the mass of the halo before at r1; outside, the halo before
    halo = dict(type='halo', name='halo', profile=dict(type=profile.type()),
                baryons=[info['name'] for info in baryons], sidm=True)
    model = mass_model(baryons + [halo])
    params = BARYON_VALUES | dict(
        mass_halo_log_m=11, mass_halo_c=15, mass_halo_sigma_m=sigma_m,
        mass_halo_age=10)
    own = dict(log_m=11, c=15, sigma_m=sigma_m, age=10)
    before = Halo('h', profile())

    def halo_v2(r):
        return before.vcirc2(r, own, CONTEXT)

    def baryons_mass(r):
        if not baryons:
            return np.zeros_like(r)
        return mass_model(baryons).enclosed_mass(r, params, CONTEXT)

    def baryon_mass(r):
        return float(baryons_mass(np.array([r]))[0])

    core = sidm_core(halo_v2, baryons_mass, own)
    r1 = core.r1

    def mass(r, v2):
        return v2(np.array([r]))[0] * r / G

    density = at(profile(), own).density
    rho1 = density(np.array([r1]))[0]
    pressure = scipy.integrate.quad(
        lambda r: density(np.array([r]))[0] * G
        * (mass(r, halo_v2) + baryon_mass(r)) / r ** 2,
        r1, np.inf, epsrel=1e-10, limit=400)[0]
    scatterings = (4 / np.sqrt(np.pi) * rho1 * np.sqrt(pressure / rho1)
                   * sigma_m * SIGMA_UNIT * 10 * TIME_UNIT)
    assert scatterings == pytest.approx(1, rel=1e-3)

    def isothermal(r, state):
        y, m = state
        return [G * (m + baryon_mass(r)) / (r ** 2 * core.v0 ** 2),
                4 * np.pi * r ** 2 * core.rho0 * np.exp(-y)]

    start = 1e-4 * r1
    m0 = 4 * np.pi / 3 * core.rho0 * start ** 3
    radii = np.array([0.1, 0.5, 0.9]) * r1
    solution = scipy.integrate.solve_ivp(
        isothermal, (start, r1),
        [G * (m0 + baryon_mass(start)) / (2 * start * core.v0 ** 2), m0],
        t_eval=np.append(radii, r1), rtol=1e-11, atol=0)
    y, m = solution.y
    assert core.rho0 * np.exp(-y[-1]) == pytest.approx(rho1, rel=1e-4)
    assert m[-1] == pytest.approx(mass(r1, halo_v2), rel=1e-5)
    R = np.append(radii, [1.5 * r1, 3 * r1])
    v2 = model.vcirc2_components(R, params, CONTEXT)['halo']
    np.testing.assert_allclose(v2[:3], G * m[:3] / radii, rtol=1e-5)
    np.testing.assert_array_equal(v2[3:], halo_v2(R[3:]))
    without = model.vcirc2_components(
        R, params | dict(mass_halo_sigma_m=0), CONTEXT)['halo']
    np.testing.assert_array_equal(without, halo_v2(R))


@pytest.mark.parametrize('sigma_m, size', [(1, 0.0084), (10, 0.018)])
def test_sidm_cores_collapse_in_compact_galaxies(sigma_m, size):
    # In a halo of 1e11 Msun and c = 10, 10 Gyr old, that contracts, a
    # galaxy (a Hernquist sphere) of 0.02 of its mass has the core
    # collapse if its half-mass radius is below 0.0084 of the virial
    # radius for 1 cm^2/g, and 0.018 for 10: of the contraction of Jiang
    # et al. (2023; their code galhalo.py). They give about 0.01 and
    # 0.02 (Sect. 5.2), of a Dekel-Zhao halo fitted to the contracted
    # one
    halo = Halo('h', ProfileNFW(), overdensity='vir')
    own = dict(log_m=np.log10(0.98e11), c=10)
    r_vir = np.cbrt(
        1e11 / (4 * np.pi / 3 * Overdensity('vir').density(CONTEXT)))
    contraction = ContractionGnedin04()

    def core(half_mass_radius):
        a = half_mass_radius / (1 + np.sqrt(2))

        def baryons_mass(r):
            return 0.02e11 * r ** 2 / (r + a) ** 2

        def halo_v2(r):
            return contraction.vcirc2(
                r, lambda x: halo.vcirc2(x, own, CONTEXT), baryons_mass,
                dict(a0=0.85, w=0.8), CONTEXT)
        return sidm_core(halo_v2, baryons_mass, dict(sigma_m=sigma_m, age=10))
    assert core(1.1 * size * r_vir) is not None
    with pytest.raises(ModelEvaluationError, match="has collapsed"):
        core(0.9 * size * r_vir)


@pytest.mark.parametrize('profile', [
    'nfw', 'burkert', 'pseudo_isothermal'])
def test_sidm_halos_have_a_core_until_it_collapses(profile):
    # At every cross-section up to one, and at none above
    model = mass_model(BARYONS + [
        responding_halo(profile=dict(type=profile), sidm=True)])
    params = BARYON_VALUES | dict(
        mass_stars_log_m=11, mass_bulge_log_m=10.5, mass_halo_log_m=13,
        mass_halo_c=10, mass_halo_age=10)
    works = []
    for sigma_m in np.geomspace(0.03, 300, 20):
        try:
            model.vcirc2(
                np.array([2.0]), params | dict(mass_halo_sigma_m=sigma_m),
                CONTEXT)
            works.append(True)
        except ModelEvaluationError:
            works.append(False)
    assert works[0] and not works[-1]
    assert works == sorted(works, reverse=True)


HALOS = [
    ProfileNFW, ProfileBurkert, ProfilePseudoIsothermal, ProfileEinasto,
    ProfileZhao, ProfileDekelZhao]


SHAPES = dict(
    einasto=dict(alpha=0.17), zhao=dict(alpha=1, beta=3, gamma=1.3),
    dekel_zhao=dict(gamma=1))


@pytest.mark.parametrize('halo_class', HALOS)
@pytest.mark.parametrize('overdensity', ['200c', '500c', '200m', 'vir'])
def test_halos_have_their_mass_and_concentration(halo_class, overdensity):
    # The mean density within r_D is D rho_ref, the mass within it M_D,
    # and its velocity V_D: given by (M_D, c) or (V_D, c), a halo is the
    # same
    profile = halo_class('mass_concentration')
    halo = Halo('h', profile, overdensity=overdensity)
    shape = SHAPES.get(profile.type(), {})
    params = dict(log_m=12, c=9) | shape
    rho_s, r_s = profile.scales(
        params, Overdensity(overdensity).density(CONTEXT))
    r_d = 9 * r_s
    mass = 1e12
    reference = dict(
        c=CONTEXT.critical_density,
        m=CONTEXT.omega_m * CONTEXT.critical_density)
    if overdensity == 'vir':
        x = CONTEXT.omega_m - 1
        density = (18 * np.pi ** 2 + 82 * x - 39 * x ** 2) \
            * CONTEXT.critical_density
    else:
        density = float(overdensity[:-1]) * reference[overdensity[-1]]
    assert mass / (4 / 3 * np.pi * r_d ** 3) == pytest.approx(density)
    assert halo.enclosed_mass(r_d, params, CONTEXT) == pytest.approx(mass)
    by_velocity = Halo(
        'h', halo_class('velocity_concentration'), overdensity=overdensity)
    radius = np.array([0.5, 5, 50])
    np.testing.assert_allclose(
        by_velocity.vcirc2(
            radius, dict(v=np.sqrt(G * mass / r_d), c=9) | shape, CONTEXT),
        halo.vcirc2(radius, params, CONTEXT), rtol=1e-10)
    # An overdensity for every parameterisation
    assert Halo('h', halo_class('density_radius'), overdensity=overdensity
                ).overdensity().density(CONTEXT) == pytest.approx(density)


def test_dekel_zhao_has_the_slopes_of_its_shape():
    # Its logarithmic slope is (a + 3.5 x^(1/2)) / (1 + x^(1/2)): a at
    # the centre, -3.5 far out, and -2 at ((2 - a) / 1.5)^2 r_s
    params = dict(log_rho=7, rs=5, gamma=0.7)
    halo = at(ProfileDekelZhao('density_radius'), params)
    x = np.array([1e-6, 0.3, ((2 - 0.7) / 1.5) ** 2, 4, 1e6])
    step = 1e-5

    def log_density(r):
        return np.log(halo.density(r))
    slope = (log_density(5 * x * (1 + step))
             - log_density(5 * x * (1 - step))) \
        / (np.log1p(step) - np.log1p(-step))
    np.testing.assert_allclose(
        -slope, (0.7 + 3.5 * np.sqrt(x)) / (1 + np.sqrt(x)), rtol=1e-6)


def test_zhao_is_nfw_for_its_shape():
    radius = np.array([1e-3, 0.5, 5, 50, 500])
    np.testing.assert_allclose(
        Halo('h', ProfileZhao()).vcirc2(
            radius, dict(log_m=12, c=9, alpha=1, beta=3, gamma=1), CONTEXT),
        Halo('h', ProfileNFW()).vcirc2(
            radius, dict(log_m=12, c=9), CONTEXT),
        rtol=1e-10)


def test_halo_options_are_checked():
    with pytest.raises(ValueError, match="parameterisation: must be one of"):
        ProfileNFW(parameterisation='mass')
    with pytest.raises(ValueError, match="overdensity must be"):
        Halo('h', ProfileNFW(), overdensity='200x')
    # A dark fraction is the halo's to solve
    with pytest.raises(ValueError, match="solved for by its halo"):
        ProfileNFW('dark_fraction_radius').at(
            dict(fdm=0.5, rfdm=5, rs=10), DENSITY_200C)
