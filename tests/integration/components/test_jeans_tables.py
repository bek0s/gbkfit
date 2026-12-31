"""
Tests for the tables of the Jeans equations of spheroids (cylindrical
and spherical), against exact solutions.
"""

import numpy as np
import pytest
import scipy.integrate
import scipy.interpolate
import scipy.special

from gbkfit.constants import G
from gbkfit.math.curves import sersic_b
from gbkfit.model import component_parser, galaxy_parser
from gbkfit.model.components.light_profiles import LightMGE, LightNodewise
from gbkfit.model.components.spheroids import (
    _jeans, _jeans_cyl, _jeans_march, _jeans_spectral, _jeans_sph,
    _jeans_unsolved)
from gbkfit.model.components.spheroids._jeans_cyl import CylindricalJeans
from gbkfit.params import ModelEvaluationError
from support.spheroids import (
    DISTANCE, EQ37, JEANS_PROPERTIES, JEANS_SPHERICAL, JEANS_SPHEROID, LOG_M,
    SPHERICAL_PROPERTIES, S, jeans_galaxy, table_points)


# Of the tables made here: stars seen edge-on, all with a solution
INCL = 90.0
LIMIT = _jeans_unsolved.UnsolvedLimit(1.0, 0.0)


def gaussian_sigma(r, s):
    """
    The exact sigma (km/s) at r (kpc) of a Gaussian (s, kpc) above.
    """
    return np.sqrt(G * 10 ** LOG_M * (
        1 / r - np.sqrt(np.pi / 2) / s * np.exp(r ** 2 / (2 * s ** 2))
        * scipy.special.erfc(r / (np.sqrt(2) * s))))


def test_the_jeans_tables_of_a_gaussian_around_a_point_mass_are_exact():
    galaxy = jeans_galaxy()
    state = galaxy.plan_stage().evaluate(JEANS_PROPERTIES)
    tables = state.states[0]
    kpc = state.mass.context.kpc_per_arcsec
    R, z = table_points(tables)
    r = np.hypot(R, z) * kpc
    exact = gaussian_sigma(r, S * kpc)
    within = r < 3 * S * kpc
    for sigma in (tables.sigma_z, tables.sigma_r, tables.sigma_phi):
        np.testing.assert_allclose(sigma[within], exact[within], rtol=3e-3)
    assert not tables.vphi.any()


def test_the_jeans_tables_take_a_mass_disk_far_from_it():
    # The Jeans integrals reach 100 rmax from the plane (here 480 kpc),
    # beyond the tables of the forces of a mass disk (5 outer radii: 200
    # kpc for rd = 1 kpc), where its far field pulls: before, they
    # raised. (A disk of 1e8 Msun: from 1e8.5 on, the round isotropic
    # stars have no Jeans solution near its plane, <v_phi^2> < 0 where
    # they are bright, an error.)
    disk = dict(
        type='disk', name='disk', surface=dict(type='exponential'),
        vertical=dict(type='thin'))
    spheroid = JEANS_SPHEROID | dict(rmax=100)
    properties = JEANS_PROPERTIES | dict(mass_disk_log_m=8, mass_disk_rd=1)
    with_disk = galaxy_parser.load(dict(
        components=[spheroid], mass=[dict(type='point', name='bh'), disk],
        distance=DISTANCE)).plan_stage().evaluate(properties).states[0]
    alone = jeans_galaxy(spheroid).plan_stage().evaluate(
        JEANS_PROPERTIES).states[0]
    assert np.all(with_disk.sigma_z > alone.sigma_z)


def test_jeans_stars_without_a_solution_where_they_are_bright_raise():
    # Round isotropic stars over a thin disk of 1e10 Msun: <v_phi^2> < 0
    # at a fifth of their peak; their NaN tables were scored as a model
    # without values
    disk = dict(
        type='disk', name='disk', surface=dict(type='exponential'),
        vertical=dict(type='thin'))
    galaxy = galaxy_parser.load(dict(
        components=[JEANS_SPHEROID],
        mass=[dict(type='point', name='bh'), disk], distance=DISTANCE))
    with pytest.raises(ModelEvaluationError, match='no solution'):
        galaxy.plan_stage().evaluate(
            JEANS_PROPERTIES | dict(mass_disk_log_m=10, mass_disk_rd=1))


def test_stars_without_a_solution_have_no_azimuthal_motion():
    # <v_phi^2> < 0, or not a number, at the last points
    vphi, sphi = _jeans.split_rotation(
        np.array([9.0, 1.0, -4.0, np.nan]), np.array([5.0, 1.0, 1.0, 1.0]),
        1.0)
    np.testing.assert_allclose(vphi, [2, 0, 0, 0])
    np.testing.assert_allclose(sphi, [5 ** 0.5, 1, 0, 0])


def unsolved_of_a_halo(where, incl, radius, limit=1.0, density=None):
    """
    The stars without a solution of a sphere of 100 arcsec of the given
    density of r (r^-2 by default), those where the function where of
    (R, z) says, seen at the inclination incl, within radius on the sky.
    """
    step = np.log(1e4) / 255
    R = 100 * np.exp(-step * np.arange(256)[::-1])
    r = np.hypot(R[:, None], R)
    return _jeans_unsolved.unsolved_stars(
        r ** -2 if density is None else density(r),
        np.where(where(R[:, None], R), -1.0, 1.0), r, R[-1],
        lambda *points: [np.log(x / R[0]) / step for x in points],
        incl, _jeans_unsolved.UnsolvedLimit(radius, limit), 'test')


@pytest.mark.parametrize('incl', [0, 50, 90])
@pytest.mark.parametrize('radius', [2, 10, 19])
def test_the_light_of_far_stars_without_a_solution_is_that_seen(incl, radius):
    # Beyond 20 arcsec: the light of a line of sight is the integral of
    # 1 / (radius^2 + depth^2), of the most at the edge of the data
    stars = unsolved_of_a_halo(
        lambda R, z: np.hypot(R, z) > 20, incl, radius)
    whole, near = (
        np.arctan(np.sqrt(r ** 2 - radius ** 2) / radius) for r in (100, 20))
    assert stars.light == pytest.approx(1 - near / whole, abs=0.02)
    assert stars.nearest == pytest.approx(20, rel=0.05)


def test_a_centre_without_a_solution_does_not_hide_in_the_whole_light():
    # 1% of the light of the sphere, and nearly all that of its centre
    def centre(R, z):
        return np.hypot(R, z) < 1
    assert unsolved_of_a_halo(centre, 60, 10).light > 0.95
    with pytest.raises(ModelEvaluationError, match='no solution'):
        unsolved_of_a_halo(centre, 60, 10, limit=0.9)


def test_stars_without_a_solution_are_seen_at_the_inclination():
    # Those above 20 arcsec from the midplane: on no line of sight below
    # them edge-on, on all of them face-on
    def above(R, z):
        return z > 20
    assert unsolved_of_a_halo(above, 90, 15) is None
    assert unsolved_of_a_halo(above, 90, 40).light == pytest.approx(1)
    assert unsolved_of_a_halo(above, 0, 15).light == pytest.approx(
        1 - np.arctan(20 / 15) / np.arctan(100 / 15), abs=0.02)


def test_light_too_faint_to_see_needs_no_solution():
    def far(R, z):
        return np.hypot(R, z) > 20
    for sigma, seen in (20, True), (3, False):
        stars = unsolved_of_a_halo(
            far, 60, 100, density=lambda r: np.exp(-(r / sigma) ** 2 / 2))
        assert (stars is not None) == seen


@pytest.mark.parametrize('alignment', ['spherical', 'cylindrical'])
def test_stars_without_a_solution_are_warned_of(alignment):
    # Round stars over a thin disk, let through whatever their share
    def tables(**options):
        disk = dict(
            type='disk', name='disk', surface=dict(type='exponential'),
            vertical=dict(type='thin'))
        properties = JEANS_PROPERTIES | dict(
            mass_disk_log_m=10, mass_disk_rd=1)
        if alignment == 'spherical':
            properties['stars_gamma'] = 0
            del properties['stars_beta_z']
        return galaxy_parser.load(dict(
            components=[JEANS_SPHEROID | dict(alignment=alignment) | options],
            mass=[dict(type='point', name='bh'), disk],
            distance=DISTANCE)).plan_stage().evaluate(properties).states[0]
    state = tables(unsolved_light=0.999, solved_radius=10)
    share = state.unsolved.light
    assert 0 < share < 0.999
    assert all(np.isfinite(plane).all() for plane in state.planes())
    assert list(state.warnings()) == ['unsolved_light']
    with pytest.raises(ModelEvaluationError, match='no solution'):
        tables(unsolved_light=share * 0.99, solved_radius=10)
    # Fewer of them on the lines of sight near the centre
    near = tables(unsolved_light=0.999, solved_radius=0.1).unsolved
    assert near.light < share and near.nearest == state.unsolved.nearest


def test_the_radius_of_a_solution_is_within_the_spheroid():
    config = JEANS_SPHEROID | dict(solved_radius=30)
    assert component_parser.dump(
        component_parser.load(config))['solved_radius'] == 30
    with pytest.raises(ValueError, match='ends at rmax'):
        component_parser.load(JEANS_SPHEROID | dict(
            solved_radius=2 * JEANS_SPHEROID['rmax']))


def test_the_jeans_equations_have_no_solution_at_beta_z_1():
    # sigma_R^2 = sigma_z^2 / (1 - beta_z): no model there, a point
    # that fitters cannot evaluate, not a ZeroDivisionError
    with pytest.raises(ModelEvaluationError, match="no solution at beta_z"):
        jeans_galaxy().plan_stage().evaluate(
            JEANS_PROPERTIES | dict(stars_beta_z=1.0))


def test_the_jeans_tables_of_a_rotating_flattened_spheroid():
    # The Jeans equations at a few points, by adaptive quadrature: nu
    # sigma_z^2 = int_z^inf nu G M z' / r'^3 dz', and R d(nu
    # sigma_z^2)/dR by central differences of it
    q, beta_z, kappa = 0.6, 0.3, 0.8
    properties = JEANS_PROPERTIES | dict(
        stars_q=[q], stars_beta_z=beta_z, stars_kappa=kappa)
    state = jeans_galaxy().plan_stage().evaluate(properties)
    tables = state.states[0]
    k = state.mass.context.kpc_per_arcsec
    gm = G * 10 ** LOG_M
    s = S * k

    def nu(R, z):
        return np.exp(-(R ** 2 + z ** 2 / q ** 2) / (2 * s ** 2))

    def nu_sz2(R, z):
        return scipy.integrate.quad(
            lambda x: nu(R, x) * gm * x / np.hypot(R, x) ** 3, z, np.inf,
            epsrel=1e-12, limit=200)[0]
    # Where R << z, near the point mass, it cannot rotate so: there its
    # rotation is 0, and sigma_phi^2 = <v_phi^2>
    R, z = table_points(tables)
    b = 1 / (1 - beta_z)
    points = (20, 40), (40, 10), (40, 40), (50, 30), (55, 52)
    expected, still = [], []
    for i, j in points:
        Rk, zk = R[i, j] * k, z[i, j] * k
        h = 1e-4 * Rk
        p = nu_sz2(Rk, zk)
        dp = Rk * (nu_sz2(Rk + h, zk) - nu_sz2(Rk - h, zk)) / (2 * h)
        vphi2 = (b * (dp + p) + Rk * nu(Rk, zk) * gm * Rk
                 / np.hypot(Rk, zk) ** 3) / nu(Rk, zk)
        sz2 = p / nu(Rk, zk)
        rotation = vphi2 - b * sz2
        vphi = kappa * np.sqrt(max(rotation, 0.0))
        still.append(rotation < 0)
        expected.append((
            vphi, np.sqrt(b * sz2), np.sqrt(vphi2 - vphi ** 2),
            np.sqrt(sz2)))
    index = tuple(np.transpose(points))
    model = np.transpose([
        tables.vphi[index], tables.sigma_r[index],
        tables.sigma_phi[index], tables.sigma_z[index]])
    assert any(still)
    np.testing.assert_allclose(model, expected, rtol=3e-3)


@pytest.mark.parametrize('kappa', [3.0, -3.0])
def test_a_jeans_rotation_beyond_the_motion_of_the_stars_is_capped(kappa):
    # From kappa about 1.15 on, sigma_phi^2 was negative where rotation
    # dominates, and the whole model NaN
    properties = JEANS_PROPERTIES | dict(
        stars_q=[0.6], stars_beta_z=0.3, stars_kappa=kappa)
    tables = jeans_galaxy().plan_stage().evaluate(properties).states[0]
    speed = np.hypot(tables.vphi, tables.sigma_phi)
    assert np.isfinite(speed).all()
    # All the motion is rotation where capped, of the sign of kappa
    capped = (tables.sigma_phi == 0) & (tables.vphi != 0)
    assert capped.any()
    assert (np.sign(tables.vphi[capped]) == np.sign(kappa)).all()


def spherical_points(tables):
    """
    The spherical radii (arcsec) and polar angles (radians) of the nodes
    of spherical Jeans tables.
    """
    nr, nt = tables.sigma_r.shape
    return np.meshgrid(
        np.exp(tables.lnr_zero + tables.lnr_step * np.arange(nr)),
        tables.theta_step * np.arange(nt), indexing='ij')


def anisotropic_tables(gamma, kappa, q=0.6, ratio=0.8):
    """
    The spherical Jeans tables of the Gaussian flattened to q, of the
    anisotropy EQ37 of ratio, and gamma and kappa.
    """
    spheroid = JEANS_SPHERICAL | dict(
        anisotropy=dict(type='formula', expr=EQ37))
    properties = SPHERICAL_PROPERTIES | dict(
        stars_q=[q], stars_ratio=ratio, stars_gamma=gamma,
        stars_kappa=kappa)
    return jeans_galaxy(spheroid).plan_stage().evaluate(
        properties).states[0]


def test_the_spherical_jeans_tables_of_a_gaussian_around_a_point_mass():
    # Isotropic and round: as on cylinders, exact
    state = jeans_galaxy(JEANS_SPHERICAL).plan_stage().evaluate(
        SPHERICAL_PROPERTIES)
    tables = state.states[0]
    assert tables.spherical()
    kpc = state.mass.context.kpc_per_arcsec
    r, _ = spherical_points(tables)
    exact = gaussian_sigma(r * kpc, S * kpc)
    # Of the spectral solver of C26: smooth light
    within = r < 3 * S
    for sigma in (tables.sigma_r, tables.sigma_phi, tables.sigma_theta):
        np.testing.assert_allclose(sigma[within], exact[within], rtol=1e-3)
    assert not tables.vphi.any()


class _PowerLight:
    """A flattened power law of light, nu = m^-g (see SpheroidLight)."""

    def __init__(self, g, q):
        self.g, self.q = g, q

    def __call__(self, R, z):
        m = np.sqrt(R ** 2 + z ** 2 / self.q ** 2)
        slope = -self.g * m ** (-self.g - 1)
        return m ** -self.g, slope * R / m, slope * z / (self.q ** 2 * m)

    def extent(self):
        return np.inf


class _Kepler:
    """The forces of a point mass of G M = 1e4 (km/s)^2 kpc."""
    GM = 1e4

    def forces(self, R, z):
        r3 = (R ** 2 + z ** 2) ** 1.5
        return -self.GM * R / r3, -self.GM * z / r3


@pytest.mark.parametrize('solver, rtol', [
    ('spectral', 3e-4), ('march', 5e-3)])
@pytest.mark.parametrize('g, q, beta', [
    (1.5, 0.6, 0.2), (1.5, 0.6, -0.3), (1.0, 0.4, 0.4), (1.8, 0.9, 0.0)])
def test_the_spherical_jeans_tables_of_power_laws_are_exact(
        g, q, beta, solver, rtol):
    # A flattened power law of light around a point mass, of a constant
    # beta (curved characteristics, but where beta = 0): the exact
    # solution of C26 App B (eqs 58-60), <v_r^2> = v_c^2 (1 - w)^(g / 2)
    # / (2 - 2 beta) B_w(zeta, 1 - g / 2) / w^zeta, w = (1 - q^2)
    # sin^2(theta), zeta = (g - 2 beta + 1) / (2 - 2 beta), and
    # <v_phi^2> = (beta - g) <v_r^2> + v_c^2 (all of it the dispersion:
    # kappa = 0), within half the radius of the tables, by each solver:
    # the spectral one of C26 (as JamPy), and the integral along the
    # characteristics (the light beyond 100 times the radius left out)
    make = dict(spectral=_jeans_spectral.spectral_groundwork,
                march=_jeans_march.march_groundwork)[solver]
    groundwork = make(_PowerLight(g, q), 10.0, _Kepler(), 1.0)
    tables = _jeans_sph.spherical_tables(
        groundwork, lambda r, theta: np.full(np.shape(r), beta), 0.0, 0.0,
        INCL, LIMIT, 'test')
    r, theta = spherical_points(tables)
    vc2 = _Kepler.GM / r
    w = (1 - q ** 2) * np.sin(theta) ** 2
    zeta = (g - 2 * beta + 1) / (2 - 2 * beta)
    b = 1 - g / 2
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(
            w > 0, scipy.special.betainc(zeta, b, w)
            * scipy.special.beta(zeta, b) / w ** zeta, 1 / zeta)
    exact = vc2 * (1 - w) ** (g / 2) / (2 - 2 * beta) * ratio
    within = r < 5
    np.testing.assert_allclose(
        tables.sigma_r[within] ** 2, exact[within], rtol=rtol)
    np.testing.assert_allclose(
        tables.sigma_phi[within] ** 2, ((beta - g) * exact + vc2)[within],
        rtol=rtol)


def test_the_spectral_jeans_tables_of_a_flattened_light_span_its_axis():
    # The grid of the spectral solver ends where the light is lit at
    # every polar angle: a flattened light is faintest on its axis,
    # which ends first (here at 3.4 arcsec, within rmax; the grid used
    # to end where any angle was lit, and its axis had no light). An
    # isotropic velocity ellipsoid is the same aligned with spheres or
    # with cylinders: the tables agree with the cylindrical ones on the
    # midplane, within half of the grid
    light = LightMGE(1).light(dict(i0=[1.0], sigma=[1.0], q=[0.3]), 1.0)
    groundwork = _jeans_spectral.spectral_groundwork(
        light, 20.0, _Kepler(), 1.0)
    r_out = np.exp(groundwork.lnr_max)
    assert r_out < 20
    tables = _jeans_sph.spherical_tables(
        groundwork, lambda r, theta: np.zeros(np.shape(r)), 0.0, 0.0,
        INCL, LIMIT, 'test')
    cylinders = _jeans_cyl.cylindrical_tables(
        dict(beta_z=0.0, kappa=0.0, incl=INCL),
        _jeans_cyl.cylindrical_groundwork(light, 20.0, _Kepler(), 1.0), LIMIT)
    R = np.geomspace(0.05, r_out / 2, 20)
    np.testing.assert_allclose(
        tables.midplane(R)[1], cylinders.midplane(R)[1], rtol=0.01)


def test_the_march_jeans_tables_have_motion_where_the_light_ends():
    # A light given at nodes ends at its last node: the slopes of the
    # pressure at its last lit points are one-sided (they used to take
    # the unlit points beyond, and leave those points still); an
    # isotropic model has sigma_phi = sigma_r there, as everywhere
    profile = LightNodewise().on_nodes(np.array([0.0, 1, 2, 3, 4]), 'linear')
    light = profile.light(dict(i=[1.0, 0.6, 0.3, 0.1]), 0.7)
    groundwork = _jeans_march.march_groundwork(light, 6.0, _Kepler(), 1.0)
    tables = _jeans_sph.spherical_tables(
        groundwork, lambda r, theta: np.zeros(np.shape(r)), 0.0, 0.0,
        INCL, LIMIT, 'test')
    nu = groundwork.nu[:groundwork.ninner + 1:_jeans_march._SUB]
    lit = nu > np.finfo(np.float32).eps * nu.max()
    assert np.all(tables.sigma_phi[lit] > 0)
    assert np.all(tables.sigma_r[lit] > 0)


def test_the_cylindrical_anisotropy_is_below_1():
    # sigma_R^2 = sigma_z^2 / (1 - beta_z): no model at beta_z = 1
    valid = CylindricalJeans(10.0).pdescs()['beta_z'].valid_range()
    assert valid.contains(0.999) and not valid.contains(1)


def test_the_solver_of_the_spherical_jeans_tables_is_that_of_the_light():
    # The spectral one of C26 for light that goes on at every radius,
    # the integral along the characteristics for light that ends, at
    # nodes
    class _Ending(_PowerLight):
        def extent(self):
            return 10.0
    assert isinstance(_jeans_sph.spherical_groundwork(
        _PowerLight(1.5, 0.6), 10.0, _Kepler(), 1.0),
        _jeans_spectral.SpectralGroundwork)
    assert isinstance(_jeans_sph.spherical_groundwork(
        _Ending(1.5, 0.6), 10.0, _Kepler(), 1.0), _jeans_march.MarchGroundwork)


def test_the_spherical_jeans_tables_of_a_flattened_anisotropic_spheroid():
    # sigma_theta^2 = (1 - beta) sigma_r^2 of the formula; <v_phi> =
    # kappa (<v_phi^2> - (1 - gamma) sigma_r^2)^(1/2) where it is real
    # and not capped; and the second moments, <v_phi^2> = <v_phi>^2 +
    # sigma_phi^2, those of the Jeans equations, whatever gamma and
    # kappa
    tables = anisotropic_tables(0.0, 0.8)
    r, theta = spherical_points(tables)
    beta = 1 - 0.8 ** (-2 * np.cos(2 * theta))
    lit = tables.sigma_r > 0
    np.testing.assert_allclose(
        tables.sigma_theta[lit] ** 2, (1 - beta[lit]) * tables.sigma_r[lit] ** 2,
        rtol=1e-12)
    vphi2 = tables.vphi ** 2 + tables.sigma_phi ** 2
    other = anisotropic_tables(0.5, 0.3)
    np.testing.assert_allclose(
        other.vphi ** 2 + other.sigma_phi ** 2, vphi2, rtol=1e-9, atol=1e-9)
    rotation = vphi2 - tables.sigma_r ** 2
    split = (rotation > 0) & (tables.sigma_phi > 0)
    assert split.sum() > 100
    np.testing.assert_allclose(
        tables.vphi[split], 0.8 * np.sqrt(rotation[split]), rtol=1e-9)
    # The round-off of the rotation of other's split, where its
    # sigma_phi is 0.5 sigma_r^2 below vphi2
    rotation = vphi2 - 0.5 * other.sigma_r ** 2
    split = (rotation > 0) & (other.sigma_phi > 0)
    np.testing.assert_allclose(
        other.vphi[split], 0.3 * np.sqrt(rotation[split]), rtol=1e-9)


def test_the_spherical_jeans_tables_converge_with_the_solver_grid():
    # The default collocation grid of the spectral solver against one
    # twice as fine, inside the light: to about 1e-3
    coarse = anisotropic_tables(0.0, 0.8)
    grid = _jeans_spectral._NRAD, _jeans_spectral._NANG
    try:
        _jeans_spectral._NRAD, _jeans_spectral._NANG = 2 * grid[0], \
            2 * grid[1]
        fine = anisotropic_tables(0.0, 0.8)
    finally:
        _jeans_spectral._NRAD, _jeans_spectral._NANG = grid
    r, _ = spherical_points(coarse)
    within = (r > 1e-2 * S) & (r < 3 * S)
    for name in ('sigma_r', 'sigma_phi', 'sigma_theta'):
        np.testing.assert_allclose(
            getattr(coarse, name)[within], getattr(fine, name)[within],
            rtol=1e-3)


def test_the_spherical_jeans_tables_of_light_at_nodes_are_those_of_cylinders(
        ):
    # Beta = 0: a round meridional velocity ellipsoid, the same model
    # on spheres and on cylinders; of a flattened Sersic given at 40
    # nodes, up to its last, where its light ends, as the spectral
    # solver of C26 could not take: bumps in the slope of its density,
    # at each node
    ie, re, n = 2.0, 1.5, 2.0
    nodes = np.concatenate([[0], np.geomspace(0.05, 12, 40)])
    b = sersic_b(n)
    brightness = ie * np.exp(-b * ((nodes / re) ** (1 / n) - 1))
    tables = {}
    for alignment, anisotropy in (('cylindrical', dict(stars_beta_z=0.0)),
                                  ('spherical', dict(stars_gamma=0.0))):
        spheroid = dict(
            type='continuum_jeans_spheroid', name='stars', rmax=12,
            profile=dict(type='nodewise'), shape=dict(type='flattened'),
            rnodes=nodes.tolist(), interp='pchip', alignment=alignment)
        properties = dict(
            stars_xpos=0, stars_ypos=0, stars_posa=0, stars_incl=60,
            stars_vsys=0, stars_i=brightness[:-1].tolist(), stars_q=0.7,
            stars_kappa=0.0, mass_bh_log_m=9, distance=10) | anisotropy
        tables[alignment] = jeans_galaxy(spheroid).plan_stage().evaluate(
            properties).states[0]
    cylinders, spheres = tables['cylindrical'], tables['spherical']
    r, theta = spherical_points(spheres)
    R, z = r * np.sin(theta), r * np.cos(theta)
    m = np.hypot(R, z / 0.7)
    # Within 0.75 of where the light ends, beyond which it is below
    # 1e-6 of its peak and both are coarse: up to 7% of sigma_phi at the
    # midplane; and off the axis, where the cylinders take no |z| of 0
    nr, nz = cylinders.sigma_r.shape
    axes = (cylinders.lnr_zero + cylinders.lnr_step * np.arange(nr),
            cylinders.lnz_zero + cylinders.lnz_step * np.arange(nz))
    within = (r > 0.1) & (m < 0.75 * 12) & (theta > 0.05) \
        & (np.log(z) > axes[1][0]) & (np.log(R) < axes[0][-1])
    points = np.column_stack((np.log(R[within]), np.log(z[within])))
    for spherical, cylindrical in (('sigma_r', 'sigma_r'),
                                   ('sigma_theta', 'sigma_z'),
                                   ('sigma_phi', 'sigma_phi')):
        expected = scipy.interpolate.RegularGridInterpolator(
            axes, getattr(cylinders, cylindrical))(points)
        values = getattr(spheres, spherical)[within]
        # Two numerical solutions, each to about 1e-3, with a few
        # points of up to 6e-2 near where the light ends, as coarse in
        # both
        assert np.median(np.abs(values / expected - 1)) < 2e-3
        np.testing.assert_allclose(values, expected, rtol=6e-2)


@pytest.mark.parametrize('changes, message', [
    (dict(alignment='cylindrical',
          anisotropy=dict(type='formula', expr='beta')),
     "anisotropy: this is the anisotropy of a velocity ellipsoid aligned "
     "with spheres"),
    (dict(anisotropy=dict(type='formula', expr='1 - (')),
     "the anisotropy formula '1 - \\(' is not valid"),
    (dict(anisotropy=dict(type='formula', expr='np.load(r)')),
     "is not valid"),
    # Its parameters are its own: not those of the profile
    (dict(anisotropy=dict(type='formula', expr='sigma')),
     "have the names of others of it: sigma"),
])
def test_the_anisotropy_of_a_spherical_jeans_spheroid_is_checked(
        changes, message):
    with pytest.raises(ValueError, match=message):
        component_parser.load(JEANS_SPHERICAL | changes)


def test_the_anisotropy_of_a_spherical_jeans_spheroid_has_parameters():
    spheroid = component_parser.load(JEANS_SPHERICAL | dict(
        anisotropy=dict(type='formula', expr=EQ37)))
    assert {'ratio', 'gamma', 'kappa'} <= set(spheroid.pdescs())
    assert 'beta_z' not in spheroid.pdescs()
    assert spheroid.param_owners()['ratio'] == ('anisotropy',)
    dumped = component_parser.dump(spheroid)
    assert dumped['alignment'] == 'spherical'
    assert dumped['anisotropy'] == dict(type='formula', expr=EQ37)
    assert component_parser.dump(component_parser.load(dumped)) == dumped
    # Isotropic without one, cylindrical of beta_z
    assert set(component_parser.load(JEANS_SPHERICAL).pdescs()) \
        >= {'gamma', 'kappa'}
    assert 'beta_z' in component_parser.load(JEANS_SPHEROID).pdescs()


def test_spherical_jeans_stars_have_no_solution_where_beta_is_1():
    with pytest.raises(ModelEvaluationError, match="not below 1"):
        anisotropic_tables(0.0, 0.8, ratio=0.0)


def test_the_profiles_of_a_spherical_jeans_spheroid_are_at_its_midplane():
    # Its dispersion along R, phi and z at the midplane: sigma_r,
    # sigma_phi and sigma_theta there
    spheroid = JEANS_SPHERICAL | dict(
        anisotropy=dict(type='formula', expr=EQ37))
    galaxy = jeans_galaxy(spheroid)
    properties = SPHERICAL_PROPERTIES | dict(
        stars_q=[0.6], stars_ratio=0.8, stars_kappa=0.8)
    tables = galaxy.plan_stage().evaluate(properties).states[0]
    profiles = galaxy.components()[0].profiles(None)
    R = np.exp(tables.lnr_zero + tables.lnr_step * np.arange(10, 40, 5))
    for direction, plane in (('rad', tables.sigma_r),
                             ('tan', tables.sigma_phi),
                             ('ver', tables.sigma_theta)):
        np.testing.assert_allclose(
            profiles.dispersion(properties, tables, R, direction),
            plane[10:40:5, -1], rtol=1e-12)
    np.testing.assert_allclose(
        profiles.speed(properties, tables, R, 'tan'),
        tables.vphi[10:40:5, -1], rtol=1e-12)
