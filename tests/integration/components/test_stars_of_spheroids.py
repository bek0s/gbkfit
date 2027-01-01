"""
Tests for the stars of a spheroid as observations see them: by the
Jeans equations, by traits, and against an exact mock.
"""

import functools

import numpy as np
import pytest
import scipy.integrate
import scipy.interpolate
import scipy.special

from gbkfit.config import ConfigError
from gbkfit.constants import G
from gbkfit.grid import Coords, make_grid
from gbkfit.io import write_data
from gbkfit.model import (
    ContinuumTracer, DepthAxis, View, component_parser, galaxy_parser)
from gbkfit.model._component_plans import native_grid
from gbkfit.model.components.plan import SceneTarget
from gbkfit.model.scenes import IMAGE_SPECTRAL_AXIS
from support.models import evaluate_cases, group_plan
from support.orbit_mock.mocks import MockGalaxy
from support.orbit_mock.profiles import Hernquist
from support.spheroids import (
    DISTANCE, EQ37, GEOMETRY, JEANS_PROPERTIES, JEANS_SPHERICAL,
    JEANS_SPHEROID, LOG_M, SPHERICAL_PROPERTIES, STEP, S, hernquist_mge, image,
    jeans_galaxy, table_points)


def stars_cube(driver, spheroid):
    """
    A case of a spectral cube of the stars of a spheroid (the tracer
    losvd), of 32 by 32 pixels of 2 arcsec and 181 channels of 10 km/s,
    with a depth axis of voxels of 1 arcsec.
    """
    return dict(
        driver=dict(type=driver.type()),
        observation=dict(
            type='pixel_spectra', size=[32, 32], step=[2, 2],
            spectral=dict(size=181, step=10, convention='relativistic'),
            dtype='float64'),
        depth=dict(step=1), tracer=dict(type='losvd'),
        galaxy=dict(components=[spheroid], mass=[dict(
            type='point', name='bh')], distance=DISTANCE))


def test_a_cube_of_stars_sees_their_spherical_jeans_ellipsoid(
        driver):
    # The second moment of the spectrum of each line of sight (mean^2 +
    # sigma^2, of either sign of the axes) is that of the light-weighted
    # mean of <v_los>^2 + sigma_los^2 along it, of the tables (bilinear
    # in ln m and theta) and the velocity ellipsoid on spheres: <v_los>
    # = <v_phi> e_phi.n and sigma_los^2 = sum of sigma_k^2 (e_k.n)^2
    # over r, theta and phi, n = (0, sin i, cos i) in the frame of the
    # spheroid, whose x axis is the major axis of the sky (of posa 0,
    # along y); up to the channels (their width^2 / 12) and the pixels
    # (0.2% far out, 1.3% within 7 arcsec of the centre, whatever the
    # voxels in depth)
    q, incl = 0.6, 60.0
    spheroid = JEANS_SPHERICAL | dict(
        anisotropy=dict(type='formula', expr=EQ37))
    properties = SPHERICAL_PROPERTIES | dict(
        stars_q=[q], stars_ratio=0.8, stars_kappa=0.8, stars_vsys=0,
        stars_posa=0, stars_incl=incl)
    data, _ = evaluate_cases([stars_cube(driver, spheroid)], properties)
    cube = data[0]['spectra'].data
    tables = jeans_galaxy(spheroid).plan_stage().evaluate(
        properties).states[0]
    nm, nt = tables.sigma_r.shape
    axes = (tables.lnr_zero + tables.lnr_step * np.arange(nm),
            tables.theta_step * np.arange(nt))
    planes = [
        scipy.interpolate.RegularGridInterpolator(
            axes, plane, bounds_error=False, fill_value=None)
        for plane in tables.planes()]
    i = np.radians(incl)
    n = np.array([0, np.sin(i), np.cos(i)])
    s = np.linspace(-60, 60, 4801)
    velocity = (np.arange(181) - 90) * 10.0
    pixels = (np.arange(32) - 15.5) * 2
    for iy, ix in ((15, 19), (19, 15), (21, 21), (24, 17), (17, 26)):
        # posa 0: the major axis along y, the minor along -x
        a, b = pixels[iy], -pixels[ix]
        x, y, z = a + 0 * s, b * np.cos(i) + s * np.sin(i), \
            -b * np.sin(i) + s * np.cos(i)
        R, r = np.hypot(x, y), np.sqrt(x ** 2 + y ** 2 + z ** 2)
        nu = np.exp(-(R ** 2 + z ** 2 / q ** 2) / (2 * S ** 2))
        lnm = np.clip(np.log(r), axes[0][0], axes[0][-1])
        point = np.column_stack((lnm, np.arctan2(R, np.abs(z))))
        vphi, srad, sphi, spol = (plane(point) for plane in planes)
        phi, polar = np.arctan2(y, x), np.arctan2(R, z)
        e_r = np.stack((x, y, z)) / r
        e_t = np.stack((np.cos(polar) * np.cos(phi),
                        np.cos(polar) * np.sin(phi), -np.sin(polar)))
        e_p = np.stack((-np.sin(phi), np.cos(phi), 0 * phi))
        second = (vphi * (n @ e_p)) ** 2 + (srad * (n @ e_r)) ** 2 \
            + (spol * (n @ e_t)) ** 2 + (sphi * (n @ e_p)) ** 2
        expected = np.sum(nu * second) / np.sum(nu)
        spectrum = cube[:, iy, ix]
        moment = (spectrum * velocity ** 2).sum() / spectrum.sum() \
            - 10.0 ** 2 / 12
        assert moment == pytest.approx(expected, rel=2e-2)


def test_an_isotropic_jeans_cube_is_that_of_both_alignments(
        driver):
    # Of a meridional velocity ellipsoid that is round, sigma_r =
    # sigma_theta = sigma_R = sigma_z: the same model on spheres and on
    # cylinders, flattened, here without rotation
    velocity = (np.arange(181) - 90) * 10.0
    moments = []
    for alignment, anisotropy in (('cylindrical', dict(stars_beta_z=0.0)),
                                  ('spherical', dict(stars_gamma=0.0))):
        properties = {
            name: value for name, value in JEANS_PROPERTIES.items()
            if name != 'stars_beta_z'} | anisotropy | dict(
            stars_q=[0.6], stars_vsys=0, stars_posa=0, stars_kappa=0.0)
        spheroid = JEANS_SPHEROID | dict(alignment=alignment)
        data, _ = evaluate_cases([stars_cube(driver, spheroid)], properties)
        cube = data[0]['spectra'].data[:, 12:28, 12:28]
        moments.append(
            np.einsum('z,zyx->yx', velocity ** 2, cube) / cube.sum(axis=0))
    np.testing.assert_allclose(moments[1], moments[0], rtol=1e-2)


def test_float32_stars_keep_their_dispersion_at_a_large_vsys(
        driver):
    # In float32, the square of a vsys = cz of 15000 km/s would cancel
    # the dispersion, if any moment of the velocities was about 0
    properties = JEANS_PROPERTIES | dict(stars_vsys=15000)
    spheroid = dict(JEANS_SPHEROID)
    cubes = []
    for dtype in ('float32', 'float64'):
        case = stars_cube(driver, spheroid)
        case['observation'] |= dict(dtype=dtype)
        case['observation']['spectral'] |= dict(rval=15000)
        data, _ = evaluate_cases([case], properties)
        cubes.append(data[0]['spectra'].data[:, 14:18, 14:18])
    # The cubes have the light of each pixel: their channels are about
    # vsys
    assert all(np.all(cube.sum(axis=0) > 0) for cube in cubes)
    velocity = 15000 + (np.arange(181) - 90) * 10.0

    def dispersion(cube):
        weights = cube / cube.sum(axis=0)
        mean = np.einsum('z,zyx->yx', velocity, weights)
        return np.sqrt(np.einsum(
            'zyx,zyx->yx', (velocity[:, None, None] - mean) ** 2, weights))
    np.testing.assert_allclose(
        dispersion(cubes[0]), dispersion(cubes[1]), atol=0.01)


def test_the_stars_of_a_cube_have_the_moments_of_their_jeans_equations(
        driver):
    # Each line of sight of the round Gaussian around a point mass
    # (isotropic, no rotation): its mean velocity vsys, and its
    # dispersion that of the light-weighted mean of sigma^2 along it
    # (int nu sigma^2 dz / int nu dz, with nu sigma^2 = G M [nu / r -
    # sqrt(pi / 2) / s erfc(r / (sqrt(2) s))]), up to the channels
    # (their width^2 / 12) and the voxels
    properties = JEANS_PROPERTIES | dict(stars_vsys=0)
    spheroid = dict(JEANS_SPHEROID)
    data, _ = evaluate_cases([stars_cube(driver, spheroid)], properties)
    cube = data[0]['spectra'].data
    velocity = (np.arange(181) - 90) * 10.0
    pixels = (np.arange(32) - 15.5) * 2
    galaxy = jeans_galaxy()
    kpc = galaxy.plan_stage().mass(properties).context.kpc_per_arcsec
    s, gm = S * kpc, G * 10 ** LOG_M
    for ix in (19, 21, 24, 27):
        spectrum = cube[:, 15, ix]
        total = spectrum.sum()
        mean = (spectrum * velocity).sum() / total
        variance = (spectrum * (velocity - mean) ** 2).sum() / total \
            - 10.0 ** 2 / 12
        R = np.hypot(pixels[ix], pixels[15]) * kpc

        def nu(z):
            return np.exp(-(R ** 2 + z ** 2) / (2 * s ** 2))

        def nu_sigma2(z):
            r = np.hypot(R, z)
            return gm * (nu(z) / r - np.sqrt(np.pi / 2) / s
                         * scipy.special.erfc(r / (np.sqrt(2) * s)))
        expected = scipy.integrate.quad(nu_sigma2, 0, np.inf)[0] \
            / scipy.integrate.quad(nu, 0, np.inf)[0]
        assert mean == pytest.approx(0, abs=0.05)
        assert np.sqrt(variance) == pytest.approx(
            np.sqrt(expected), rel=5e-3)


@pytest.mark.parametrize('change, message', [
    # A cube sees the stars only when it traces their velocities
    (dict(tracer=None), "it sees none"),
    # All of them: a spheroid without traits is an error, as its light
    # would be left out of their velocities
    (dict(kinematics=None), "has no kinematics"),
])
def test_what_sees_the_stars_of_a_spheroid(driver, change, message):
    spheroid = dict(JEANS_SPHEROID)
    if 'kinematics' in change:
        spheroid['type'] = 'continuum_spheroid'
        del spheroid['alignment']

    case = stars_cube(driver, spheroid)
    if 'tracer' in change:
        del case['tracer']
    properties = {
        name: value for name, value in JEANS_PROPERTIES.items()
        if 'kinematics' not in change
        or name not in ('stars_vsys', 'stars_beta_z', 'stars_kappa')}
    with pytest.raises(ValueError, match=message):
        evaluate_cases([case], properties)


@pytest.mark.parametrize('component, message', [
    # The velocities of the stars are those of all their light: a disk
    # without kinematics, or a point without them, is an error
    (dict(type='continuum_thin_disk', rnodes=[0, 5, 10],
          rptraits=dict(type='exponential')), "has no kinematics"),
    (dict(type='continuum_point'), "has no kinematics"),
])
def test_a_cube_of_stars_refuses_stars_that_do_not_move(
        driver, component, message):
    # Stars without velocities have none to place in its channels: a
    # disk without kinematics gave an all-zero model, a point a
    # KeyError
    with pytest.raises(ValueError, match=message):
        group_plan([stars_cube(driver, component)])


def test_an_image_sees_the_stars_of_a_spheroid(driver):
    # As band light: its projection, without a depth axis
    spheroid = dict(JEANS_SPHEROID)
    case = image(driver, spheroid, 'float64')
    case['galaxy'] |= dict(
        mass=[dict(type='point', name='bh')], distance=DISTANCE)
    data, _ = evaluate_cases([case], JEANS_PROPERTIES)
    # The light of the Gaussian within the image, 64 pixels wide
    flux = data[0]['brightness'].data.sum() * STEP ** 2
    within = scipy.special.erf(64 * STEP / 2 / (np.sqrt(2) * S)) ** 2
    assert flux == pytest.approx(2 * np.pi * S ** 2 * within, rel=1e-3)


def test_an_image_takes_no_motion_of_a_spheroid(driver):
    # On voxels too, its plan evaluates the light without the Jeans
    # tables, which only a spectral cube needs. The Gaussian of stars
    # has the surface brightness 1 at its centre
    grid = native_grid(
        driver, np.float64, make_grid((32, 32)), IMAGE_SPECTRAL_AXIS,
        DepthAxis(40, 2, -39))
    plan = component_parser.load(JEANS_SPHEROID).plan(
        SceneTarget(
            driver, None, IMAGE_SPECTRAL_AXIS, np.dtype('float64'),
            View(False, ContinuumTracer()), None, None),
        True, None, 0.0)
    image = driver.mem_alloc_d((32, 32), 'float64')
    driver.mem_fill(image, 0)
    params = {
        name.removeprefix('stars_'): value
        for name, value in JEANS_PROPERTIES.items()}
    plan.evaluate_emission(params, grid, dict(image=image), None, state=None)
    assert driver.mem_copy_d2h(image).max() == pytest.approx(1, abs=0.01)


# A round Gaussian of stars of the kinematics of traits: a uniform
# rotation of 100 km/s around the axis that falls with the height
# (exponentially, of the scale height 4 arcsec), and the dispersions 30,
# 50 and 70 km/s along R, phi and z
TRAITS_SPHEROID = dict(
    type='continuum_spheroid', name='stars', rmax=30,
    profile=dict(type='mge', ngauss=1),
    vptraits=dict(type='uniform', direction='tan'),
    vhtraits=dict(type='exponential'),
    dptraits=[
        dict(type='uniform', direction=direction)
        for direction in ('rad', 'tan', 'ver')])


TRAITS_PROPERTIES = {
    f'stars_{name}': value for name, value in GEOMETRY.items()} | dict(
    stars_vsys=20, stars_i0=[1], stars_sigma=[8], stars_q=[1],
    stars_vpt_vt=100, stars_vht_s=4, stars_dpt_a=30, stars_dpt2_a=50,
    stars_dpt3_a=70)


def spheroid_frame(grid_data, xpos, ypos, posa, incl):
    """
    The position of each voxel of an extra output on a 3d grid in the
    frame of a spheroid of the given centre and axis (see the cones'
    cone_frame): x along the major axis, y towards the far side, and z
    along the axis.
    """
    coords = grid_data.coords
    depth, y, x = np.meshgrid(*(
        coords.rval[axis] * (axis == 2)
        + (np.arange(size) - coords.rpix[axis]) * coords.step[axis]
        for axis, size in zip((2, 1, 0), grid_data.data.shape)),
        indexing='ij')
    p, i = np.radians(posa), np.radians(incl)
    x, y = x - xpos, y - ypos
    major = -x * np.sin(p) + y * np.cos(p)
    far = -x * np.cos(p) - y * np.sin(p)
    return (
        major,
        far * np.cos(i) + depth * np.sin(i),
        -far * np.sin(i) + depth * np.cos(i))


def test_the_stars_move_as_their_traits(driver):
    # At each voxel, vsys plus the rotation on the line of sight, 100
    # exp(-|z| / 4) cos(theta) sin(incl) (on cylinders), and the
    # dispersion of the velocity ellipsoid aligned with spheres on it:
    # the line of sight (0, sin(incl), cos(incl)) along the spherical
    # radius, the azimuth and the polar angle p; but in the voxels near
    # the centre, which hold their means
    case = stars_cube(driver, TRAITS_SPHEROID)
    case['galaxy'] = dict(components=[case['galaxy']['components'][0]])
    _, extra = evaluate_cases([case], TRAITS_PROPERTIES)
    vdata = extra.get('vdata', component='stars')
    ddata = extra.get('ddata', component='stars')
    x, y, z = spheroid_frame(vdata, **GEOMETRY)
    theta = np.arctan2(y, x)
    incl = np.radians(GEOMETRY['incl'])
    velocity = 20 + 100 * np.exp(-np.abs(z) / 4) * np.cos(theta) \
        * np.sin(incl)
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    sin_p, cos_p = np.hypot(x, y) / r, z / r
    along_r = sin_p * np.sin(theta) * np.sin(incl) + cos_p * np.cos(incl)
    along_p = cos_p * np.sin(theta) * np.sin(incl) - sin_p * np.cos(incl)
    dispersion = np.sqrt(
        (30 * along_r) ** 2 + (50 * np.cos(theta) * np.sin(incl)) ** 2
        + (70 * along_p) ** 2)
    on = np.isfinite(vdata.data) & (r > 9)
    assert on.sum() > 1000
    np.testing.assert_allclose(vdata.data[on], velocity[on], atol=1e-3)
    np.testing.assert_allclose(ddata.data[on], dispersion[on], atol=1e-3)


def test_the_dispersion_of_a_spheroid_of_traits_is_on_spheres(
        driver):
    # An isotropic dispersion trait of the radius, 80 exp(-r / 6), is of
    # the spherical radius r at each voxel (not of the distance from the
    # axis), and a spheroid takes no height traits for it
    spheroid = TRAITS_SPHEROID | dict(dptraits=dict(type='exponential'))
    case = stars_cube(driver, spheroid)
    case['galaxy'] = dict(components=[case['galaxy']['components'][0]])
    properties = {
        name: value for name, value in TRAITS_PROPERTIES.items()
        if not name.startswith('stars_dpt')} | dict(
        stars_dpt_a=80, stars_dpt_s=6)
    _, extra = evaluate_cases([case], properties)
    ddata = extra.get('ddata', component='stars')
    x, y, z = spheroid_frame(ddata, **GEOMETRY)
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    on = np.isfinite(ddata.data) & (r > 9)
    assert on.sum() > 1000
    np.testing.assert_allclose(
        ddata.data[on], 80 * np.exp(-r[on] / 6), rtol=1e-4)
    with pytest.raises((ConfigError, ValueError), match='dhtraits'):
        component_parser.load(
            spheroid | dict(dhtraits=dict(type='exponential')))


def test_a_spheroid_of_traits_round_trips():
    # It moves without mass: its galaxy has none
    galaxy = galaxy_parser.load(dict(components=[TRAITS_SPHEROID]))
    assert set(galaxy.pdescs()) == set(TRAITS_PROPERTIES)
    assert galaxy_parser.load(galaxy.dump()).dump() == galaxy.dump()


def test_the_stars_of_bins_have_the_gauss_hermite_moments_of_their_traits(
        driver, tmp_path):
    # The kinematics of the stars in Voronoi bins as pPXF gives them:
    # stars of a uniform dispersion of 80 km/s and no rotation have a
    # Gaussian distribution of velocities everywhere, so each bin has V
    # the velocity c ln D of vsys = 1000 km/s (D its relativistic
    # Doppler factor; the convention log, 1.7 km/s from the optical c
    # (D - 1)), sigma 80 km/s (with the channels of 10 km/s, sqrt(80^2 +
    # 10^2 / 12)), and h3 = h4 = 0
    pixels = (np.arange(32) - 15.5) * 2
    x, y = np.meshgrid(pixels, pixels)
    index = np.where(
        np.hypot(x, y) < 20, (x > 0) + 2 * (y > 0) + 4 * (np.hypot(x, y) > 8),
        -1)
    write_data(
        str(tmp_path / 'bins.fits'), index,
        Coords((2, 2), (15.5, 15.5), (0, 0), 0))
    spheroid = TRAITS_SPHEROID | dict(
        vptraits=dict(type='uniform', direction='tan'), vhtraits=None,
        dptraits=dict(type='uniform'))
    case = stars_cube(driver, spheroid)
    case['galaxy'] = dict(components=[spheroid])
    case['observation'] = dict(
        type='region_moments',
        regions=dict(type='bins', file=str(tmp_path / 'bins.fits')),
        orders=[0, 1, 2, 3, 4], method='gauss_hermite',
        spectral=dict(size=81, step=10, rval=1000, convention='log'),
        psf=dict(type='gauss', sigma=3), dtype='float64')
    properties = {
        f'stars_{name}': value for name, value in GEOMETRY.items()} | dict(
        stars_vsys=1000, stars_i0=[1], stars_sigma=[8], stars_q=[1],
        stars_vpt_vt=0, stars_dpt_a=80)
    data, _ = evaluate_cases([case], properties)
    moments = data[0]
    c = 299792.458
    assert moments['moment1'].data.shape == (8,)
    np.testing.assert_allclose(
        moments['moment1'].data, c * np.arctanh(1000 / c), atol=0.02)
    np.testing.assert_allclose(
        moments['moment2'].data, np.sqrt(80 ** 2 + 10 ** 2 / 12), rtol=1e-3)
    np.testing.assert_allclose(moments['h3'].data, 0, atol=1e-3)
    np.testing.assert_allclose(moments['h4'].data, 0, atol=1e-3)


# The exact mock of the Schwarzschild proof of concept (orbit_mock): a
# sphere of Hernquist light of the scale radius 1 kpc, of a
# mass-to-light ratio of 4 and a black hole of 5e8 Msun, its stars
# isotropic, of the distribution function of Eddington's formula, at
# 10 Mpc (its kpc per arcsec HERNQUIST_KPC)
HERNQUIST_A = 1.0


HERNQUIST_LIGHT = 1e10


HERNQUIST_UPSILON = 4.0


HERNQUIST_BH = 5e8


HERNQUIST_DISTANCE = 10


HERNQUIST_KPC = HERNQUIST_DISTANCE * 1e3 * np.pi / 648000


@functools.cache
def hernquist_mock():
    """
    The exact mock (its tables of its distribution function made once).
    """
    return MockGalaxy(
        Hernquist(HERNQUIST_LIGHT, HERNQUIST_A), HERNQUIST_UPSILON,
        HERNQUIST_BH)


def hernquist_galaxy():
    """
    The spheroid of the stars of the exact mock, of isotropic Jeans
    kinematics (beta_z = 0, kappa = 0) and an MGE of its light, in the
    gravity of its Hernquist mass (a Zhao profile) and its black hole;
    its galaxy and the values of its parameters.
    """
    a = HERNQUIST_A / HERNQUIST_KPC
    sigma, i0 = hernquist_mge(a)
    spheroid = dict(
        type='continuum_jeans_spheroid', name='stars', rmax=30 * a,
        profile=dict(type='mge', ngauss=len(i0)),
        alignment='cylindrical')
    galaxy = dict(
        components=[spheroid],
        mass=[dict(type='halo', name='light', profile=dict(
                   type='zhao', parameterisation='density_radius')),
              dict(type='point', name='bh')],
        distance=DISTANCE)
    properties = dict(
        stars_xpos=0, stars_ypos=0, stars_posa=0, stars_incl=60,
        stars_vsys=0, distance=HERNQUIST_DISTANCE, stars_i0=list(i0),
        stars_sigma=list(sigma), stars_q=[1.0] * len(i0), stars_beta_z=0,
        stars_kappa=0,
        mass_light_log_rho=np.log10(
            HERNQUIST_UPSILON * HERNQUIST_LIGHT
            / (2 * np.pi * HERNQUIST_A ** 3)),
        mass_light_rs=HERNQUIST_A, mass_light_alpha=1.0,
        mass_light_beta=4.0, mass_light_gamma=1.0,
        mass_bh_log_m=np.log10(HERNQUIST_BH))
    return galaxy, properties


def test_the_jeans_tables_of_the_exact_mock_are_its_dispersion():
    # The dispersion of its distribution function (isotropic: along
    # every direction), at every 8th radius and height of the tables
    # from 2e-3 to 5 kpc (to the MGE and the tables)
    galaxy, properties = hernquist_galaxy()
    tables = galaxy_parser.load(galaxy).plan_stage().evaluate(
        properties).states[0]
    R, z = table_points(tables)
    r = np.hypot(R, z)[::8, ::8] * HERNQUIST_KPC
    within = (r > 2e-3 * HERNQUIST_A) & (r < 5 * HERNQUIST_A)
    assert within.sum() > 30
    exact = hernquist_mock().dispersion(r[within])
    for sigma in (tables.sigma_r, tables.sigma_phi, tables.sigma_z):
        np.testing.assert_allclose(
            sigma[::8, ::8][within], exact, rtol=2e-4)


def test_the_stars_of_a_cube_have_the_second_moments_of_the_exact_mock(
        driver):
    # The second moment of the spectrum of each line of sight (but those
    # of the centre) is that of the distribution of the velocities of
    # the mock on it, to the voxels. Its Gauss-Hermite series is not:
    # Jeans kinematics take a Gaussian distribution of velocities at
    # each point (here h4 is about 0.01, where the mock's is about
    # -0.02, and the dispersion of the series 5% below the mock's)
    galaxy, properties = hernquist_galaxy()
    case = stars_cube(driver, galaxy['components'][0])
    case['galaxy'] = galaxy
    case['depth'] = dict(step=2)
    data, _ = evaluate_cases([case], properties)
    cube = data[0]['spectra'].data
    velocity = (np.arange(181) - 90) * 10.0
    exact = np.linspace(-1500, 1500, 3001)
    pixels = (np.arange(32) - 15.5) * 2
    for iy, ix in ((15, 18), (15, 23), (15, 31), (25, 25), (31, 31)):
        spectrum = cube[:, iy, ix]
        second = (spectrum * velocity ** 2).sum() / spectrum.sum() \
            - 10.0 ** 2 / 12
        losvd = hernquist_mock().losvd(
            [np.hypot(pixels[ix], pixels[iy]) * HERNQUIST_KPC], exact)[0]
        expected = np.trapezoid(losvd * exact ** 2, exact) \
            / np.trapezoid(losvd, exact)
        assert np.sqrt(second) == pytest.approx(np.sqrt(expected), rel=6e-4)
