"""
Tests for the bars (Bar). Of the thick ones, their light against the
exact projection of an ellipsoid, the outline of GALFIT and a sum along
the line of sight; one as wide as it is long against a spheroid; the
motion of their stars, its pattern speed and its continuity; and the
gravity of a mass that follows one, against that of an ellipsoid. Of the
thin ones, one as wide as it is long against a thin disk, one against a
thick one of next to no height, their motion where their plane is, and
the gravity of a mass that follows one.
"""

import copy

import numpy as np
import pytest
import scipy.integrate
import scipy.optimize

from gbkfit.config import ConfigError
from gbkfit.driver import DriverHost
from gbkfit.math.curves import Ferrers, Sersic
from gbkfit.model import Additive, component_parser, galaxy_parser
from gbkfit.model.components.curves import ferrers
from gbkfit.model.components.light_profiles import light_profile_parser
from gbkfit.model.mass.spherical import curve_sphere


GEOMETRY = dict(xpos=1.5, ypos=-1, posa=30, incl=60)
AZIM = 40

# The pixels of the images, in arcsec, and the distance from the centre
# beyond which one holds the light at its centre (see test_peaks)
STEP = 0.5
AWAY = 5 * np.hypot(STEP, STEP)

BAR = dict(
    type='continuum_thick_bar', profile=dict(type='ferrers'), rmax=14)
THIN = BAR | dict(type='continuum_thin_bar')
OVAL = dict(i0=2, rout=9, b=2, p=0.4, q=0.3)
BOXY = OVAL | dict(c0=1.5)
MOTION = dict(
    vptraits=dict(type='tanh', direction='tan'),
    vhtraits=dict(type='exponential'),
    dptraits=[dict(type='uniform', direction=direction)
              for direction in ('along', 'across', 'ver')])
MOTION_VALUES = dict(
    vsys=20, omega=7, vpt_vt=90, vpt_rt=3, vht_s=4, dpt_a=30, dpt2_a=50,
    dpt3_a=70)


def image(driver, component, size=64, dtype='float64', step=0.125):
    """
    A case of an image of a component, with the given step of its depth
    axis, if it has one.
    """
    return dict(
        driver=dict(type=driver.type()),
        observation=dict(
            type='pixel_brightness', size=[size, size], step=[STEP, STEP],
            dtype=dtype),
        depth=dict(step=step), galaxy=dict(components=[component]))


def cube(driver, component):
    """A case of a spectral cube of the stars of a component."""
    return dict(
        driver=dict(type=driver.type()),
        observation=dict(
            type='pixel_spectra', size=[40, 40], step=[STEP, STEP],
            spectral=dict(size=121, step=10, convention='relativistic'),
            dtype='float64'),
        depth=dict(step=STEP), tracer=dict(type='losvd'),
        galaxy=dict(components=[component]))


def bar_axes(posa, incl, azim):
    """
    The axes of a bar (along it, across it and that of its plane) as
    vectors of the sky: x, y and the line of sight, from the viewer.
    """
    p, i, a = np.radians([posa, incl, azim])
    major = np.array([-np.sin(p), np.cos(p), 0])
    far = np.array([-np.cos(p) * np.cos(i), -np.sin(p) * np.cos(i),
                    np.sin(i)])
    axis = np.array([np.cos(p) * np.sin(i), np.sin(p) * np.sin(i),
                     np.cos(i)])
    return np.array([
        major * np.cos(a) + far * np.sin(a),
        -major * np.sin(a) + far * np.cos(a), axis])


def sky(size=64):
    """The positions of the pixels of an image from the centre."""
    pixels = (np.arange(size) - (size - 1) / 2) * STEP
    y, x = np.meshgrid(pixels, pixels, indexing='ij')
    return x - GEOMETRY['xpos'], y - GEOMETRY['ypos']


def outline(x, y, p, c):
    """The radius s of the outline of a bar at points of its plane."""
    return (np.abs(x) ** c + np.abs(y / p) ** c) ** (1 / c)


@pytest.mark.parametrize('profile, params', [
    (dict(type='sersic'), dict(ie=2, re=3, n=2)),
    (dict(type='ferrers'), dict(i0=2, rout=9, b=2)),
    (dict(type='nodewise'), dict(i=[3, 2, 0.5]))])
@pytest.mark.parametrize('evaluation', ['plane', 'depth'])
def test_a_bar_as_wide_as_it_is_long_is_a_spheroid(
        driver, evaluate_cases, force_evaluation, profile, params,
        evaluation):
    nodes = dict(rnodes=[0, 3, 7, 14]) \
        if profile['type'] == 'nodewise' else {}
    bar = BAR | dict(profile=profile) | nodes
    spheroid = bar | dict(
        type='continuum_spheroid', shape=dict(type='flattened'))
    force_evaluation(evaluation)
    values = GEOMETRY | params | dict(q=0.4)
    (expected,), _ = evaluate_cases([image(driver, spheroid)], values)
    (actual,), _ = evaluate_cases(
        [image(driver, bar)], values | dict(p=1, azim=AZIM))
    expected = expected['brightness'].data
    np.testing.assert_allclose(
        actual['brightness'].data, expected, rtol=1e-9,
        atol=1e-9 * expected.max())


def test_a_round_bar_moves_as_a_spheroid(driver, evaluate_cases):
    # Of the same traits: its stream along its circles is a rotation,
    # and so is its pattern speed, of a solid body
    motion = MOTION | dict(dptraits=dict(type='exponential'))
    bar = BAR | motion
    spheroid = bar | dict(
        type='continuum_spheroid', shape=dict(type='flattened'))
    values = GEOMETRY | dict(
        i0=2, rout=9, b=2, q=0.4, vsys=20, vpt_vt=90, vpt_rt=3, vht_s=4,
        dpt_a=60, dpt_s=8)
    (expected,), _ = evaluate_cases([cube(driver, spheroid)], values)
    (actual,), _ = evaluate_cases(
        [cube(driver, bar)], values | dict(p=1, azim=AZIM, omega=0))
    expected = expected['spectra'].data
    np.testing.assert_allclose(
        actual['spectra'].data, expected, atol=1e-9 * expected.max())
    solid = dict(vptraits=dict(type='lramp', direction='tan'))
    del spheroid['vhtraits'], bar['vhtraits']
    values = {k: v for k, v in values.items() if k != 'vht_s'}
    (expected,), _ = evaluate_cases(
        [cube(driver, spheroid | solid)],
        values | dict(vpt_vt=700, vpt_rt=100))
    (actual,), _ = evaluate_cases(
        [cube(driver, bar | solid)],
        values | dict(p=1, azim=AZIM, omega=7, vpt_vt=0, vpt_rt=100))
    expected = expected['spectra'].data
    np.testing.assert_allclose(
        actual['spectra'].data, expected, atol=1e-9 * expected.max())


@pytest.mark.parametrize('profile, params, curve', [
    (dict(type='sersic'), dict(ie=2, re=3, n=1.5),
     lambda m: 2 * np.exp(Sersic(1.5).log_value(m / 3))),
    (dict(type='ferrers'), dict(i0=2, rout=9, b=2),
     lambda m: 2 * np.exp(Ferrers(9, 2).log_value(m)))])
def test_an_oval_bar_is_the_projection_of_an_ellipsoid(
        driver, evaluate_cases, profile, params, curve):
    # An ellipsoid x . A x = m^2 projects to the ellipse of the Schur
    # complement of A of the line of sight, B - b b^T / A_zz, and its
    # light on the line of sight is S(m) / (q sqrt(A_zz))
    p, q = 0.4, 0.3
    (data,), _ = evaluate_cases(
        [image(driver, BAR | dict(profile=profile))],
        GEOMETRY | params | dict(azim=AZIM, p=p, q=q))
    axes = bar_axes(GEOMETRY['posa'], GEOMETRY['incl'], AZIM)
    matrix = axes.T @ np.diag([1, p ** -2, q ** -2]) @ axes
    seen = matrix[:2, :2] - np.outer(matrix[:2, 2], matrix[:2, 2]) \
        / matrix[2, 2]
    points = np.stack(sky())
    m = np.sqrt(np.einsum('iyx,ij,jyx->yx', points, seen, points))
    expected = curve(m) / (q * np.sqrt(matrix[2, 2]))
    away = np.hypot(*points) > AWAY
    np.testing.assert_allclose(
        data['brightness'].data[away], expected[away], rtol=1e-9,
        atol=1e-12)


@pytest.mark.parametrize('c0', [-0.6, 0, 1.2, 3])
def test_a_boxy_bar_seen_face_on_is_that_of_galfit(
        driver, evaluate_cases, c0):
    # Of the radius (|x|^(c0 + 2) + |y / p|^(c0 + 2))^(1 / (c0 + 2))
    face_on = GEOMETRY | dict(incl=0)
    (data,), _ = evaluate_cases(
        [image(driver, BAR | dict(shape=dict(type='boxy')))],
        face_on | BOXY | dict(c0=c0, azim=AZIM))
    along, across, _ = bar_axes(face_on['posa'], 0, AZIM)
    x, y = sky()
    s = outline(along[0] * x + along[1] * y, across[0] * x + across[1] * y,
                0.4, c0 + 2)
    expected = 2 * np.maximum(1 - (s / 9) ** 2, 0) ** 2
    away = np.hypot(x, y) > AWAY
    np.testing.assert_allclose(
        data['brightness'].data[away], expected[away], atol=2e-3)


@pytest.mark.parametrize('profile, params', [
    (dict(type='sersic'), dict(ie=2, re=2.5, n=2.5)),
    (dict(type='ferrers'), dict(i0=2, rout=9, b=1.5)),
    (dict(type='nodewise'), dict(i=[3, 2, 0.5]))])
def test_a_boxy_bar_is_its_density_along_the_line_of_sight(
        driver, evaluate_cases, profile, params):
    nodes = dict(rnodes=[0, 2, 5, 14]) \
        if profile['type'] == 'nodewise' else {}
    bar = BAR | dict(profile=profile, shape=dict(type='boxy')) | nodes
    shape = dict(p=0.4, q=0.3, c0=1.5)
    (data,), _ = evaluate_cases(
        [image(driver, bar)], GEOMETRY | params | shape | dict(azim=AZIM))
    data = data['brightness'].data
    axes = bar_axes(GEOMETRY['posa'], GEOMETRY['incl'], AZIM)
    made = light_profile_parser.load(profile)
    if nodes:
        made = made.on_nodes(np.array(nodes['rnodes'], float), 'linear')
    light = made.light(params, 0.3)
    x, y = sky()
    for row, column in ((23, 40), (30, 43), (37, 27), (22, 34), (35, 41)):
        assert np.hypot(x[row, column], y[row, column]) > AWAY
        point = np.array([x[row, column], y[row, column], 0])

        def density(t):
            a, b, z = axes @ (point + np.array([0, 0, t]))
            s = np.atleast_1d(outline(a, b, 0.4, 3.5))
            return float(light(s, np.atleast_1d(z))[0][0])
        expected = scipy.integrate.quad(
            density, -40, 40, limit=2000, epsrel=1e-7,
            points=np.linspace(-15, 15, 31))[0]
        assert data[row, column] == pytest.approx(
            expected, rel=4e-3, abs=1e-4)


@pytest.mark.parametrize('shape', ['oval', 'boxy'])
def test_the_voxels_of_a_bar_project_to_its_image(
        driver, evaluate_cases, force_evaluation, shape):
    bar = BAR | dict(shape=dict(type=shape))
    values = GEOMETRY | (OVAL if shape == 'oval' else BOXY) \
        | dict(azim=AZIM)
    (flat,), _ = evaluate_cases([image(driver, bar)], values)
    force_evaluation('depth')
    (grid,), _ = evaluate_cases([image(driver, bar)], values)
    flat, grid = flat['brightness'].data, grid['brightness'].data
    np.testing.assert_allclose(grid, flat, atol=3e-3 * flat.max())


def test_how_deep_the_light_of_a_bar_is_along_the_line_of_sight():
    # Its surface density over its density where that is largest: of an
    # oval of the density (1 - m^2)^(3 / 2) at the middle of its face,
    # and seen from its side and from its end
    bar = component_parser.load(BAR | dict(rmax=9))
    ratios = {}
    for name, incl, azim in (
            ('face', 0, 0), ('side', 90, 0), ('end', 90, 90)):
        ratios[name] = bar.light_depth(
            GEOMETRY | OVAL | dict(incl=incl, azim=azim))
    assert ratios['side'] / ratios['face'] == pytest.approx(0.4 / 0.3)
    assert ratios['end'] / ratios['face'] == pytest.approx(1 / 0.3)
    # At the radius r of half its light, the density on the line of
    # sight falls as (1 - x^2)^(3 / 2), whose integral is 3 pi / 8, to
    # x = 1 at the edge
    r = scipy.optimize.brentq(
        lambda r: curve_sphere(Ferrers(9, 2)).mass(r) - 0.5, 1, 8)
    assert ratios['face'] == pytest.approx(
        0.3 * 3 * np.pi / 8 * np.sqrt(81 - r * r))


@pytest.mark.parametrize('shape', ['oval', 'boxy'])
def test_the_flux_of_a_bar_is_the_same_from_every_side(
        driver, evaluate_cases, shape):
    bar = BAR | dict(shape=dict(type=shape))
    values = GEOMETRY | (OVAL if shape == 'oval' else BOXY)
    flux = component_parser.load(bar).flux(values, None)
    for incl, azim in ((0, 0), (45, 20), (80, 70), (90, 90), (130, 0)):
        (data,), _ = evaluate_cases([image(driver, bar)], values | dict(
            incl=incl, azim=azim))
        assert data['brightness'].data.sum() * STEP ** 2 \
            == pytest.approx(flux, rel=3e-3)


@pytest.mark.parametrize('c0', [None, 1.5])
def test_the_stars_of_a_bar_stream_along_it_as_it_turns(
        driver, evaluate_cases, c0):
    # At each voxel: the pattern speed times (-y, x), and the stream p
    # V(s) exp(-|z| / 4) (-ds/dy, ds/dx) along the curves of its shape;
    # and the ellipsoid of its dispersion, along its axes
    shape = dict(type='oval') if c0 is None else dict(type='boxy')
    values = GEOMETRY | OVAL | MOTION_VALUES | dict(azim=AZIM) \
        | ({} if c0 is None else dict(c0=c0))
    _, extra = evaluate_cases(
        [cube(driver, BAR | MOTION | dict(name='bar', shape=shape))],
        {f'bar_{name}': value for name, value in values.items()})
    vdata = extra.get('vdata', component='bar')
    ddata = extra.get('ddata', component='bar')
    coords = vdata.coords
    depth, y, x = np.meshgrid(*(
        coords.rval[axis] * (axis == 2)
        + (np.arange(size) - coords.rpix[axis]) * coords.step[axis]
        for axis, size in zip((2, 1, 0), vdata.data.shape)), indexing='ij')
    axes = bar_axes(GEOMETRY['posa'], GEOMETRY['incl'], AZIM)
    x, y, z = np.einsum('ij,jzyx->izyx', axes, np.stack(
        [x - GEOMETRY['xpos'], y - GEOMETRY['ypos'], depth]))
    p, c, step = 0.4, 2 if c0 is None else c0 + 2, 1e-5
    s = outline(x, y, p, c)
    slope_x = (outline(x + step, y, p, c) - outline(x - step, y, p, c)) \
        / (2 * step)
    slope_y = (outline(x, y + step, p, c) - outline(x, y - step, p, c)) \
        / (2 * step)
    stream = p * 90 * np.tanh(s / 3) * np.exp(-np.abs(z) / 4)
    nx, ny, nz = axes[:, 2]
    velocity = 20 + nx * (-7 * y - stream * slope_y) \
        + ny * (7 * x + stream * slope_x)
    dispersion = np.sqrt(
        (30 * nx) ** 2 + (50 * ny) ** 2 + (70 * nz) ** 2)
    on = np.isfinite(vdata.data) & (np.hypot(x, y) > 3)
    assert on.sum() > 1000
    np.testing.assert_allclose(vdata.data[on], velocity[on], atol=1e-3)
    np.testing.assert_allclose(ddata.data[on], dispersion, atol=1e-3)


def without(values, *names):
    """Return values without those of the given names."""
    return {name: v for name, v in values.items() if name not in names}


def test_a_round_thin_bar_is_a_thin_disk(driver, evaluate_cases):
    # Of the same light and traits: its stream along its circles is a
    # rotation, and so is its pattern speed, of a solid body
    motion = dict(
        vptraits=dict(type='tanh', direction='tan'),
        dptraits=dict(type='uniform'))
    solid = dict(vptraits=dict(type='lramp', direction='tan'))
    disk = dict(
        type='continuum_thin_disk', rnodes=list(range(15)),
        rptraits=dict(type='ferrers'))
    values = GEOMETRY | dict(rout=9, b=2)
    disk_values = {f'rpt_{k}': values[k] for k in ('rout', 'b')} \
        | GEOMETRY | dict(rpt_a=2)
    bar_values = values | dict(i0=2, p=1, azim=AZIM)
    moving = dict(vsys=20, vpt_rt=3, vpt_vt=90, dpt_a=60)
    turning = dict(vsys=20, vpt_rt=100, dpt_a=60)
    for case, more, disk_params, bar_params in (
            (image, {}, {}, {}),
            (cube, motion, moving, moving | dict(omega=0)),
            (cube, motion | solid, turning | dict(vpt_vt=700),
             turning | dict(vpt_vt=0, omega=7))):
        (expected,), _ = evaluate_cases(
            [case(driver, disk | more)], disk_values | disk_params)
        (actual,), _ = evaluate_cases(
            [case(driver, THIN | more)], bar_values | bar_params)
        [expected], [actual] = expected.values(), actual.values()
        assert expected.data.any()
        np.testing.assert_allclose(
            actual.data, expected.data, atol=1e-9 * expected.data.max())


@pytest.mark.parametrize('shape', ['oval', 'boxy'])
def test_a_thin_bar_is_a_thick_one_without_a_height(
        driver, evaluate_cases, shape):
    shape = dict(shape=dict(type=shape))
    values = GEOMETRY | without(
        OVAL if shape['shape']['type'] == 'oval' else BOXY, 'q') \
        | dict(azim=AZIM)
    (thin,), _ = evaluate_cases([image(driver, THIN | shape)], values)
    (thick,), _ = evaluate_cases(
        [image(driver, BAR | shape)], values | dict(q=1e-4))
    thin, thick = thin['brightness'].data, thick['brightness'].data
    np.testing.assert_allclose(thick, thin, atol=3e-3 * thin.max())


@pytest.mark.parametrize('c0', [None, 1.5])
def test_the_stars_of_a_thin_bar_move_in_its_plane(
        driver, evaluate_cases, force_evaluation, c0):
    # The light, the velocity and the dispersion of each pixel where its
    # line of sight crosses the plane of the bar
    force_evaluation('plane')
    shape = dict(type='oval') if c0 is None else dict(type='boxy')
    motion = without(MOTION, 'vhtraits')
    values = without(GEOMETRY | OVAL | MOTION_VALUES, 'q', 'vht_s') \
        | dict(azim=AZIM) | ({} if c0 is None else dict(c0=c0))
    _, extra = evaluate_cases(
        [cube(driver, THIN | motion | dict(name='bar', shape=shape))],
        {f'bar_{name}': value for name, value in values.items()})
    light, velocity, dispersion = (
        extra.get(name, component='bar').data
        for name in ('bdata', 'vdata', 'ddata'))
    along, across, axis = bar_axes(GEOMETRY['posa'], GEOMETRY['incl'], AZIM)
    sky_x, sky_y = sky(40)
    points = np.stack([
        sky_x, sky_y, -(axis[0] * sky_x + axis[1] * sky_y) / axis[2]])
    x, y = np.tensordot(along, points, 1), np.tensordot(across, points, 1)
    p, c, step = 0.4, 2 if c0 is None else c0 + 2, 1e-5
    s = outline(x, y, p, c)
    slope_x = (outline(x + step, y, p, c) - outline(x - step, y, p, c)) \
        / (2 * step)
    slope_y = (outline(x, y + step, p, c) - outline(x, y - step, p, c)) \
        / (2 * step)
    stream = p * 90 * np.tanh(s / 3)
    away = np.hypot(sky_x, sky_y) > AWAY
    on = away & (s < 8.9)
    assert on.sum() > 50
    np.testing.assert_allclose(
        light[away], (2 * np.maximum(1 - (s / 9) ** 2, 0) ** 2
                      / np.cos(np.radians(60)))[away], atol=1e-9)
    np.testing.assert_allclose(velocity[on], (
        20 + along[2] * (-7 * y - stream * slope_y)
        + across[2] * (7 * x + stream * slope_x))[on], atol=1e-3)
    np.testing.assert_allclose(dispersion[on], np.sqrt(
        (30 * along[2]) ** 2 + (50 * across[2]) ** 2 + (70 * axis[2]) ** 2))


@pytest.mark.parametrize('shape', ['oval', 'boxy'])
def test_the_pattern_speed_of_a_bar_is_measured_in_its_cube(
        driver, evaluate_cases, shape):
    # By the method of Tremaine and Weinberg (1984), which holds for
    # stars that keep their density as it turns (the equation of
    # continuity): along a line parallel to the major axis of the plane,
    # the light times the velocity over the light times the position is
    # the pattern speed times sin(incl)
    bar = BAR | dict(name='bar', shape=dict(type=shape)) \
        | MOTION | dict(vhtraits=None)
    geometry = dict(xpos=0, ypos=0, posa=0, incl=60)
    values = geometry | (OVAL if shape == 'oval' else BOXY) \
        | {k: v for k, v in MOTION_VALUES.items() if k != 'vht_s'} \
        | dict(azim=AZIM, vsys=0)
    case = cube(driver, {k: v for k, v in bar.items() if v is not None})
    case['observation'] |= dict(size=[80, 80], step=[0.25, 0.25])
    case['depth'] = dict(step=0.25)
    _, extra = evaluate_cases(
        [case], {f'bar_{name}': value for name, value in values.items()})
    light = extra.get('bdata', component='bar').data
    velocity = np.nan_to_num(extra.get('vdata', component='bar').data)
    # The major axis is along y
    y = (np.arange(80) - 39.5) * 0.25
    for column in (26, 32, 48, 53):
        moment = np.sum(light[:, :, column] * velocity[:, :, column])
        position = np.sum(light[:, :, column] * y)
        assert moment / position == pytest.approx(
            7 * np.sin(np.radians(60)), rel=5e-3)


# The mass that follows a bar, of 1e10 solar masses / kpc^2 per unit
def bar_mass(bar, values):
    galaxy = galaxy_parser.load(dict(
        components=[bar | dict(name='bar')],
        mass=[dict(type='traced_spheroid', name='stars', component='bar')],
        distance=dict(type='parameter')))
    mass = galaxy.plan_stage().mass(
        {f'bar_{name}': value for name, value in values.items()}
        | dict(distance=20, mass_stars_upsilon=1e7))
    return mass, mass.model.components()[0]


@pytest.mark.parametrize('shape, profile, params', [
    ('oval', dict(type='ferrers'), dict(i0=2, rout=9, b=2)),
    ('boxy', dict(type='sersic'), dict(ie=2, re=3, n=1))])
def test_the_mass_of_a_bar_is_the_mean_of_its_light_around_its_axis(
        shape, profile, params):
    # In space, where the density of its stars is that of its profile
    values = GEOMETRY | params | dict(azim=AZIM, p=0.4, q=0.3) \
        | (dict(c0=1.5) if shape == 'boxy' else {})
    bar = BAR | dict(profile=profile, shape=dict(type=shape))
    mass, stars = bar_mass(bar, values)
    kpc, upsilon = mass.context.kpc_per_arcsec, 1e7
    light = light_profile_parser.load(profile).light(params, 0.3)
    turns = (np.arange(720) + 0.5) * np.pi / 720
    c = 3.5 if shape == 'boxy' else 2
    for R, z in ((0.5, 0.2), (2.0, 0.0), (2.5, 1.0), (4.0, 0.5)):
        s = outline(R * np.cos(turns), R * np.sin(turns), 0.4, c)
        expected = upsilon / kpc * np.mean(light(s, np.full_like(s, z))[0])
        actual = stars.density(
            np.array([R * kpc]), np.array([z * kpc]),
            dict(upsilon=upsilon), mass.context)[0]
        assert actual == pytest.approx(expected, rel=5e-3)
    total = stars.enclosed_mass(
        np.array([1e4]), dict(upsilon=upsilon), mass.context)[0]
    assert total == pytest.approx(
        upsilon * component_parser.load(bar).flux(values, None)
        * kpc ** 2, rel=1e-6)


def test_the_gravity_of_a_bar_is_the_mean_of_that_of_an_ellipsoid():
    # Its radial force in the plane, that of an ellipsoid of the density
    # rho(m) (Chandrasekhar 1969; Binney & Tremaine 2008, equation
    # 2.128): F_i = -2 pi G p q x_i int_0^inf rho(m(tau)) / ((a_i^2 +
    # tau) sqrt((1 + tau) (p^2 + tau) (q^2 + tau))) dtau, m^2 = sum_i
    # x_i^2 / (a_i^2 + tau), of the axes a = (1, p, q)
    from gbkfit.constants import G
    params, p, q = dict(i0=2, rout=9, b=2), 0.4, 0.3
    values = GEOMETRY | params | dict(azim=AZIM, p=p, q=q)
    mass, stars = bar_mass(BAR, values)
    kpc, upsilon = mass.context.kpc_per_arcsec, 1e7
    curve = ferrers(params)
    sphere = curve_sphere(curve)
    central = upsilon * 2 * curve.flux() / (q * kpc)

    def density(m):
        return central * sphere.density(m)
    turns = (np.arange(24) + 0.5) * np.pi / 48
    for R in (1.0, 3.0, 6.0, 12.0):
        inward = []
        for turn in turns:
            x, y = R * np.cos(turn), R * np.sin(turn)

            def integrand(v):
                # tau = v / (1 - v)
                tau = v / (1 - v)
                m = np.sqrt(x * x / (1 + tau) + y * y / (p * p + tau))
                return density(m) * (
                    x * x / (1 + tau) + y * y / (p * p + tau)) / np.sqrt(
                    (1 + tau) * (p * p + tau) * (q * q + tau)) \
                    / (1 - v) ** 2
            inward.append(2 * np.pi * G * p * q * kpc ** 2
                          * scipy.integrate.quad(
                              integrand, 0, 1, limit=500)[0])
        actual = stars.vcirc2(
            np.array([R * kpc]), dict(upsilon=upsilon), mass.context)[0]
        assert actual == pytest.approx(np.mean(inward), rel=3e-3)


# The mass that follows a thin component, as a thin disk
def layer_mass(component, values, rstep=None):
    galaxy = galaxy_parser.load(dict(
        components=[component | dict(name='bar')],
        mass=[dict(
            type='traced_disk', name='stars', component='bar',
            vertical=dict(type='thin'))
            | ({} if rstep is None else dict(rstep=rstep))],
        distance=dict(type='parameter')))
    mass = galaxy.plan_stage().mass(
        {f'bar_{name}': value for name, value in values.items()}
        | dict(distance=20, mass_stars_upsilon=1e7))
    return mass, mass.model.components()[0]


@pytest.mark.parametrize('rstep', [None, 0.1])
def test_the_mass_of_a_thin_bar_is_its_mean_around_its_axis(rstep):
    values = GEOMETRY | without(BOXY, 'q') | dict(azim=AZIM)
    bar = THIN | dict(shape=dict(type='boxy'))
    mass, stars = layer_mass(bar, values, rstep)
    kpc, params = mass.context.kpc_per_arcsec, dict(upsilon=1e7)
    turns = (np.arange(720) + 0.5) * np.pi / 720
    R = np.array([0.5, 2.0, 4.0, 7.0])
    s = outline(R[:, None] * np.cos(turns), R[:, None] * np.sin(turns), 0.4,
                3.5)
    np.testing.assert_allclose(
        stars.surface_density(R * kpc, params, mass.context),
        1e7 * np.mean(2 * np.maximum(1 - (s / 9) ** 2, 0) ** 2, axis=1),
        rtol=3e-3)
    assert stars.enclosed_mass(
        np.array([1e3]), params, mass.context)[0] == pytest.approx(
            1e7 * component_parser.load(bar).flux(values, None) * kpc ** 2,
            rel=1e-3)


def test_the_gravity_of_a_round_thin_bar_is_that_of_a_thin_disk():
    disk = dict(
        type='continuum_thin_disk', rptraits=dict(type='ferrers'),
        rnodes=np.linspace(0, 14, 57).tolist())
    mass, bar = layer_mass(THIN, GEOMETRY | dict(
        i0=2, rout=9, b=2, p=1, azim=AZIM))
    _, expected = layer_mass(
        disk, GEOMETRY | dict(rpt_a=2, rpt_rout=9, rpt_b=2))
    R = np.array([1.0, 3.0, 6.0, 12.0]) * mass.context.kpc_per_arcsec
    np.testing.assert_allclose(*(
        disk.vcirc2(R, dict(upsilon=1e7), mass.context)
        for disk in (bar, expected)), rtol=2e-3)


@pytest.mark.parametrize('bar, follower', [
    (BAR, dict(type='traced_spheroid')),
    (THIN, dict(type='traced_disk', vertical=dict(type='thin')))])
def test_a_galaxy_whose_mass_follows_a_bar_is_no_lens(bar, follower):
    from gbkfit.model import Capability
    galaxy = galaxy_parser.load(dict(
        components=[bar | dict(name='bar')],
        mass=[follower | dict(name='stars', component='bar')],
        distance=dict(type='parameter')))
    assert "the bar 'bar'" in galaxy.gives()[Capability.LENSING]


def test_the_profiles_of_a_bar_are_means_around_its_axis():
    bar = BAR | MOTION
    galaxy = galaxy_parser.load(dict(components=[bar]))
    assert galaxy.function_radius_range('rotation') == (0.0, 14)
    bound = galaxy.plan_functions(DriverHost()).bind(
        GEOMETRY | OVAL | MOTION_VALUES | dict(azim=AZIM))
    R = np.array([0.5, 2.0, 5.0, 8.0])
    turns = (np.arange(4096) + 0.5) * 2 * np.pi / 4096
    g = outline(np.cos(turns), np.sin(turns), 0.4, 2)
    s = R[:, None] * g
    np.testing.assert_allclose(
        bound['density'](R),
        np.mean(2 * np.maximum(1 - (s / 9) ** 2, 0) ** 2, axis=1),
        atol=1e-5)
    np.testing.assert_allclose(
        bound['rotation'](R),
        7 * R + np.mean(0.4 * 90 * np.tanh(s / 3) * g, axis=1), rtol=1e-9)
    np.testing.assert_array_equal(bound['speed'](R, 'rad'), 0)
    cos2, sin2 = np.cos(turns) ** 2, np.sin(turns) ** 2
    np.testing.assert_allclose(
        bound['dispersion'](R, 'rad'),
        np.mean(np.sqrt(900 * cos2 + 2500 * sin2)), rtol=1e-9)
    np.testing.assert_allclose(
        bound['dispersion'](R, 'tan'),
        np.mean(np.sqrt(900 * sin2 + 2500 * cos2)), rtol=1e-9)
    np.testing.assert_allclose(bound['dispersion'](R, 'ver'), 70)
    assert np.isnan(bound['rotation'](15.0))


@pytest.mark.parametrize('bar', [
    BAR, BAR | dict(shape=dict(type='boxy'), name='bar') | MOTION,
    dict(type='line_thick_bar', profile=dict(type='nodewise'), rmax=10,
         rnodes=[0, 5, 10], lines=['halpha']),
    dict(type='dust_thick_bar', profile=dict(type='sersic'), rmax=10),
    THIN | dict(shape=dict(type='boxy')) | dict(
        vptraits=MOTION['vptraits'], dptraits=MOTION['dptraits'])])
def test_a_bar_round_trips(bar):
    made = component_parser.load(copy.deepcopy(bar))
    info = component_parser.dump(made)
    assert component_parser.dump(component_parser.load(info)) == info


def test_the_light_of_a_bar_is_linear_in_its_amplitude():
    # So that an objective can solve it
    assert component_parser.load(copy.deepcopy(BAR)).linear_params() \
        == dict(i0=Additive())


@pytest.mark.parametrize('options, message', [
    (dict(profile=dict(type='mge', ngauss=2)), "a bar does not take it"),
    (MOTION | dict(vptraits=dict(type='nw_harmonic', order=1,
                                 direction='tan')),
     'does not take'),
    (MOTION | dict(vptraits=dict(type='tanh', direction='rad')),
     r"takes velocity traits along \['tan'\]"),
    (MOTION | dict(dptraits=dict(type='uniform', direction='rad')),
     "takes dispersion traits along"),
    (MOTION | dict(dptraits=MOTION['dptraits'][:2]),
     "no dispersion trait for the direction 'ver'")])
def test_invalid_bars_are_refused(options, message):
    with pytest.raises((ConfigError, ValueError), match=message):
        component_parser.load(copy.deepcopy(BAR | options))


@pytest.mark.parametrize('options, message', [
    (dict(vhtraits=dict(type='one')),
     "options of a thick bar .* a thin bar does not take: 'vhtraits'"),
    (dict(self_absorption=dict(spin_temperature=100)),
     "options of a thick bar .* a thin bar does not take")])
def test_a_thin_bar_takes_no_options_of_a_thick_one(options, message):
    with pytest.raises(ConfigError, match=message):
        component_parser.load(THIN | options)


def test_a_thin_bar_ends_at_its_rmax_on_a_depth_axis(
        driver, evaluate_cases, force_evaluation):
    # As the warning about it says, and to any radius without one
    bar = THIN | dict(shape=dict(type='boxy'), rmax=7)
    values = GEOMETRY | without(BOXY, 'q') | dict(azim=AZIM)
    light = {}
    for evaluation in ('plane', 'depth'):
        force_evaluation(evaluation)
        (data,), _ = evaluate_cases([image(driver, bar)], values)
        light[evaluation] = data['brightness'].data.sum()
    _, share = component_parser.load(bar).extent_cut(values)
    assert share > 0.02
    assert light['depth'] / light['plane'] == pytest.approx(
        1 - share, abs=2e-3)


def test_a_thin_bar_is_a_layer():
    # In one voxel of each line of sight, and to its rmax there
    bar = component_parser.load(THIN)
    values = GEOMETRY | without(OVAL, 'q') | dict(azim=AZIM)
    assert bar.is_thin() and not bar.needs_depth(spectral=True)
    assert bar.light_depth(values) is None
    assert bar.extent_cut(values) == ('rmax', pytest.approx(0, abs=1e-3))
