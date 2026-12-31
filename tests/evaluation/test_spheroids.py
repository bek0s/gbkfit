"""
Tests for the spheroids (Spheroid): their light in images against the
exact projections of their profiles, the mean density near the centre
of a cusp, and their options; the mass that follows their light
(mass.TracedSpheroid); their Jeans kinematics (JeansMotion), against
exact and independent solutions, and in spectral cubes of stars; and the
kinematics of their traits (TraitsMotion).
"""

import copy
import functools
import re

import numpy as np
import pytest
import scipy.integrate
import scipy.interpolate
import scipy.optimize
import scipy.special

from gbkfit.config import ConfigError
from gbkfit.constants import G
from gbkfit.grid import Coords, SpectralAxis, make_grid
from gbkfit.io import write_data
from gbkfit.math.curves import (
    BrokenExponential, CoreSersic, Ferrers, Sersic, sersic_b)
from gbkfit.model import (
    Additive, ContinuumSpheroid, ContinuumTracer, DepthAxis, MassSpheroid,
    ProfileNodewise, ProfileSersic, ShapeFlattened, View, component_parser,
    galaxy_parser)
from gbkfit.model._component_plans import native_grid
from gbkfit.model.components.plan import SceneTarget
from gbkfit.model.mass.spherical import NodewiseSigma, curve_sphere
from gbkfit.model.scenes import IMAGE_SPECTRAL_AXIS
from gbkfit.params import ModelEvaluationError


GEOMETRY = dict(xpos=1.5, ypos=-1, posa=30, incl=60)

# The pixels of the images (see image), in arcsec
STEP = 0.5

# The distance from the centre beyond which a pixel holds the light at
# its centre (arcsec): before it, it can hold its mean (see test_peaks)
AWAY = 5 * np.hypot(STEP, STEP)


def image(driver, spheroid, dtype='float32', size=64):
    """
    A case of an image of size by size pixels of STEP arcsec of a
    spheroid, with a depth axis of voxels of 0.25 arcsec, if it is
    evaluated on one: an image sees the projection of a spheroid on the
    plane of the sky, unless the tests force a depth axis
    (see force_evaluation), or another component needs one.
    """
    return dict(
        driver=dict(type=driver.type()),
        observation=dict(
            type='pixel_brightness', size=[size, size], step=[STEP, STEP],
            dtype=dtype),
        depth=dict(step=0.25),
        galaxy=dict(components=[spheroid]))


def sky_frame(xpos, ypos, posa, incl, size=64):
    """
    The position of each pixel of an image of size by size pixels
    (see image) along the major and the minor axis of the projection of
    a spheroid of the given centre and axis (see the cones' cone_frame),
    and the axis ratio of the projection of a spheroid of the axis ratio
    q, as a function of q: q'^2 = cos^2(incl) + q^2 sin^2(incl).
    """
    pixels = (np.arange(size) - (size - 1) / 2) * STEP
    y, x = np.meshgrid(pixels, pixels, indexing='ij')
    p = np.radians(posa)
    x, y = x - xpos, y - ypos
    major = -x * np.sin(p) + y * np.cos(p)
    minor = -x * np.cos(p) - y * np.sin(p)
    i = np.radians(incl)
    return major, minor, lambda q: np.sqrt(
        np.cos(i) ** 2 + q ** 2 * np.sin(i) ** 2)


def sersic_light(n, ie, re):
    """The total light of a Sersic profile."""
    b = sersic_b(n)
    return 2 * np.pi * n * re ** 2 * ie * np.exp(b) * b ** (-2 * n) \
        * scipy.special.gamma(2 * n)


def test_a_flattened_sersic_spheroid_projects_exactly(
        driver, evaluate_cases, force_evaluation):
    # Seen at the inclination i, the density rho_sph(m) / q of axis
    # ratio q projects to Sigma_sph(m') / q', m'^2 = x'^2 + y'^2 / q'^2:
    # the Sersic profile of the sphere, of the axis ratio q'. Away from
    # the centre (where the profile peaks within a pixel) and from rmax
    # (7 re, which cuts the lines of sight; n = 1, of little light
    # beyond it). The total light is that of the profile, up to the
    # sampling of the pixels at their centres (about 0.1% for re of 6
    # pixels).
    spheroid = dict(
        type='continuum_spheroid', profile=dict(type='sersic'),
        shape=dict(type='flattened'), rmax=21)
    properties = GEOMETRY | dict(ie=2, re=3, n=1, q=0.6)
    force_evaluation('depth')
    data, _ = evaluate_cases(
        [image(driver, spheroid, size=96)], properties)
    major, minor, projected = sky_frame(**GEOMETRY, size=96)
    qp = projected(0.6)
    m = np.sqrt(major ** 2 + (minor / qp) ** 2)
    b = sersic_b(1)
    expected = 2 * np.exp(-b * (m / 3 - 1)) / qp
    model = data[0]['brightness'].data
    within = (np.hypot(major, minor) > AWAY) & (m < 9)
    np.testing.assert_allclose(model[within], expected[within], rtol=2e-3)
    flux = model.sum() * STEP ** 2
    assert flux == pytest.approx(sersic_light(1, 2, 3), rel=2e-3)


def test_an_mge_spheroid_projects_exactly(
        driver, evaluate_cases, force_evaluation):
    # Gaussian k of axis ratio q_k projects to i0_k / q'_k exp(-(x'^2 +
    # y'^2 / q'_k^2) / (2 sigma_k^2)), of the light 2 pi i0_k sigma_k^2.
    # The pixels near the centre hold their mean light, and those beyond
    # them the light at their centres: these differ by the curvature of
    # the profile times the square of the pixel (0.2% here).
    spheroid = dict(
        type='continuum_spheroid', profile=dict(type='mge', ngauss=2),
        rmax=14)
    i0, sigma, q = [3, 1], [0.8, 2.5], [0.9, 0.4]
    properties = GEOMETRY | dict(i0=i0, sigma=sigma, q=q)
    force_evaluation('depth')
    data, _ = evaluate_cases([image(driver, spheroid)], properties)
    major, minor, projected = sky_frame(**GEOMETRY)
    expected = sum(
        a / projected(qk) * np.exp(
            -(major ** 2 + (minor / projected(qk)) ** 2) / (2 * s ** 2))
        for a, s, qk in zip(i0, sigma, q))
    model = data[0]['brightness'].data
    away = np.hypot(major, minor) > AWAY
    np.testing.assert_allclose(model[away], expected[away], atol=1e-5)
    flux = model.sum() * STEP ** 2
    total = sum(2 * np.pi * a * s ** 2 for a, s in zip(i0, sigma))
    assert flux == pytest.approx(total, rel=3e-3)


@pytest.mark.parametrize('profile, properties', [
    (dict(type='sersic'), dict(ie=2, re=3, n=4, q=0.6)),
    (dict(type='mge', ngauss=2), dict(i0=[3, 1], sigma=[0.8, 2.5],
                                      q=[0.9, 0.4])),
])
def test_without_a_depth_axis_a_spheroid_is_its_exact_projection(
        driver, evaluate_cases, caplog, profile, properties):
    # Sigma_sph(m') / q' of each term (see the tests above), to any
    # radius: rmax cuts nothing, and warns of nothing. The pixels near
    # the centre hold their mean (where n = 4 peaks).
    shape = dict(shape=dict(type='flattened')) \
        if profile['type'] == 'sersic' else {}
    spheroid = dict(
        type='continuum_spheroid', profile=profile, rmax=1) | shape
    data, _ = evaluate_cases(
        [image(driver, spheroid, 'float64')],
        GEOMETRY | properties)
    major, minor, projected = sky_frame(**GEOMETRY)
    if profile['type'] == 'sersic':
        qp = projected(0.6)
        b = sersic_b(4)
        m = np.sqrt(major ** 2 + (minor / qp) ** 2)
        expected = 2 * np.exp(-b * ((m / 3) ** (1 / 4) - 1)) / qp
    else:
        expected = sum(
            a / projected(qk) * np.exp(
                -(major ** 2 + (minor / projected(qk)) ** 2) / (2 * s ** 2))
            for a, s, qk in zip(
                properties['i0'], properties['sigma'], properties['q']))
    away = np.hypot(major, minor) > AWAY
    np.testing.assert_allclose(
        data[0]['brightness'].data[away], expected[away], rtol=1e-9)
    assert 'its rmax cuts' not in caplog.text


# The light profiles of the curves of several scales: the values of
# their parameters, the names of their amplitudes, and their curves
CURVES = dict(
    broken_exponential=(
        dict(i0=2, s1=4, s2=1.5, rb=5, w=0.8), 'i0',
        BrokenExponential(4, 1.5, 5, 0.8)),
    core_sersic=(
        dict(ib=2, re=3, n=1, rb=2, g=0.1, b=3), 'ib',
        CoreSersic(3, 1, 2, 0.1, 3)),
    ferrers=(dict(i0=2, rout=12, b=2.5), 'i0', Ferrers(12, 2.5)))


@pytest.mark.parametrize('type_', CURVES)
def test_without_a_depth_axis_a_curve_is_its_exact_projection(
        driver, evaluate_cases, type_):
    # S(m') / q' of its face-on brightness S (see the tests above), by a
    # table of S
    properties, amplitude, curve = CURVES[type_]
    spheroid = dict(
        type='continuum_spheroid', profile=dict(type=type_), rmax=1,
        shape=dict(type='flattened'))
    data, _ = evaluate_cases(
        [image(driver, spheroid, 'float64')],
        GEOMETRY | properties | dict(q=0.6))
    major, minor, projected = sky_frame(**GEOMETRY)
    qp = projected(0.6)
    m = np.sqrt(major ** 2 + (minor / qp) ** 2)
    expected = properties[amplitude] * np.exp(curve.log_value(m)) / qp
    away = np.hypot(major, minor) > AWAY
    np.testing.assert_allclose(
        data[0]['brightness'].data[away], expected[away], rtol=1e-3)


@pytest.mark.parametrize('type_, params', [
    ('sersic', dict(ie=2, re=3, n=1)),
    *((type_, params) for type_, (params, _, _) in CURVES.items())])
def test_with_and_without_a_depth_axis_a_spheroid_agrees(
        driver, evaluate_cases, force_evaluation, type_, params):
    # Its voxels, summed along the line of sight, and its projection
    # (that of an image of it alone), away from its centre, where each
    # has its own pixels hold their mean (see test_peaks)
    spheroid = dict(
        type='continuum_spheroid', profile=dict(type=type_),
        shape=dict(type='flattened'), rmax=21)
    properties = GEOMETRY | params | dict(q=0.6)
    force_evaluation('depth')
    (grid,), _ = evaluate_cases(
        [image(driver, spheroid, size=96)], properties)
    force_evaluation('plane')
    (flat,), _ = evaluate_cases(
        [image(driver, spheroid, size=96)], properties)
    grid, flat = grid['brightness'].data, flat['brightness'].data
    major, minor, _ = sky_frame(**GEOMETRY, size=96)
    bright = (flat > 1e-2 * flat.max()) & (np.hypot(major, minor) > AWAY)
    np.testing.assert_allclose(grid[bright], flat[bright], rtol=5e-3)


# A profile given at nodes (LightNodewise): its face-on surface
# brightness at each node but the last (0 there), interpolated between
# them
NODES = [0, 1, 2.5, 4, 6, 9]
BRIGHTNESS = [6, 4, 2.5, 1.2, 0.5]
SCIPY_INTERPOLATORS = dict(
    linear=lambda x, y: scipy.interpolate.interp1d(x, y),
    akima=scipy.interpolate.Akima1DInterpolator,
    pchip=scipy.interpolate.PchipInterpolator)


def nodewise_brightness(interp, R):
    """
    The face-on surface brightness of a nodewise profile
    (NODES, BRIGHTNESS) of the given interpolation at the radii R, by
    scipy alone.
    """
    curve = SCIPY_INTERPOLATORS[interp](NODES, BRIGHTNESS + [0])
    R = np.asarray(R, dtype=float)
    return np.where(R < NODES[-1], curve(np.minimum(R, NODES[-1])), 0.0)


def nodewise_light(interp):
    """
    The total light of a nodewise profile (see nodewise_brightness).
    """
    return scipy.integrate.quad(
        lambda R: 2 * np.pi * R * nodewise_brightness(interp, R),
        0, NODES[-1], points=NODES, epsrel=1e-12)[0]


def nodewise_spheroid(interp):
    """A flattened spheroid of a nodewise profile on NODES."""
    return dict(
        type='continuum_spheroid', profile=dict(type='nodewise'),
        shape=dict(type='flattened'), rnodes=NODES, interp=interp,
        rmax=NODES[-1])


@pytest.mark.parametrize('interp', ['linear', 'akima', 'pchip'])
def test_without_a_depth_axis_a_nodewise_spheroid_is_its_brightness(
        driver, evaluate_cases, interp):
    # Seen at the inclination i, S(m') / q' of its face-on brightness S
    # (see the Sersic test above), exactly: m' along the major axis on
    # the sky. The pixels near the centre hold their mean.
    data, _ = evaluate_cases(
        [image(driver, nodewise_spheroid(interp), 'float64')],
        GEOMETRY | dict(i=BRIGHTNESS, q=0.6))
    major, minor, projected = sky_frame(**GEOMETRY)
    qp = projected(0.6)
    m = np.sqrt(major ** 2 + (minor / qp) ** 2)
    expected = nodewise_brightness(interp, m) / qp
    away = np.hypot(major, minor) > AWAY
    np.testing.assert_allclose(
        data[0]['brightness'].data[away], expected[away], rtol=1e-9,
        atol=1e-12)


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
@pytest.mark.parametrize('interp', ['linear', 'pchip'])
def test_the_voxels_of_a_nodewise_spheroid_project_to_its_brightness(
        driver, evaluate_cases, force_evaluation, interp, dtype):
    # Its density, the exact deprojection of its brightness, summed
    # along the lines of sight of a depth axis of voxels of 0.25 arcsec:
    # its brightness seen at the inclination (see the test above), up to
    # the sampling of the density at the centres of the voxels, which
    # the kinks of the linear pieces (where the density has infinite
    # slopes, within each node) and the cusp at the centre (in the
    # pixels about it) make coarse; and its light in all
    force_evaluation('depth')
    data, _ = evaluate_cases(
        [image(driver, nodewise_spheroid(interp), dtype, size=96)],
        GEOMETRY | dict(i=BRIGHTNESS, q=0.6))
    major, minor, projected = sky_frame(**GEOMETRY, size=96)
    qp = projected(0.6)
    m = np.sqrt(major ** 2 + (minor / qp) ** 2)
    expected = nodewise_brightness(interp, m) / qp
    model = data[0]['brightness'].data
    within = (m > 1.5) & (m < 7)
    np.testing.assert_allclose(model[within], expected[within], rtol=1e-2)
    error = np.abs(model[within] - expected[within]) / expected[within]
    assert np.median(error) < 1e-3
    flux = model.sum() * STEP ** 2
    assert flux == pytest.approx(nodewise_light(interp), rel=2e-3)


def test_a_nodewise_spheroid_has_one_set_of_nodes(evaluate_cases):
    # The traits of a spheroid of a nodewise profile take its nodes too:
    # a brightness at each node but the last, and the node-wise
    # parameters of its traits at each node
    spheroid = nodewise_spheroid('linear') | dict(
        vptraits=dict(type='nw_uniform', direction='tan'),
        dptraits=dict(type='uniform'), name='s')
    component = component_parser.load(copy.deepcopy(spheroid))
    pdescs = component.pdescs()
    assert pdescs['i'].size() == len(NODES) - 1
    assert pdescs['vpt_vt'].size() == len(NODES)
    dumped = component_parser.dump(component)
    assert dumped['rnodes'] == NODES and dumped['interp'] == 'linear'
    assert component_parser.dump(component_parser.load(dumped)) == dumped


@pytest.mark.parametrize('options, message', [
    (dict(type='continuum_jeans_spheroid', profile=dict(type='sersic'),
          rnodes=[0, 5, 10]), "nodes of the parts of a spheroid given at"),
    (dict(type='continuum_spheroid', profile=dict(type='sersic'),
          interp='akima'), "nodes of the parts of a spheroid given at"),
    (dict(type='continuum_spheroid', profile=dict(type='nodewise'),
          rnodes=[0, 2, 5]), "go to its rmax (10) at least"),
    (dict(type='continuum_spheroid', profile=dict(type='nodewise'),
          rnodes=[1, 5, 10]), "rnodes: the radii must start at 0"),
    (dict(type='continuum_spheroid', profile=dict(type='sersic'),
          rstep=0.5), "rstep: this is the step of the traits"),
])
def test_the_nodes_of_a_spheroid_are_checked(options, message):
    spheroid = dict(rmax=10) | options
    with pytest.raises((ConfigError, ValueError), match=re.escape(message)):
        component_parser.load(spheroid)


def test_a_nodewise_brightness_that_rises_too_steeply_has_no_model(
        driver, evaluate_cases):
    # A ring: the density within it is negative
    with pytest.raises(ModelEvaluationError, match="negative density"):
        evaluate_cases(
            [image(driver, nodewise_spheroid('linear'), 'float64')],
            GEOMETRY | dict(i=[0, 0, 5, 0.1, 0], q=0.6))


@pytest.mark.parametrize('interp', ['linear', 'pchip'])
def test_the_light_of_a_nodewise_profile_for_its_motion(interp):
    # The density of its light, the deprojection of its brightness
    # divided by q along the spheroidal radius, and its derivatives
    # along R and z (which the Jeans equations take), against finite
    # differences; its light is linear in its brightness only between
    # linear pieces
    spheroid = component_parser.load(
        nodewise_spheroid(interp) | dict(name='s'))
    light = spheroid.light_density(dict(i=BRIGHTNESS, q=0.6))
    R = np.array([0.3, 1.7, 3.1, 0.4, 5.0])
    z = np.array([0.2, 0.5, 0.1, 1.9, 0.9])
    density, d_R, d_z = light(R, z)
    step = 1e-6
    np.testing.assert_allclose(
        d_R, (light(R + step, z)[0] - light(R - step, z)[0]) / (2 * step),
        rtol=1e-5)
    np.testing.assert_allclose(
        d_z, (light(R, z + step)[0] - light(R, z - step)[0]) / (2 * step),
        rtol=1e-5)
    m = np.sqrt(R ** 2 + (z / 0.6) ** 2)
    np.testing.assert_allclose(
        density, NodewiseSigma(NODES, BRIGHTNESS + [0], interp).density(m)
        / 0.6, rtol=1e-12)
    form = spheroid.linear_params()['i']
    assert isinstance(form, Additive) == (interp == 'linear')


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_the_cusp_of_a_sersic_sphere_keeps_its_light(
        driver, evaluate_cases, force_evaluation, dtype):
    # The density of n = 4 is infinite at the centre: the voxels there
    # hold its mean along the line of sight, and the image is finite,
    # with the light of the sphere within rmax: the total times the
    # share of the deprojected profile within rmax / re, up to the
    # sampling of the pixels at their centres (with 3 by 3 pixels in
    # each: about 0.3%). The centre of the sphere is the centre of a
    # voxel (where the density at the centre of the voxel is infinite).
    spheroid = dict(
        type='continuum_spheroid', profile=dict(type='sersic'),
        rmax=12)
    properties = dict(xpos=0, ypos=0, ie=1, re=2, n=4)
    force_evaluation('depth')
    case = image(driver, spheroid, dtype)
    case['observation'] |= dict(oversampling=[3, 3])
    data, _ = evaluate_cases([case], properties)
    model = data[0]['brightness'].data
    assert np.isfinite(model).all()
    flux = model.sum() * STEP ** 2
    share = float(curve_sphere(Sersic(4)).mass(12 / 2))
    assert flux == pytest.approx(sersic_light(4, 1, 2) * share, rel=4e-3)


@pytest.mark.parametrize('q', [0.5, 1.6])
def test_rmax_cuts_each_term_at_its_spheroidal_radius(
        driver, evaluate_cases, force_evaluation, q):
    # A Gaussian of sigma 3 arcsec cut at m = rmax / max(1, q) (rmax 6):
    # the light left is the total times one minus the share that the
    # warning reports (see LightMGE.cut), up to the voxels along the
    # edge
    spheroid = dict(
        type='continuum_spheroid', profile=dict(type='mge', ngauss=1),
        rmax=6)
    properties = GEOMETRY | dict(i0=[1], sigma=[3], q=[q])
    force_evaluation('depth')
    data, _ = evaluate_cases([image(driver, spheroid)], properties)
    flux = data[0]['brightness'].data.sum() * STEP ** 2
    _, cut = component_parser.load(dict(spheroid)).extent_cut(properties)
    assert 0.1 < cut < 0.9
    assert flux == pytest.approx(2 * np.pi * 9 * (1 - cut), rel=1e-2)


@pytest.mark.parametrize('rmax, warns', [(4, True), (12, False)])
def test_a_warning_says_when_rmax_cuts_the_light(
        driver, evaluate_cases, force_evaluation, caplog, rmax, warns):
    # A sphere of n = 1 has 25% of its light beyond 2 re (rmax 4 for re
    # of 2 arcsec), and 0.1% beyond 6 re (rmax 12)
    spheroid = dict(
        type='continuum_spheroid', profile=dict(type='sersic'),
        rmax=rmax)
    force_evaluation('depth')
    evaluate_cases(
        [image(driver, spheroid)], dict(xpos=0, ypos=0, ie=1, re=2, n=1))
    assert ('its rmax cuts' in caplog.text) == warns


@pytest.mark.parametrize('q, warns', [(0.02, True), (0.2, False)])
def test_a_warning_says_when_the_voxels_do_not_resolve_the_light(
        driver, evaluate_cases, force_evaluation, caplog, q, warns):
    # A round Gaussian of sigma 3 arcsec, seen from its axis: q
    # sqrt(2 pi) sigma deep, 0.15 and 1.5 arcsec, in voxels of 0.25
    spheroid = dict(
        type='continuum_spheroid', profile=dict(type='mge', ngauss=1),
        rmax=14)
    properties = dict(xpos=0, ypos=0, posa=0, incl=0, i0=[1], sigma=[3],
                      q=[q])
    assert component_parser.load(dict(spheroid)).light_depth(properties) \
        == pytest.approx(q * np.sqrt(2 * np.pi) * 3)
    force_evaluation('depth')
    evaluate_cases([image(driver, spheroid)], properties)
    assert ('do not resolve its light' in caplog.text) == warns


@pytest.mark.parametrize('profile, properties', [
    (dict(type='sersic'), dict(ie=1, re=2, n=2, q=0)),
    (dict(type='sersic'), dict(ie=1, re=0, n=2, q=0.5)),
    (dict(type='mge', ngauss=2), dict(i0=[1, 2], sigma=[1, 2], q=[0, 0.9])),
])
def test_a_scale_or_an_axis_ratio_of_zero_gives_no_model(
        driver, evaluate_cases, force_evaluation, profile, properties):
    # Out of the valid ranges of their parameters, and an error of the
    # light if a tie gives one (audit 2026-10-31 #8: its NaN light was
    # scored as a model without values)
    from gbkfit.model.components.light_profiles import (
        _checked_terms)
    shape = dict(shape=dict(type='flattened')) \
        if profile['type'] == 'sersic' else {}
    spheroid = dict(
        type='continuum_spheroid', profile=profile, rmax=8) | shape
    force_evaluation('depth')
    with pytest.raises(ConfigError, match="outside its valid range"):
        evaluate_cases([image(driver, spheroid)], GEOMETRY | properties)
    with pytest.raises(ModelEvaluationError, match="above 0"):
        _checked_terms(np.array([[1.0, 2.0, 0.5], [1.0, 0.0, 0.5]]))


def test_a_sphere_has_no_axis():
    spheroid = ContinuumSpheroid.load(dict(
        profile=dict(type='sersic'), rmax=10))
    assert set(spheroid.pdescs()) == {'xpos', 'ypos', 'ie', 're', 'n'}
    flattened = ContinuumSpheroid.load(dict(
        profile=dict(type='sersic'), shape=dict(type='flattened'),
        rmax=10))
    assert set(flattened.pdescs()) == {
        'xpos', 'ypos', 'posa', 'incl', 'ie', 're', 'n', 'q'}


def test_a_spheroid_round_trips():
    info = dict(
        type='continuum_spheroid', name='bulge',
        profile=dict(type='mge', ngauss=3), rmax=10,
        bands=[dict(name='r', wavelength='6166 Angstrom')])
    galaxy = galaxy_parser.load(dict(components=[info]))
    dumped = galaxy.dump()['components'][0]
    assert dumped['profile'] == dict(type='mge', ngauss=3)
    assert dumped['rmax'] == 10
    assert galaxy_parser.load(dict(components=[dumped])).dump() \
        == galaxy.dump()


@pytest.mark.parametrize('options, message', [
    (dict(rmax=0), "rmax: must be greater than 0"),
    (dict(rmax=float('inf')), "rmax: must be finite"),
    (dict(profile=dict(type='mge', ngauss=2),
          shape=dict(type='flattened')), "takes no shape"),
    (dict(profile=dict(type='mge', ngauss=0)),
     "ngauss: must be at least 1"),
    # Stars do not flow out
    (dict(vptraits=dict(type='uniform', direction='out'),
          dptraits=dict(type='uniform')), "takes velocity traits along"),
    (dict(vptraits=dict(type='uniform', direction='tan'),
          dptraits=dict(type='uniform'), rnodes=[0, 5]),
     "go to its rmax"),
])
def test_invalid_spheroids_are_refused(options, message):
    info = dict(profile=dict(type='sersic'), rmax=10) | options
    with pytest.raises((ConfigError, ValueError), match=message):
        ContinuumSpheroid.load(info)


# A galaxy of a bulge (a spheroid) whose mass follows its light, at a
# distance
BULGE = dict(
    type='continuum_spheroid', name='bulge', rmax=10,
    profile=dict(type='sersic'), shape=dict(type='flattened'))
STARS = dict(type='traced_spheroid', name='stars', component='bulge')
DISTANCE = dict(type='parameter')
BULGE_PROPERTIES = dict(
    bulge_xpos=0, bulge_ypos=0, bulge_posa=30, bulge_incl=60, bulge_ie=2,
    bulge_re=1.5, bulge_n=3, bulge_q=0.6, mass_stars_upsilon=4e6,
    distance=8)


def bulge_mass(bulge, properties):
    """
    The mass of a galaxy of the given bulge whose mass follows its light
    (STARS): the mass at the given values, and its component.
    """
    galaxy = galaxy_parser.load(dict(
        components=[bulge], mass=[STARS], distance=DISTANCE))
    mass = galaxy.plan_stage().mass(properties)
    return mass, mass.model.components()[0]


def test_the_mass_of_a_sersic_spheroid_is_that_of_its_light():
    # upsilon (Msun/kpc^2 per unit, without a unit) times its light, 2
    # pi n re^2 ie e^b b^-2n Gamma(2n) arcsec^2, in kpc: the mass
    # spheroid of that Sersic profile and shape, to any radius
    mass, stars = bulge_mass(BULGE, BULGE_PROPERTIES)
    kpc = mass.context.kpc_per_arcsec
    upsilon = BULGE_PROPERTIES['mass_stars_upsilon']
    light = sersic_light(3, 2, 1.5)
    same = MassSpheroid('same', ProfileSersic(), ShapeFlattened())
    values = dict(
        log_m=np.log10(upsilon * light * kpc ** 2), re=1.5 * kpc, n=3,
        q=0.6)
    R = np.array([0.01, 0.05, 0.2, 1.0])
    z = np.array([0.0, 0.03, 0.1, 0.5])
    own = dict(upsilon=upsilon)
    np.testing.assert_allclose(
        stars.vcirc2(R, own, mass.context),
        same.vcirc2(R, values, mass.context), rtol=1e-12)
    for mine, theirs in zip(
            stars.forces(R, z, own, mass.context),
            same.forces(R, z, values, mass.context)):
        np.testing.assert_allclose(mine, theirs, rtol=1e-12)
    total = stars.enclosed_mass(np.array([1e4]), own, mass.context)[0]
    assert total == pytest.approx(upsilon * light * kpc ** 2, rel=1e-6)


@pytest.mark.parametrize('type_', CURVES)
def test_the_mass_of_a_curve_is_that_of_its_light(type_):
    # upsilon times the light of the curve in all, and along the plane
    # of the sky, of a sphere
    params, amplitude, curve = CURVES[type_]
    bulge = BULGE | dict(profile=dict(type=type_))
    del bulge['shape']
    properties = {
        name: value for name, value in BULGE_PROPERTIES.items()
        if not name.startswith('bulge_')} | {
        f'bulge_{name}': value for name, value in params.items()}
    mass, stars = bulge_mass(bulge, properties)
    kpc = mass.context.kpc_per_arcsec
    upsilon = properties['mass_stars_upsilon']
    total = stars.enclosed_mass(
        np.array([1e4]), dict(upsilon=upsilon), mass.context)[0]
    assert total == pytest.approx(
        upsilon * params[amplitude] * curve.flux() * kpc ** 2, rel=1e-6)
    _, profile, values = mass.context.density('bulge').terms()[0]
    R = np.array([0.1, 1, 4, 8])
    np.testing.assert_allclose(
        profile.at(values).surface_density(R * kpc),
        params[amplitude] * np.exp(curve.log_value(R)), rtol=1e-9)


def test_the_mass_of_an_mge_is_that_of_its_gaussians():
    # A round Gaussian of the mass M of its light: G M(<r) / r, with the
    # mass within r from the density by quadrature, and its potential
    # -G M erf(r / (sqrt(2) sigma)) / r; and a flattened one of the same
    # mass in all
    bulge = BULGE | dict(profile=dict(type='mge', ngauss=2))
    del bulge['shape']
    properties = {
        name: value for name, value in BULGE_PROPERTIES.items()
        if not name.startswith('bulge_')} | dict(
        bulge_i0=[3, 1], bulge_sigma=[0.5, 2], bulge_q=[1, 0.5])
    mass, stars = bulge_mass(bulge, properties)
    kpc = mass.context.kpc_per_arcsec
    upsilon = properties['mass_stars_upsilon']
    own = dict(upsilon=upsilon)
    masses = [upsilon * 2 * np.pi * i0 * (s * kpc) ** 2
              for i0, s in ((3, 0.5), (1, 2))]
    shape, profile, values = mass.context.density('bulge').terms()[0]
    sphere = profile.at(values)
    r = np.array([0.005, 0.02, 0.1])
    within = [scipy.integrate.quad(
        lambda x: 4 * np.pi * x ** 2 * float(sphere.density(np.array(x))),
        0, radius)[0]
        for radius in r]
    np.testing.assert_allclose(
        upsilon * shape.vcirc2(r, sphere, values),
        G * upsilon * np.array(within) / r, rtol=1e-8)
    sigma = 0.5 * kpc
    np.testing.assert_allclose(
        upsilon * sphere.potential(r),
        -G * masses[0] * scipy.special.erf(r / (np.sqrt(2) * sigma)) / r,
        rtol=1e-12)
    total = stars.enclosed_mass(np.array([1e3]), own, mass.context)[0]
    assert total == pytest.approx(sum(masses), rel=1e-6)


def test_the_mass_of_a_nodewise_spheroid_is_that_of_its_light():
    # The nodewise mass profile of its brightness, on its nodes in kpc
    # (upsilon times its light per kpc^2, of the radii in kpc), of its
    # interpolation: upsilon times its light in all
    bulge = BULGE | dict(
        profile=dict(type='nodewise'), rnodes=NODES, interp='pchip',
        rmax=NODES[-1])
    properties = {
        name: value for name, value in BULGE_PROPERTIES.items()
        if name not in ('bulge_ie', 'bulge_re', 'bulge_n')} | dict(
        bulge_i=BRIGHTNESS)
    mass, stars = bulge_mass(bulge, properties)
    kpc = mass.context.kpc_per_arcsec
    upsilon = properties['mass_stars_upsilon']
    same = MassSpheroid(
        'same', ProfileNodewise([r * kpc for r in NODES], 'pchip'),
        ShapeFlattened())
    values = dict(log_sigma=np.log10(np.multiply(upsilon, BRIGHTNESS)),
                  q=0.6)
    R = np.array([0.01, 0.05, 0.2, 1.0])
    z = np.array([0.0, 0.03, 0.1, 0.5])
    own = dict(upsilon=upsilon)
    np.testing.assert_allclose(
        stars.vcirc2(R, own, mass.context),
        same.vcirc2(R, values, mass.context), rtol=1e-12)
    for mine, theirs in zip(
            stars.forces(R, z, own, mass.context),
            same.forces(R, z, values, mass.context)):
        np.testing.assert_allclose(mine, theirs, rtol=1e-12)
    total = stars.enclosed_mass(np.array([1e4]), own, mass.context)[0]
    assert total == pytest.approx(
        upsilon * nodewise_light('pchip') * kpc ** 2, rel=1e-9)


def test_a_disk_rotates_in_the_mass_of_the_light_of_a_spheroid(driver):
    # The same rotation as in the mass spheroid of the same profile
    from gbkfit.observation import (
        ObservationGroup, ObservationPixelSpectra)
    from gbkfit.params import ParamSpace
    disk = dict(
        type='line_thin_disk', name='gas', rnodes=list(range(0, 13, 2)),
        rptraits=dict(type='exponential'),
        vptraits=dict(type='mass'), dptraits=dict(type='uniform'))
    # In the plane of the bulge
    disk_properties = dict(gas_vsys=0, gas_rpt_a=1, gas_rpt_s=4, gas_dpt_a=15) \
        | {f'gas_{name}': f'bulge_{name}'
           for name in ('xpos', 'ypos', 'posa', 'incl')}

    def evaluate(mass, properties):
        galaxy = galaxy_parser.load(dict(
            components=[BULGE, disk], mass=[mass], distance=DISTANCE))
        group = ObservationGroup([galaxy], [ObservationPixelSpectra(
            size=(24, 24), step=(1, 1),
            spectral=SpectralAxis(
                size=41, step=10, convention='relativistic'))])
        params = ParamSpace.from_properties(
            group.pdescs(), light | disk_properties | properties)
        return group.plan(driver).model_h(params.evaluate())[0][
            'spectra'].data
    upsilon = BULGE_PROPERTIES['mass_stars_upsilon']
    light = {name: value for name, value in BULGE_PROPERTIES.items()
             if name != 'mass_stars_upsilon'}
    mass, _ = bulge_mass(BULGE, BULGE_PROPERTIES)
    total = sersic_light(3, 2, 1.5) * mass.context.kpc_per_arcsec ** 2
    followed = evaluate(STARS, dict(mass_stars_upsilon=upsilon))
    same = evaluate(
        dict(type='spheroid', name='same', profile=dict(type='sersic'),
             shape=dict(type='flattened')),
        dict(mass_same_log_m=np.log10(upsilon * total),
             mass_same_re=1.5 * mass.context.kpc_per_arcsec, mass_same_n=3,
             mass_same_q=0.6))
    np.testing.assert_allclose(
        followed, same, rtol=1e-5, atol=1e-6 * same.max())


@pytest.mark.parametrize('mass, message', [
    (dict(type='traced_spheroid', name='stars', component='gas'),
     "follows the density of a spheroid or a thick bar, but 'gas' is not "
     "one: the mass that follows it is of the type 'disk' or "
     "'traced_disk'"),
    (dict(type='traced_disk', name='stars', component='bulge',
          vertical=dict(type='sech2')),
     "follows the density of a disk or a thin bar, but 'bulge' is not "
     "one: the mass that follows it is of the type 'traced_spheroid'"),
])
def test_a_mass_follows_components_of_its_kind(mass, message):
    disk = dict(
        type='continuum_thin_disk', name='gas', rnodes=[0, 2, 4],
        rptraits=dict(type='exponential'))
    with pytest.raises(ValueError, match=message):
        galaxy_parser.load(dict(
            components=[BULGE, disk], mass=[mass], distance=DISTANCE))


# A round Gaussian of stars of dispersion S arcsec, of Jeans kinematics,
# around a point mass of 10^LOG_M Msun (its own mass left out):
# isotropic (beta_z = 0) and without rotation, the exact sigma^2(r) = G
# M [1 / r - sqrt(pi / 2) / s exp(r^2 / (2 s^2)) erfc(r / (sqrt(2) s))],
# s in kpc
S = 10
LOG_M = 10
JEANS_SPHEROID = dict(
    type='continuum_jeans_spheroid', name='stars', rmax=40,
    profile=dict(type='mge', ngauss=1), alignment='cylindrical')
JEANS_PROPERTIES = dict(
    stars_xpos=0, stars_ypos=0, stars_posa=30, stars_incl=60,
    stars_vsys=1000, stars_i0=[1],
    stars_sigma=[S], stars_q=[1], stars_beta_z=0, stars_kappa=0,
    mass_bh_log_m=LOG_M, distance=10)


def jeans_galaxy(spheroid=JEANS_SPHEROID):
    """
    A galaxy of a spheroid of Jeans kinematics around a point mass.
    """
    return galaxy_parser.load(dict(
        components=[spheroid],
        mass=[dict(type='point', name='bh')], distance=DISTANCE))


def gaussian_sigma(r, s):
    """
    The exact sigma (km/s) at r (kpc) of a Gaussian (s, kpc) above.
    """
    return np.sqrt(G * 10 ** LOG_M * (
        1 / r - np.sqrt(np.pi / 2) / s * np.exp(r ** 2 / (2 * s ** 2))
        * scipy.special.erfc(r / (np.sqrt(2) * s))))


def table_points(tables):
    """The radii and heights (arcsec) of the nodes of Jeans tables."""
    shape = tables.sigma_z.shape
    R = np.exp(tables.lnr_zero + tables.lnr_step * np.arange(shape[0]))
    z = np.exp(tables.lnz_zero + tables.lnz_step * np.arange(shape[1]))
    return np.meshgrid(R, z, indexing='ij')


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
    # beyond the tables of the forces of a mass disk (5 outer radii:
    # 200 kpc for rd = 1 kpc), where its far field pulls: before, they
    # raised. (A disk of 1e8 Msun: from 1e8.5 on, the round isotropic
    # stars have no Jeans solution near its plane, <v_phi^2> < 0 where
    # they are bright, an error since audit 2026-10-31 #8.)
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
    # Round isotropic stars over a thin disk of 1e10 Msun: <v_phi^2> <
    # 0 at a fifth of their peak; their NaN tables were scored as a
    # model without values: audit 2026-10-31 #8
    from gbkfit.params import ModelEvaluationError
    disk = dict(
        type='disk', name='disk', surface=dict(type='exponential'),
        vertical=dict(type='thin'))
    galaxy = galaxy_parser.load(dict(
        components=[JEANS_SPHEROID],
        mass=[dict(type='point', name='bh'), disk], distance=DISTANCE))
    with pytest.raises(ModelEvaluationError, match="negative at"):
        galaxy.plan_stage().evaluate(
            JEANS_PROPERTIES | dict(mass_disk_log_m=10, mass_disk_rd=1))


def test_the_jeans_equations_have_no_solution_at_beta_z_1():
    # sigma_R^2 = sigma_z^2 / (1 - beta_z): no model there, a point
    # that fitters cannot evaluate, not a ZeroDivisionError
    from gbkfit.params import ModelEvaluationError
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
    # Audit 2026-10-31 #7: from kappa about 1.15 on, sigma_phi^2 was
    # negative where rotation dominates, and the whole model NaN
    properties = JEANS_PROPERTIES | dict(
        stars_q=[0.6], stars_beta_z=0.3, stars_kappa=kappa)
    tables = jeans_galaxy().plan_stage().evaluate(properties).states[0]
    speed = np.hypot(tables.vphi, tables.sigma_phi)
    assert np.isfinite(speed).all()
    # All the motion is rotation where capped, of the sign of kappa
    capped = (tables.sigma_phi == 0) & (tables.vphi != 0)
    assert capped.any()
    assert (np.sign(tables.vphi[capped]) == np.sign(kappa)).all()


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


# The Jeans kinematics of a spheroid with its velocity ellipsoid aligned
# with spheres (JAM 9, Cappellari 2026): the same round Gaussian, where
# the two alignments agree (isotropic), and flattened, anisotropic and
# rotating
JEANS_SPHERICAL = JEANS_SPHEROID | dict(alignment='spherical')
SPHERICAL_PROPERTIES = {
    name: value for name, value in JEANS_PROPERTIES.items()
    if name != 'stars_beta_z'} | dict(stars_gamma=0)
# sigma_theta / sigma_r from ratio on the midplane to 1 / ratio on the
# axis, the stand-in of C26 eq 37 for cylinders
EQ37 = '1 - ratio**(-2 * np.cos(2 * theta))'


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
    from gbkfit.model.components.spheroids import (
        _jeans_march, _jeans_spectral, _jeans_sph)
    make = dict(spectral=_jeans_spectral.spectral_groundwork,
                march=_jeans_march.march_groundwork)[solver]
    groundwork = make(_PowerLight(g, q), 10.0, _Kepler(), 1.0)
    tables = _jeans_sph.spherical_tables(
        groundwork, lambda r, theta: np.full(np.shape(r), beta), 0.0, 0.0,
        'test')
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
    from gbkfit.model.components.spheroids import (
        _jeans_cyl, _jeans_spectral, _jeans_sph)
    from gbkfit.model.components.light_profiles import LightMGE
    light = LightMGE(1).light(dict(i0=[1.0], sigma=[1.0], q=[0.3]), 1.0)
    groundwork = _jeans_spectral.spectral_groundwork(
        light, 20.0, _Kepler(), 1.0)
    r_out = np.exp(groundwork.lnr_max)
    assert r_out < 20
    tables = _jeans_sph.spherical_tables(
        groundwork, lambda r, theta: np.zeros(np.shape(r)), 0.0, 0.0, 'test')
    cylinders = _jeans_cyl.cylindrical_tables(
        dict(beta_z=0.0, kappa=0.0),
        _jeans_cyl.cylindrical_groundwork(light, 20.0, _Kepler(), 1.0))
    R = np.geomspace(0.05, r_out / 2, 20)
    np.testing.assert_allclose(
        tables.midplane(R)[1], cylinders.midplane(R)[1], rtol=0.01)


def test_the_march_jeans_tables_have_motion_where_the_light_ends():
    # A light given at nodes ends at its last node: the slopes of the
    # pressure at its last lit points are one-sided (they used to take
    # the unlit points beyond, and leave those points still); an
    # isotropic model has sigma_phi = sigma_r there, as everywhere
    from gbkfit.model.components.spheroids import _jeans_march, _jeans_sph
    from gbkfit.model.components.light_profiles import (
        LightNodewise)
    profile = LightNodewise().on_nodes(np.array([0.0, 1, 2, 3, 4]), 'linear')
    light = profile.light(dict(i=[1.0, 0.6, 0.3, 0.1]), 0.7)
    groundwork = _jeans_march.march_groundwork(light, 6.0, _Kepler(), 1.0)
    tables = _jeans_sph.spherical_tables(
        groundwork, lambda r, theta: np.zeros(np.shape(r)), 0.0, 0.0, 'test')
    nu = groundwork.nu[:groundwork.ninner + 1:_jeans_march._SUB]
    lit = nu > np.finfo(np.float32).eps * nu.max()
    assert np.all(tables.sigma_phi[lit] > 0)
    assert np.all(tables.sigma_r[lit] > 0)


def test_the_cylindrical_anisotropy_is_below_1():
    # sigma_R^2 = sigma_z^2 / (1 - beta_z): no model at beta_z = 1
    from gbkfit.model.components.spheroids._jeans_cyl import CylindricalJeans
    valid = CylindricalJeans(10.0).pdescs()['beta_z'].valid_range()
    assert valid.contains(0.999) and not valid.contains(1)


def test_the_solver_of_the_spherical_jeans_tables_is_that_of_the_light():
    # The spectral one of C26 for light that goes on at every radius,
    # the integral along the characteristics for light that ends, at
    # nodes
    from gbkfit.model.components.spheroids import (
        _jeans_march, _jeans_spectral, _jeans_sph)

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
    from gbkfit.model.components.spheroids import _jeans_spectral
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


def test_a_cube_of_stars_sees_their_spherical_jeans_ellipsoid(
        driver, evaluate_cases):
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
        driver, evaluate_cases):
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


def test_float32_stars_keep_their_dispersion_at_a_large_vsys(
        driver, evaluate_cases):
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
        driver, evaluate_cases):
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
def test_what_sees_the_stars_of_a_spheroid(driver, evaluate_cases,
                                           change, message):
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
    from modelutils import group_plan
    with pytest.raises(ValueError, match=message):
        group_plan([stars_cube(driver, component)])


def test_an_image_sees_the_stars_of_a_spheroid(driver, evaluate_cases):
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
        make_grid((32, 32)), IMAGE_SPECTRAL_AXIS, DepthAxis(40, 2, -39))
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


def test_the_stars_move_as_their_traits(driver, evaluate_cases):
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
        driver, evaluate_cases):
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
        driver, evaluate_cases, tmp_path):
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
    from orbit_mock.mocks import MockGalaxy
    from orbit_mock.profiles import Hernquist
    return MockGalaxy(
        Hernquist(HERNQUIST_LIGHT, HERNQUIST_A), HERNQUIST_UPSILON,
        HERNQUIST_BH)


def hernquist_mge(a, ngauss=60):
    """
    The dispersions (arcsec) and the peak surface brightnesses of an MGE
    of the Hernquist profile of the scale radius a (arcsec), of unit
    light: Gaussians of dispersions geometric from 1e-5 a to 1e3 a, of
    the amplitudes of least squares of the relative error, within 3e-4
    from 1e-3 a to 30 a.
    """
    sigma = np.geomspace(1e-5 * a, 1e3 * a, ngauss)
    r = np.geomspace(3e-6 * a, 3e3 * a, 800)
    density = a / (2 * np.pi * r * (r + a) ** 3)
    design = np.exp(-r[:, None] ** 2 / (2 * sigma ** 2)) / density[:, None]
    scale = np.abs(design).max(axis=0)
    amplitudes = scipy.optimize.lsq_linear(
        design / scale, np.ones_like(r), bounds=(0, np.inf), tol=1e-14,
        max_iter=20000).x / scale
    return sigma, amplitudes * np.sqrt(2 * np.pi) * sigma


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
        driver, evaluate_cases):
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


def test_a_spheroid_can_be_dust(driver):
    # Its density the optical depth of its dust: e.g. a dusty halo,
    # which dims the disk in it
    import gbkfit.params
    from gbkfit.model import Extras
    from gbkfit.observation import (
        Depth, ObservationGroup, ObservationPixelBrightness)
    disk = dict(
        type='continuum_thin_disk', name='stars', loose=False,
        tilted=False, rnodes=list(range(0, 9)),
        rptraits=dict(type='exponential'))
    halo = dict(
        type='dust_spheroid', name='halo', rmax=12,
        profile=dict(type='sersic'))
    galaxy = galaxy_parser.load(dict(components=[disk, halo]))
    assert galaxy.components()[1].dump()['type'] == 'dust_spheroid'
    plan = ObservationGroup([galaxy], [ObservationPixelBrightness(
        size=(24, 24), depth=Depth(step=0.5))]).plan(driver)

    def light(tau):
        params = gbkfit.params.ParamSpace.from_properties(
            plan.group().pdescs(), dict(
                stars_xpos=0, stars_ypos=0, stars_posa=0, stars_incl=30,
                stars_rpt_a=1, stars_rpt_s=2, halo_xpos=0, halo_ypos=0,
                halo_re=3, halo_n=1, halo_ie=tau))
        return float(plan.model_h(params.evaluate(), Extras())[0][
            'brightness'].data.sum())
    clear, dimmed = light(0), light(0.3)
    assert 0 < dimmed < 0.9 * clear
