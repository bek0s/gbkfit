"""
Tests for the light of spheroids, against their exact projections.
"""

import copy
import re

import numpy as np
import pytest

import gbkfit.params
from gbkfit.config import ConfigError
from gbkfit.math.curves import Sersic, sersic_b
from gbkfit.model import (
    Additive, ContinuumSpheroid, Extras, component_parser, galaxy_parser)
from gbkfit.model.components.light_profiles import _checked_terms
from gbkfit.model.mass.spherical import NodewiseSigma, curve_sphere
from gbkfit.observation import (
    Depth, ObservationGroup, ObservationPixelBrightness)
from gbkfit.params import ModelEvaluationError
from support.models import evaluate_cases
from support.spheroids import (
    BRIGHTNESS, CURVES, GEOMETRY, NODES, STEP, image, nodewise_brightness,
    nodewise_light, sersic_light)


# The distance from the centre beyond which a pixel holds the light at
# its centre (arcsec): before it, it can hold its mean (see test_peaks)
AWAY = 5 * np.hypot(STEP, STEP)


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


def test_a_flattened_sersic_spheroid_projects_exactly(
        driver, force_evaluation):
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
        driver, force_evaluation):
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
        driver, caplog, profile, properties):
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


@pytest.mark.parametrize('type_', CURVES)
def test_without_a_depth_axis_a_curve_is_its_exact_projection(
        driver, type_):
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
        driver, force_evaluation, type_, params):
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


def nodewise_spheroid(interp):
    """A flattened spheroid of a nodewise profile on NODES."""
    return dict(
        type='continuum_spheroid', profile=dict(type='nodewise'),
        shape=dict(type='flattened'), rnodes=NODES, interp=interp,
        rmax=NODES[-1])


@pytest.mark.parametrize('interp', ['linear', 'akima', 'pchip'])
def test_without_a_depth_axis_a_nodewise_spheroid_is_its_brightness(
        driver, interp):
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
        driver, force_evaluation, interp, dtype):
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


def test_a_nodewise_spheroid_has_one_set_of_nodes():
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
        driver):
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
        driver, force_evaluation, dtype):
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
        driver, force_evaluation, q):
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
    cut = component_parser.load(
        dict(spheroid)).extent_cut(properties).share
    assert 0.1 < cut < 0.9
    assert flux == pytest.approx(2 * np.pi * 9 * (1 - cut), rel=1e-2)


@pytest.mark.parametrize('rmax, warns', [(4, True), (12, False)])
def test_a_warning_says_when_rmax_cuts_the_light(
        driver, force_evaluation, caplog, rmax, warns):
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
        driver, force_evaluation, caplog, q, warns):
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
        driver, force_evaluation, profile, properties):
    # Out of the valid ranges of their parameters, and an error of the
    # light if a tie gives one (its NaN light was scored as a model
    # without values)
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


def test_a_spheroid_can_be_dust(driver):
    # Its density the optical depth of its dust: e.g. a dusty halo,
    # which dims the disk in it
    disk = dict(
        type='continuum_thin_disk', name='stars',
        rnodes=list(range(0, 9)),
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
