"""
Tests for the light of the narrow peaks of smooth components
(see components.peaks): the centre of a bulge or of a small disk, and
the blobs of a disk have the same light wherever they are in a pixel,
that of the pixels of their exact profiles.
"""

import numpy as np
import pytest
import scipy.special

from gbkfit.math.curves import (
    BrokenExponential, CoreSersic, Ferrers, sersic_b)


SIZE = 24

# Where the peaks are in a pixel (in pixels from its centre): on its
# centre, on a corner, on an edge, and in between
PLACES = [(0, 0), (0.5, 0.5), (0.5, 0), (0.13, -0.37), (-0.28, 0.06)]

KINEMATICS = dict(
    vptraits=dict(type='uniform', direction='tan'),
    dptraits=dict(type='uniform'))
RINGS = dict(rnodes=[0, 10, 40])
BULGE = dict(
    type='continuum_spheroid', profile=dict(type='sersic'),
    shape=dict(type='flattened'), rmax=200)
THIN = dict(
    type='continuum_thin_disk', rptraits=dict(type='exponential'), **RINGS)
THICK = THIN | dict(
    type='continuum_thick_disk', rhtraits=dict(type='gauss', zmax=2))
BLOBS = dict(rptraits=dict(type='mixture_ggauss', nblobs=2))


def exact(profile, x, y, q=1.0, posa=0.0):
    """
    The mean over each pixel of profile(m), m the elliptical distance
    from (x, y) of an ellipse of the axis ratio q along posa: by
    Gauss-Legendre in squares that are halved near the centre.
    """
    nodes, weights = np.polynomial.legendre.leggauss(4)
    nodes_x, nodes_y = (nodes.ravel() for nodes in np.meshgrid(nodes, nodes))
    weights = np.outer(weights, weights).ravel() / 4
    p = np.radians(posa)

    def distance(px, py):
        px, py = px - x, py - y
        return np.hypot(
            -px * np.sin(p) + py * np.cos(p),
            (px * np.cos(p) + py * np.sin(p)) / q)

    pixel = np.arange(SIZE ** 2)
    py, px = (axis.ravel() - (SIZE - 1) / 2 for axis in np.indices(
        (SIZE, SIZE)))
    light = np.zeros(SIZE ** 2)
    half = 0.5
    for level in range(20):
        near = (distance(px, py) < 3 * half / q) & (level < 19)
        far = ~near
        np.add.at(light, pixel[far], 4 * half ** 2 * profile(distance(
            px[far, None] + half * nodes_x,
            py[far, None] + half * nodes_y)) @ weights)
        half /= 2
        pixel = pixel[near].repeat(4)
        px = (px[near, None] + half * np.array([-1, 1, -1, 1])).ravel()
        py = (py[near, None] + half * np.array([-1, -1, 1, 1])).ravel()
    return light.reshape(SIZE, SIZE)


def image(driver, evaluate_cases, components, properties, **options):
    """The image of components on pixels of 1 arcsec."""
    (data,), _ = evaluate_cases([dict(
        driver=dict(type=driver.type()),
        observation=dict(
            type='pixel_brightness', size=[SIZE, SIZE], step=[1, 1]) | options,
        galaxy=dict(components=components))], properties)
    return np.asarray(data['brightness'].data, float)


def assert_same_pixels(actual, desired, tolerance=5e-3):
    """
    Check the light of an image: to the tolerance in its brightest pixel
    and in all. A pixel far from a peak has the light at its centre, so
    that it differs by the curvature of a steep profile over the pixel.
    """
    peak = np.unravel_index(desired.argmax(), desired.shape)
    assert actual[peak] == pytest.approx(desired[peak], rel=tolerance)
    np.testing.assert_allclose(
        actual, desired, rtol=0.03, atol=tolerance * desired.max())
    assert actual.sum() == pytest.approx(desired.sum(), rel=tolerance)


@pytest.mark.parametrize('evaluation', ['plane', 'depth'])
@pytest.mark.parametrize('n, re, q', [(1, 2, 0.6), (4, 2, 0.3), (6, 4, 0.7)])
def test_a_bulge_is_the_mean_of_its_pixels(
        driver, evaluate_cases, force_evaluation, evaluation, n, re, q):
    force_evaluation(evaluation)
    b, incl = sersic_b(n), 70
    qp = np.sqrt(np.cos(np.radians(incl)) ** 2
                 + (q * np.sin(np.radians(incl))) ** 2)
    for x, y in PLACES:
        actual = image(driver, evaluate_cases, [BULGE], dict(
            xpos=x, ypos=y, posa=30, incl=incl, ie=1, re=re, n=n, q=q))
        assert_same_pixels(actual, exact(
            lambda m: np.exp(-b * ((m / re) ** (1 / n) - 1)) / qp,
            x, y, qp, posa=30))


@pytest.mark.parametrize('disk, incl', [(THIN, 60), (THICK, 0)])
@pytest.mark.parametrize('scale', [1, 2.5])
def test_the_centre_of_a_small_disk_is_the_mean_of_its_pixels(
        driver, evaluate_cases, disk, incl, scale):
    q = np.cos(np.radians(incl))
    height = dict(rht_s=0.3) if disk is THICK else {}
    for x, y in PLACES:
        actual = image(driver, evaluate_cases, [disk], height | dict(
            xpos=x, ypos=y, posa=30, incl=incl, rpt_a=1, rpt_s=scale))
        assert_same_pixels(
            actual, exact(lambda m: np.exp(-m / scale) / q, x, y, q, 30))


@pytest.mark.parametrize('type_, params, curve, tolerance', [
    ('broken_exponential', dict(s1=1, s2=3, rb=2, w=0.5),
     BrokenExponential(1, 3, 2, 0.5), 5e-3),
    ('core_sersic', dict(re=4, n=4, rb=0.3, g=0.5, b=5),
     CoreSersic(4, 4, 0.3, 0.5, 5), 5e-3),
    # One that ends within a pixel
    ('ferrers', dict(rout=0.9, b=2), Ferrers(0.9, 2), 0.025)])
def test_the_centre_of_a_curve_is_the_mean_of_its_pixels(
        driver, evaluate_cases, type_, params, curve, tolerance):
    # In a disk and in a sphere alike
    q = np.cos(np.radians(60))
    disk = THIN | dict(rptraits=dict(type=type_))
    bulge = BULGE | dict(profile=dict(type=type_), shape=dict(type='sphere'))
    amplitude = dict(
        broken_exponential='i0', core_sersic='ib', ferrers='i0')[type_]
    for x, y in PLACES:
        actual = image(driver, evaluate_cases, [disk], dict(
            xpos=x, ypos=y, posa=30, incl=60, rpt_a=1)
            | {f'rpt_{name}': value for name, value in params.items()})
        assert_same_pixels(actual, exact(
            lambda m: np.exp(curve.log_value(m)) / q, x, y, q, 30),
            tolerance)
        actual = image(driver, evaluate_cases, [bulge], params | {
            'xpos': x, 'ypos': y, amplitude: 1})
        assert_same_pixels(actual, exact(
            lambda m: np.exp(curve.log_value(m)), x, y), tolerance)


@pytest.mark.parametrize('disk', [THIN, THICK], ids=['thin', 'thick'])
def test_blobs_are_the_means_of_their_pixels(driver, evaluate_cases, disk):
    # Two steep blobs (as a Sersic of an index of 4 and one of 2), a
    # pixel and a half apart: each has its light in the pixels of the
    # other too
    b, scale = np.array([0.25, 0.5]), np.array([2e-4, 0.05])
    height = dict(rht_s=0.3) if disk is THICK else {}
    for x, y in PLACES:
        blobs = np.array([(4 + x, 2 + y), (5.3 + x, 2.7 + y)])
        actual = image(
            driver, evaluate_cases, [disk | BLOBS], height | dict(
                xpos=0, ypos=0, posa=0, incl=0, rpt_a=[3, 1], rpt_b=b,
                rpt_r=np.hypot(*blobs.T), rpt_s=scale, rpt_q=[1, 1],
                rpt_t=np.degrees(np.arctan2(-blobs[:, 0], blobs[:, 1])),
                rpt_p=[0, 0]))
        assert_same_pixels(actual, sum(
            a * exact(lambda m: np.exp(-(m / s) ** p), *blob)
            for a, s, p, blob in zip((3, 1), scale, b, blobs)))


def test_the_light_of_a_blob_on_an_inclined_disk(driver, evaluate_cases):
    # Its total light: 2 pi s^2 Gamma(2 / b) / b in the plane of the
    # disk, and in the galaxy that is seen from another side
    b, scale = 0.5, 0.05
    total = 2 * np.pi * scale ** 2 * scipy.special.gamma(2 / b) / b
    for disk, height in ((THIN, {}), (THICK, dict(rht_s=0.3))):
        for x, y in PLACES:
            actual = image(
                driver, evaluate_cases, [disk | BLOBS], height | dict(
                    xpos=x, ypos=y, posa=40, incl=55, rpt_a=[1, 0],
                    rpt_r=[4, 1], rpt_t=[70, 0], rpt_s=[scale, 1],
                    rpt_b=[b, 1], rpt_q=[1, 1], rpt_p=[0, 0]))
            assert actual.sum() == pytest.approx(total, rel=1e-2)


def test_the_light_does_not_jump_as_a_peak_moves(driver, evaluate_cases):
    # Across the edge of a pixel, where its area moves by a pixel, and
    # as its width grows, where its area goes
    def bulge(x, re=2.0, n=4.0):
        return image(driver, evaluate_cases, [BULGE], dict(
            xpos=x, ypos=0.2, posa=30, incl=70, ie=1, re=re, n=n, q=0.5),
            dtype='float64')

    step = 1e-4
    for models in (
            [bulge(0.5 + k * step) for k in range(-3, 4)],
            [bulge(0.1, re=re, n=1) for re in np.geomspace(4, 20, 81)]):
        models = np.array(models) / np.max(models[0])
        changes = np.abs(np.diff(models, axis=0)).max(axis=(1, 2))
        assert changes.max() < 3 * np.median(changes) + 1e-6


def spectra(driver, evaluate_cases, components, properties, **options):
    """
    The spectral cube of components on pixels of 1 arcsec, and its extra
    outputs.
    """
    (data,), extra = evaluate_cases([dict(
        driver=dict(type=driver.type()),
        observation=dict(
            type='pixel_spectra', size=[12, 12], step=[1, 1],
            spectral=dict(size=30, step=40, convention='radio')) | options,
        depth=dict(step=0.5),
        galaxy=dict(components=components))], properties)
    return np.asarray(data['spectra'].data, float), extra


GAS_BULGE = BULGE | dict(
    type='line_spheroid', name='gas', rmax=20, **KINEMATICS)
GAS_DISK = THICK | dict(type='line_thick_disk', name='gas', **KINEMATICS)
DUST = THICK | dict(type='dust_thick_disk', name='dust')
SPECTRA_PROPERTIES = dict(
    gas_xpos=0.2, gas_ypos=-0.4, gas_posa=30, gas_incl=60, gas_vsys=0,
    gas_ie=1, gas_re=2, gas_n=3, gas_q=0.6, gas_vpt_vt=100, gas_dpt_a=80,
    gas_rpt_a=1, gas_rpt_s=1.5, gas_rht_s=0.4, gas_op_a=0.02, dust_xpos=0.2,
    dust_ypos=-0.4, dust_posa=30, dust_incl=60, dust_rpt_a=1, dust_rpt_s=2,
    dust_rht_s=0.3)


def properties_of(components):
    """The parameters of SPECTRA_PROPERTIES that components have."""
    from gbkfit.model import galaxy_parser
    pdescs = galaxy_parser.load(dict(components=components)).pdescs()
    return {k: v for k, v in SPECTRA_PROPERTIES.items() if k in pdescs}


@pytest.mark.parametrize('evaluation', ['depth', 'transfer'])
@pytest.mark.parametrize('components, tolerance', [
    ([GAS_BULGE], 0.01), ([GAS_DISK], 0.01), ([GAS_BULGE, DUST], 0.08),
    ([GAS_DISK, DUST], 0.03)],
    ids=['bulge', 'disk', 'bulge-dust', 'disk-dust'])
def test_the_spectra_of_a_pixel_are_those_of_finer_pixels(
        driver, evaluate_cases, force_evaluation, components, tolerance,
        evaluation):
    # The mean of pixels 5 times finer. The dust is even across a pixel,
    # also where it is much denser on one side. The march of radiative
    # transfer has one line for each pixel (or voxel), not the lines of
    # its points.
    force_evaluation(evaluation)
    if evaluation == 'transfer':
        tolerance = max(tolerance, 0.04)
    properties = properties_of(components)
    actual, _ = spectra(driver, evaluate_cases, components, properties)
    fine, _ = spectra(
        driver, evaluate_cases, components, properties,
        oversampling=[5, 5, 1])
    np.testing.assert_allclose(
        actual, fine, rtol=0, atol=tolerance * fine.max())
    assert actual.sum() == pytest.approx(fine.sum(), rel=1e-2)


@pytest.mark.parametrize('components', [
    [GAS_BULGE, DUST], [GAS_DISK, DUST]], ids=['bulge', 'disk'])
def test_the_extra_outputs_have_the_light_of_the_model(
        driver, evaluate_cases, force_evaluation, components):
    force_evaluation('depth')
    model, extra = spectra(
        driver, evaluate_cases, components, properties_of(components))
    light = extra.get('obdata', component='gas').data
    np.testing.assert_allclose(
        light.sum(axis=0), 40 * model.sum(axis=0), rtol=1e-2,
        atol=1e-3 * light.sum(axis=0).max())
    # The gas moves by at most its speed, seen at its inclination
    velocity = extra.get('vdata', component='gas').data
    assert np.nanmax(np.abs(velocity)) < 100
