"""
Tests for the option subpixels of the observations on the sky: the light
of each pixel is the mean of n x n points in it (see pixel_points).
"""

import numpy as np
import pytest

from gbkfit.config import ConfigError
from gbkfit.dataset import UVCoverage
from gbkfit.model import galaxy_parser
from gbkfit.model.components.plan import pixel_points
from gbkfit.observation import ObservationGroup, observation_parser
from modelutils import observation_group


# Smooth components without a narrow peak (whose pixels take their
# means, see test_peaks), dust and components whose light is all in the
# pixels that hold it, and their parameters
KINEMATICS = dict(
    vptraits=dict(type='arctan', direction='tan'),
    dptraits=dict(type='uniform'))
RINGS = dict(loose=False, tilted=False, rnodes=dict(max=10, sep=1))
THIN = dict(
    type='line_thin_disk', name='gas', rptraits=dict(type='gauss'),
    **RINGS, **KINEMATICS)
THICK = THIN | dict(
    type='line_thick_disk', rhtraits=dict(type='sech2', zmax=5))
CONE = dict(
    type='line_cone', name='gas', rnodes=[0, 1, 3, 6],
    rptraits=dict(type='uniform'), rhtraits=dict(type='gauss', zmax=1),
    vptraits=dict(type='uniform', direction='out'),
    dptraits=dict(type='uniform'))
SPHEROID = dict(
    type='line_spheroid', name='gas', rmax=8,
    profile=dict(type='mge', ngauss=1),
    vptraits=dict(type='uniform', direction='tan'),
    dptraits=dict(type='uniform'))
CLOUDS = THICK | dict(clouds=dict(type='fixed_count', nclouds=20_000))
DUST = dict(
    type='dust_thick_disk', name='dust', rptraits=dict(type='gauss'),
    rhtraits=dict(type='sech2', zmax=5), **RINGS)
POINT = dict(
    type='line_point', name='nucleus', kinematics=dict(type='gauss'))
SELF_ABSORBING = THICK | dict(
    self_absorption=dict(coefficients=dict(type='uniform')))

GEOMETRY = dict(xpos=0.3, ypos=-0.6, posa=30, incl=60)
PROPERTIES = {f'gas_{k}': v for k, v in GEOMETRY.items()} | {
    f'dust_{k}': v for k, v in GEOMETRY.items()} | dict(
    gas_vsys=0, gas_rpt_a=1, gas_rpt_s=2.5, gas_rht_s=0.4, gas_vpt_rt=2,
    gas_vpt_vt=150, gas_vpt_vo=150, gas_dpt_a=20, gas_wall=30, gas_i0=[1],
    gas_sigma=[3], gas_q=[0.6], gas_op_a=0.02, dust_rpt_a=0.5,
    dust_rpt_s=3, dust_rht_s=0.3, nucleus_xpos=0.3, nucleus_ypos=-0.6,
    nucleus_flux=5, nucleus_vsys=30, nucleus_disp=25)

# Pixels that are not square, on a grid turned on the sky
STEP, ROTA = (1.0, 1.5), 25.0


def model(evaluate_cases, driver, components, subpixels=1, move=(0, 0),
          **options):
    """
    The spectral cube of components (its double precision tells the
    points apart from rounding), and its extra outputs, with the centres
    of the components moved on the sky by an offset along the axes of
    the pixels (in pixels).
    """
    case = dict(
        driver=dict(type=driver.type()),
        observation=dict(
            type='pixel_spectra', size=[24, 20], step=STEP, rota=ROTA,
            spectral=dict(size=21, step=20, convention='relativistic'),
            dtype='float64', subpixels=subpixels) | options,
        galaxy=dict(components=components))
    pdescs = observation_group([case]).pdescs()
    properties = {k: v for k, v in PROPERTIES.items() if k in pdescs}
    x, y = np.multiply(move, STEP)
    cos, sin = np.cos(np.deg2rad(ROTA)), np.sin(np.deg2rad(ROTA))
    for component in components:
        properties[f"{component['name']}_xpos"] += x * cos - y * sin
        properties[f"{component['name']}_ypos"] += x * sin + y * cos
    data, extra = evaluate_cases([case], properties)
    return np.asarray(data[0]['spectra'].data), extra


@pytest.mark.parametrize('subpixels', [1, 2, 3, 5])
def test_no_two_points_of_a_pixel_share_a_row_or_a_column(subpixels):
    points = pixel_points(subpixels)
    assert len(points) == subpixels ** 2
    assert sum(p.weight for p in points) == pytest.approx(1)
    xy = np.array([(p.x, p.y) for p in points])
    np.testing.assert_allclose(xy.mean(axis=0), 0, atol=1e-15)
    # One in each square of the pixel, and in each of n^2 rows and
    # columns
    squares = np.floor((xy + 0.5) * subpixels).astype(int)
    assert len({tuple(square) for square in squares}) == len(points)
    for axis in xy.T:
        lines = np.sort((axis + 0.5) * len(points) - 0.5)
        np.testing.assert_allclose(lines, range(len(points)), atol=1e-12)


@pytest.mark.parametrize('components', [
    [THIN], [THICK], [CONE], [SPHEROID], [THICK, DUST], [SELF_ABSORBING]],
    ids=['thin', 'thick', 'cone', 'spheroid', 'dust', 'transfer'])
def test_a_pixel_is_the_mean_of_its_points(
        driver, evaluate_cases, components):
    # A point of each pixel at an offset sees what its centre sees of
    # the components moved the other way: each with its own opacity in
    # front of it
    actual, _ = model(evaluate_cases, driver, components, subpixels=2)
    desired = sum(
        point.weight * model(
            evaluate_cases, driver, components, move=(-point.x, -point.y))[0]
        for point in pixel_points(2))
    centre, _ = model(evaluate_cases, driver, components)
    peak = desired.max()
    np.testing.assert_allclose(actual, desired, rtol=0, atol=1e-10 * peak)
    assert np.abs(centre - desired).max() > 1e-3 * peak


def test_subpixels_approach_the_mean_of_the_pixels(driver, evaluate_cases):
    # Against a grid 12 times finer, whose mean is that of its centres
    exact, _ = model(evaluate_cases, driver, [THIN], oversampling=[12, 12, 1])
    errors = [
        np.abs(model(evaluate_cases, driver, [THIN], n)[0] - exact).sum()
        / exact.sum()
        for n in (1, 2, 3)]
    assert errors[1] < errors[0] / 4
    assert errors[2] < errors[1] / 2


@pytest.mark.parametrize('components', [[CLOUDS], [POINT]],
                         ids=['clouds', 'point'])
def test_light_that_is_all_in_its_pixels_takes_no_subpixels(
        driver, evaluate_cases, components):
    np.testing.assert_array_equal(
        model(evaluate_cases, driver, components, subpixels=3)[0],
        model(evaluate_cases, driver, components)[0])


@pytest.mark.parametrize('opacity', [[], [DUST]], ids=['clear', 'dust'])
def test_the_flux_of_a_point_is_kept_beside_a_smooth_disk(
        driver, evaluate_cases, opacity):
    # The point alone has the same light in both; behind dust, that of
    # the dust at each point of its pixels
    both, disk = (
        model(evaluate_cases, driver, components + opacity, subpixels=2)[0]
        for components in ([THIN, POINT], [THIN]))
    point, _ = model(evaluate_cases, driver, [POINT] + opacity, subpixels=2)
    np.testing.assert_allclose(
        both - disk, point, rtol=0, atol=1e-10 * both.max())
    clear, _ = model(evaluate_cases, driver, [POINT])
    if opacity:
        assert 0.3 * clear.sum() < point.sum() < 0.95 * clear.sum()
    else:
        assert point.sum() == pytest.approx(clear.sum(), rel=1e-10)


@pytest.mark.parametrize('components', [
    [THICK], [THICK, DUST], [SELF_ABSORBING]],
    ids=['depth', 'dust', 'transfer'])
def test_the_extra_outputs_are_those_at_the_centres(
        driver, evaluate_cases, components):
    data, extra = model(evaluate_cases, driver, components, subpixels=2)
    centre_data, centre = model(evaluate_cases, driver, components)
    assert np.any(data != centre_data)
    names = [(e.name, e.ids) for e in extra]
    assert names == [(e.name, e.ids) for e in centre]
    compared = 0
    for actual, desired in zip(extra, centre):
        if 'galaxy' in desired.ids:
            compared += 1
            np.testing.assert_array_equal(
                actual.value.data, desired.value.data)
    assert compared


def test_an_image_takes_subpixels(driver, evaluate_cases):
    stars = dict(
        type='continuum_thin_disk', name='gas',
        rptraits=dict(type='exponential'), **RINGS)

    def image(**options):
        case = dict(
            driver=dict(type=driver.type()),
            observation=dict(
                type='pixel_brightness', size=[24, 20], dtype='float64')
            | options,
            galaxy=dict(components=[stars]))
        return evaluate_cases([case], {
            k: PROPERTIES[k] for k in observation_group([case]).pdescs()
        })[0][0]['brightness'].data

    exact = image(oversampling=[12, 12])
    centre, points = (
        np.abs(image(subpixels=n) - exact).sum() for n in (1, 3))
    assert points < centre / 8


def test_visibilities_take_no_subpixels():
    coverage = UVCoverage(
        [[100.0, 0.0, 0.0]], np.array([1.4e9, 1.401e9]), (150, -30), 'lsrk',
        '1.42 GHz')
    with pytest.raises(ValueError, match="they take no subpixels"):
        observation_parser.load(dict(
            type='visibilities', coverage=coverage, fov=8, subpixels=2))


def test_lenses_take_no_subpixels():
    from gbkfit.lensing import Lens, LensDeflectionMap
    galaxy = galaxy_parser.load(dict(redshift=1.0, components=[THIN]))
    lens = Lens('lens', 0.3, LensDeflectionMap(
        np.ones((40, 40)), np.zeros((40, 40))))
    observation = observation_parser.load(dict(
        type='pixel_spectra', size=[8, 8], subpixels=2,
        spectral=dict(size=5, step=10, convention='radio')))
    with pytest.raises(
            ValueError, match="subpixels does not apply through lenses"):
        ObservationGroup([galaxy], [observation], [lens])


def test_subpixels_are_in_the_configuration():
    info = dict(
        type='pixel_spectra', size=[8, 8],
        spectral=dict(size=5, step=10, convention='radio'))
    assert observation_parser.load(info).subpixels() == 1
    observation = observation_parser.load(info | dict(subpixels=3))
    assert observation.dump()['subpixels'] == 3
    with pytest.raises(ConfigError, match="subpixels: must be at least 1"):
        observation_parser.load(info | dict(subpixels=0))
