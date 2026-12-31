"""
The radial density and rotation traits of disks, as the native kernels
draw them, against their formulas (those of their docstrings, written
here again): the light and the line-of-sight velocity of each pixel of a
thin disk, seen inclined, at the radius and azimuth of the point of the
disk it sees.

The kernels are C++ code apart from the Python of the traits (whose
formulas tests/unit/test_traits.py checks through the clouds), so these
check that the two say the same; the member cases (test_members.py)
check that neither changes.
"""

import numpy as np
import pytest

from gbkfit.math.curves import BrokenExponential, CoreSersic


# Off the centre of a pixel (where the azimuth is undefined), inclined
GEOMETRY = dict(xpos=0.25, ypos=-0.25, posa=30, incl=60, vsys=0)

# The nodes of the disk reach beyond the grid (whose corners are at some
# 32 arcsec in its plane), so that no pixel sees its tail
RNODES = list(range(0, 49, 4))


def case(driver, rptraits, vptraits):
    """
    A thin disk of lines, seen in a cube of float64, sampled once at the
    centre of each pixel: each pixel sees one point of the disk.
    """
    return dict(
        driver=dict(type=driver.type()),
        galaxy=dict(components=[dict(
            type='line_thin_disk', loose=False, tilted=False,
            rnodes=RNODES, rptraits=rptraits, vptraits=vptraits,
            dptraits=dict(type='uniform'))]),
        observation=dict(
            type='pixel_spectra', size=[32, 32], step=[1, 1],
            spectral=dict(size=80, step=10, convention='relativistic'),
            oversampling=[1, 1, 1], dtype='float64', fft_dtype='float64'))


def disk_coordinates(grid_data):
    """
    The radius and the cosine of the azimuth (from the receding major
    axis) of the point of the thin disk of GEOMETRY that each pixel of a
    2D extra output sees: the major axis at posa from north (+y) towards
    -x, the far side at y > 0 of the disk (see the package docstring of
    gbkfit.model.components.traits).
    """
    coords = grid_data.coords
    y, x = np.meshgrid(*(
        (np.arange(size) - coords.rpix[axis]) * coords.step[axis]
        + coords.rval[axis]
        for axis, size in zip((1, 0), grid_data.data.shape[-2:])),
        indexing='ij')
    p, i = np.radians(GEOMETRY['posa']), np.radians(GEOMETRY['incl'])
    x, y = x - GEOMETRY['xpos'], y - GEOMETRY['ypos']
    major = -x * np.sin(p) + y * np.cos(p)
    far = (-x * np.cos(p) - y * np.sin(p)) / np.cos(i)
    radius = np.hypot(major, far)
    return radius, major / radius


def maps(driver, evaluate_cases, rptraits, vptraits, properties):
    """
    The light and the velocity maps of the disk, and its coordinates.
    """
    _, extra = evaluate_cases(
        [case(driver, rptraits, vptraits)], GEOMETRY | properties)
    light = extra.get('bdata', component='component0')
    velocity = extra.get('vdata', component='component0')
    radius, cos_theta = disk_coordinates(velocity)
    return light.data, velocity.data, radius, cos_theta


def _nfw(u):
    return (np.log1p(u) - u / (1 + u)) / u


_NFW_MAX = _nfw(2.16258)

# Each rotation curve of a tangential speed: its trait, its parameters
# (vpt_*) and its formula v(r)
ROTATION = {
    'uniform': (dict(vt=150), lambda r: np.full_like(r, 150.0)),
    'arctan': (dict(rt=4, vt=200),
               lambda r: 200 * 2 / np.pi * np.arctan(r / 4)),
    'boissier': (dict(rt=4, vt=200), lambda r: 200 * (1 - np.exp(-r / 4))),
    'tanh': (dict(rt=4, vt=200), lambda r: 200 * np.tanh(r / 4)),
    'lramp': (dict(rt=6, vt=180), lambda r: 180 * np.minimum(r / 6, 1)),
    'iso': (dict(rt=4, vt=200),
            lambda r: 200 * np.sqrt(1 - 4 / r * np.arctan(r / 4))),
    'nfw': (dict(rt=6, vt=200),
            lambda r: 200 * np.sqrt(_nfw(r / 6) / _NFW_MAX)),
    'polyex': (dict(rt=4, vt=150, a=0.05),
               lambda r: 150 * (1 - np.exp(-r / 4)) * (1 + 0.05 * r / 4)),
    'brandt': (dict(rt=6, vt=200, n=1.5),
               lambda r: 200 * (r / 6) / (1 / 3 + 2 / 3 * (r / 6) ** 1.5)
               ** (3 / (2 * 1.5))),
    'epinat': (dict(rt=6, vt=200, a=1.2, g=1.5),
               lambda r: 200 * (r / 6) ** 1.5 / (1 + (r / 6) ** 1.2)),
    'courteau': (dict(rt=4, vt=200, b=0.3, g=2.0),
                 lambda r: 200 * (1 + 4 / r) ** 0.3
                 / (1 + (4 / r) ** 2.0) ** (1 / 2.0)),
    'rix': (dict(rt=4, vt=200, b=0.3, g=2.0),
            lambda r: 200 * (1 + r / 4) ** 0.3
            * (1 + (r / 4) ** -2.0) ** (-1 / 2.0)),
}

# Each radial density: its trait, its parameters (rpt_*) and its formula
# (so wide that its pixels have the light at their centres, see
# test_peaks)
DENSITY = {
    'exponential': (dict(a=2, s=15), lambda r: 2 * np.exp(-r / 15)),
    'gauss': (dict(a=2, s=6), lambda r: 2 * np.exp(-r ** 2 / (2 * 6 ** 2))),
    'ggauss': (dict(a=2, s=60, b=0.7),
               lambda r: 2 * np.exp(-(r / 60) ** 0.7)),
    'lorentz': (dict(a=2, s=5), lambda r: 2 * 5 ** 2 / (r ** 2 + 5 ** 2)),
    'moffat': (dict(a=2, s=5, b=2.5),
               lambda r: 2 * (1 + (r / 5) ** 2) ** -2.5),
    'sech2': (dict(a=2, s=5), lambda r: 2 / np.cosh(r / 5) ** 2),
    'gauss_ring': (dict(a=2, r=12, s=4),
                   lambda r: 2 * np.exp(-(r - 12) ** 2 / (2 * 4 ** 2))),
    'broken_exponential': (
        dict(a=2, s1=30, s2=15, rb=9, w=2),
        lambda r: 2 * np.exp(
            BrokenExponential(30, 15, 9, 2).log_value(r))),
    'ferrers': (dict(a=2, rout=20, b=1.5),
                lambda r: 2 * np.maximum(1 - (r / 20) ** 2, 0) ** 1.5),
    # (n of a series of b(n) in the kernels as good as this test)
    'core_sersic': (
        dict(a=2, re=40, n=10, rb=8, g=0, b=3),
        lambda r: 2 * np.exp(CoreSersic(40, 10, 8, 0, 3).log_value(r))),
}


@pytest.mark.parametrize('trait', sorted(ROTATION))
def test_rotation_curves_are_their_formulas(driver, evaluate_cases, trait):
    params, formula = ROTATION[trait]
    _, velocity, radius, cos_theta = maps(
        driver, evaluate_cases, dict(type='gauss'),
        dict(type=trait, direction='tan'),
        dict(rpt_a=1, rpt_s=8, dpt_a=10)
        | {f'vpt_{name}': value for name, value in params.items()})
    sin_i = np.sin(np.radians(GEOMETRY['incl']))
    on = np.isfinite(velocity)
    assert on.sum() > 500
    np.testing.assert_allclose(
        velocity[on], formula(radius[on]) * cos_theta[on] * sin_i,
        rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize('trait', sorted(DENSITY))
def test_radial_densities_are_their_formulas(driver, evaluate_cases, trait):
    # The light of a pixel is the density at its point over the area of
    # the sky that a unit of the area of the disk covers, cos(incl)
    params, formula = DENSITY[trait]
    light, _, radius, _ = maps(
        driver, evaluate_cases, dict(type=trait),
        dict(type='uniform', direction='tan'),
        dict(vpt_vt=150, dpt_a=10)
        | {f'rpt_{name}': value for name, value in params.items()})
    expected = formula(radius) / np.cos(np.radians(GEOMETRY['incl']))
    np.testing.assert_allclose(light, expected, rtol=1e-7, atol=1e-12)
