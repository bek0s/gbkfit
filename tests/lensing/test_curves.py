"""
Tests of the critical curves of lens mappings and their caustics
(gbkfit.lensing.critical_curves), of mappings of known answers.
"""

import numpy as np
import scipy.optimize

from gbkfit.lensing import critical_curves, mapping_determinant


# A grid of the image about the origin (none of its points at it)
AXIS = np.linspace(-2, 2, 200)


def isothermal_sphere(theta_e):
    """
    The lens mapping of a singular isothermal sphere at the origin, of
    an Einstein radius: beta = theta (1 - theta_e / |theta|).
    """
    def mapping(x, y):
        scale = 1 - theta_e / np.hypot(x, y)
        return x * scale, y * scale
    return mapping


def test_the_determinant_of_a_linear_mapping_is_its_own():
    # beta = A theta, det A = 2 - 0.5 * 0.25, on steps of 0.1 and 0.2
    x, y = np.meshgrid(np.arange(5) * 0.1, np.arange(4) * 0.2)
    determinant = mapping_determinant(2 * x + 0.5 * y, 0.25 * x + y, 0.1, 0.2)
    np.testing.assert_allclose(determinant, 1.875)


def test_an_isothermal_sphere_has_its_einstein_ring():
    # Its critical curve is the circle of its Einstein radius, and its
    # caustic the point at its centre
    # (no curve about its singular centre, which has none)
    mapping = isothermal_sphere(1.2)
    curves = critical_curves(AXIS, AXIS, mapping)
    ((ring,), (caustic,), cuts) = curves
    np.testing.assert_allclose(np.hypot(*ring.T), 1.2, atol=0.02)
    assert np.hypot(*caustic.T).max() < 0.05
    assert cuts == ()
    # The same, of the mapping of the grid given
    given = critical_curves(
        AXIS, AXIS, mapping, mapping(*np.meshgrid(AXIS, AXIS)))
    np.testing.assert_array_equal(given.critical[0], ring)


def test_a_singular_centre_whose_deflection_jumps_has_a_cut():
    # Of an isothermal sphere, a circle of its Einstein radius; a point
    # mass, whose deflection diverges, and a smooth centre have none
    (cut,) = critical_curves(
        AXIS, AXIS, isothermal_sphere(1.2), centres=[(0, 0)]).cuts
    np.testing.assert_allclose(np.hypot(*cut.T), 1.2, atol=1e-3)
    assert len(cut) > 100

    def point_mass(x, y):
        scale = 1 - 1 / (x ** 2 + y ** 2)
        return x * scale, y * scale
    for mapping in (point_mass, lambda x, y: (x / 2, y / 2)):
        assert critical_curves(
            AXIS, AXIS, mapping, centres=[(0, 0)]).cuts == ()


def test_a_curve_that_the_grid_does_not_resolve_is_smooth():
    # The radial critical curve of an isothermal sphere with a core, two
    # steps of the grid from its centre: where d alpha / d r is 1
    theta_e, core = 1.2, 0.0015

    def deflection(r):
        return theta_e * (np.sqrt(r ** 2 + core ** 2) - core) / r

    def mapping(x, y):
        r = np.hypot(x, y)
        return x * (1 - deflection(r) / r), y * (1 - deflection(r) / r)
    radius = scipy.optimize.brentq(
        lambda r: (deflection(r + 1e-6) - deflection(r - 1e-6)) / 2e-6 - 1,
        1e-3, 0.5)
    assert 1 < radius / (AXIS[1] - AXIS[0]) < 3
    curves = critical_curves(AXIS, AXIS, mapping)
    small = min(curves.critical, key=lambda line: np.ptp(line))
    assert len(curves.critical) == 2 and len(small) > 60
    np.testing.assert_allclose(np.hypot(*small.T), radius, rtol=1e-2)


def test_a_mapping_without_a_singularity_has_no_curves():
    curves = critical_curves(AXIS, AXIS, lambda x, y: (x / 2, y / 2))
    assert curves == ((), (), ())
