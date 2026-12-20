"""
Tests of the critical curves of lens mappings and their caustics
(gbkfit.lensing.critical_curves), of mappings of known answers.
"""

import numpy as np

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
    mapping = isothermal_sphere(1.2)
    curves = critical_curves(AXIS, AXIS, mapping)
    longest = max(range(len(curves.critical)), key=lambda i: len(
        curves.critical[i]))
    ring, caustic = curves.critical[longest], curves.caustics[longest]
    np.testing.assert_allclose(np.hypot(*ring.T), 1.2, atol=0.02)
    assert np.hypot(*caustic.T).max() < 0.05
    # The same, of the mapping of the grid given
    given = critical_curves(
        AXIS, AXIS, mapping, mapping(*np.meshgrid(AXIS, AXIS)))
    np.testing.assert_array_equal(given.critical[longest], ring)


def test_a_mapping_without_a_singularity_has_no_curves():
    curves = critical_curves(AXIS, AXIS, lambda x, y: (x / 2, y / 2))
    assert curves == ((), ())
