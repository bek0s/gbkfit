"""
The curves of the light of galaxies (gbkfit.math.curves), against their
published formulas, and their spherical deprojection.
"""

import numpy as np
import pytest
import scipy.integrate
import scipy.special

from gbkfit.math.curves import (
    BrokenExponential, CoreSersic, Ferrers, Sersic, sersic_b)
from gbkfit.model.components.curves import (
    broken_exponential, core_sersic, ferrers)
from gbkfit.model.mass.spherical import curve_sphere, deprojected
from gbkfit.params import ModelEvaluationError


def erwin(r, s1, s2, rb, w):
    """Erwin et al. (2008), equations 5 and 6, of alpha = 1 / w."""
    power = w * (1 / s1 - 1 / s2)
    return (1 + np.exp(-rb / w)) ** -power * np.exp(-r / s1) \
        * (1 + np.exp((r - rb) / w)) ** power


def graham(r, re, n, rb, g, b):
    """
    Graham et al. (2003), equations 5 and 6, of gamma = g and alpha = b.
    """
    bn = sersic_b(n)
    at_break = 2 ** (-g / b) * np.exp(bn * (2 ** (1 / b) * rb / re) ** (1 / n))
    return at_break * (1 + (rb / r) ** b) ** (g / b) * np.exp(
        -bn * ((r ** b + rb ** b) / re ** b) ** (1 / (b * n)))


CURVES = [
    (Sersic(2.5), lambda r: np.exp(-sersic_b(2.5) * (r ** 0.4 - 1))),
    (BrokenExponential(3, 1, 5, 0.5), lambda r: erwin(r, 3, 1, 5, 0.5)),
    # One that falls more slowly beyond its break, which is wide
    (BrokenExponential(1, 4, 2, 1.5), lambda r: erwin(r, 1, 4, 2, 1.5)),
    (CoreSersic(5, 4, 1, 0, 5), lambda r: graham(r, 5, 4, 1, 0, 5)),
    (CoreSersic(8, 2, 0.5, 0.4, 2), lambda r: graham(r, 8, 2, 0.5, 0.4, 2)),
    (Ferrers(16, 2), lambda r: np.maximum(1 - (r / 16) ** 2, 0) ** 2)]


@pytest.mark.parametrize('curve, formula', CURVES)
def test_a_curve_is_its_published_formula(curve, formula):
    r, step = np.geomspace(1e-3, 15, 40), 1e-5
    np.testing.assert_allclose(
        np.exp(curve.log_value(r)), formula(r), rtol=1e-12)
    np.testing.assert_allclose(
        curve.log_slope(r),
        np.log(formula(r * np.exp(step)) / formula(r * np.exp(-step)))
        / (2 * step), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize('curve, formula', CURVES)
def test_the_flux_of_a_curve_is_its_integral(curve, formula):
    def integral(start, stop):
        return scipy.integrate.quad(
            lambda r: 2 * np.pi * r * formula(r), start, stop,
            epsrel=1e-12)[0]
    edges = np.concatenate(
        ([0], np.geomspace(1e-3, 1, 10) * curve.extent()[1]))
    rings = np.array([integral(*edge) for edge in zip(edges, edges[1:])])
    # (a ring from the centre, of a power law, is good to 1e-5)
    np.testing.assert_allclose(
        curve.integral(edges[:4], edges[1:5]), rings[:4], rtol=1e-5)
    assert curve.flux() == pytest.approx(rings.sum(), rel=1e-7)
    # Its deprojection has the same light
    assert curve_sphere(curve).mass(1e6) == pytest.approx(1, rel=1e-8)


@pytest.mark.parametrize('curve, formula', CURVES)
def test_the_core_of_a_curve_is_where_it_changes(curve, formula):
    core = curve.core(0.05)
    if isinstance(curve, CoreSersic) and curve.g > 0:
        assert core == 0
        return
    # (that of a break is of its slope at the centre)
    assert formula(1e-12) / formula(core) == pytest.approx(
        np.exp(0.05), rel=2e-3)


@pytest.mark.parametrize('curve, formula', CURVES)
def test_the_deprojection_of_a_curve_projects_to_it(curve, formula):
    # The integral of the density along the line of sight, of R sinh(t)
    for R in (0.05, 0.7, 3.0):
        end = np.arcsinh(curve.extent()[1] / R)
        t, w = np.polynomial.legendre.leggauss(400)
        t = (t + 1) / 2 * end
        r = R * np.cosh(t)
        assert end * np.sum(w * deprojected(curve, r, 64) * r) \
            == pytest.approx(formula(R), rel=1e-5)


@pytest.mark.parametrize('b', [0.5, 1, 2, 3.7])
def test_the_sphere_of_a_ferrers_profile_is_its_deprojection(b):
    # Its density projects to the profile (that of b = 1/2 is uniform);
    # and its mass and potential are those of its density
    curve = Ferrers(3.0, b)
    sphere = curve.sphere()
    x, w = np.polynomial.legendre.leggauss(200)

    def integral(function, start, stop):
        # (of points that crowd to both ends, where it can be steep)
        t = np.pi / 4 * (x + 1)
        half = (stop - start) * np.sin(t) ** 2
        return np.sum(w * np.pi / 4 * (stop - start) * np.sin(2 * t)
                      * function(start + half))
    for R in (0.0, 0.4, 1.7, 2.9):
        end = np.sqrt(9 - R ** 2)
        projected = 2 * curve.flux() * integral(
            lambda z: sphere.density(np.hypot(R, z)), 0, end)
        assert projected == pytest.approx(
            np.exp(curve.log_value(np.float64(R))), rel=1e-6)
    for r in (0.0, 0.3, 1.5, 2.9, 3.0, 5.0):
        inner, end = min(r, 3.0), 3.0
        mass = 4 * np.pi * integral(
            lambda s: s * s * sphere.density(s), 0, inner)
        assert sphere.mass(r) == pytest.approx(mass, rel=1e-6, abs=1e-12)
        shells = 4 * np.pi * integral(
            lambda s: s * sphere.density(s), inner, end)
        within = mass / r if r else 0
        assert sphere.potential(r) == pytest.approx(
            -within - shells, rel=1e-6)


def test_the_deprojection_of_an_exponential_is_a_bessel_function():
    r, b = np.geomspace(1e-3, 10, 30), sersic_b(1)
    np.testing.assert_allclose(
        deprojected(Sersic(1.0), r, 32),
        b / np.pi * np.exp(b) * scipy.special.k0(b * r), rtol=1e-10)


@pytest.mark.parametrize('make, params', [
    (broken_exponential, dict(s1=1, s2=-1, rb=2, w=0.1)),
    (core_sersic, dict(re=1, n=2, rb=0, g=0, b=5)),
    (ferrers, dict(rout=0, b=2))])
def test_a_curve_needs_scales_above_0(make, params):
    # A tie can give any value
    with pytest.raises(ModelEvaluationError, match='must be above 0'):
        make(params)


def test_a_ferrers_profile_is_that_of_a_body():
    # An edge as steep as b < 1/2 is no projection of a density >= 0
    with pytest.raises(ModelEvaluationError, match='b must be at least 0.5'):
        ferrers(dict(rout=1, b=0.4))
