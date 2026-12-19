"""
Tests for the scaling relations that expressions can call: each at a
point where its value follows from its formula, and from expressions.
"""

import numpy as np
import pytest

from gbkfit import relations
from gbkfit.params import ParamScalarDesc, ParamSpace


def test_dekel_zhao_parameters_convert_both_ways():
    # s1 is the slope (a + 3.5 x^(1/2)) / (1 + x^(1/2)) at x = 0.01 c,
    # and c2 = c (1.5 / (2 - a))^2 (see mass.ProfileDekelZhao)
    a, c = np.array([0.0, 0.5, 1.2]), np.array([8.0, 15.0, 25.0])
    s1 = (a + 3.5 * np.sqrt(0.01 * c)) / (1 + np.sqrt(0.01 * c))
    c2 = c * (1.5 / (2 - a)) ** 2
    np.testing.assert_allclose(relations.dz_a(s1, c2), a, atol=1e-12)
    np.testing.assert_allclose(relations.dz_c(s1, c2), c, rtol=1e-12)


def test_dutton14_is_its_intercept_at_its_pivot():
    # At M = 10^12 h^-1 Msun, log10 c = a(z)
    for z in (0, 1.5):
        log_m = 12 - np.log10(0.671)
        assert np.log10(relations.cvir_dutton14(log_m, z)) == pytest.approx(
            0.537 + (1.025 - 0.537) * np.exp(-0.718 * z ** 1.08))
        assert np.log10(relations.c200_dutton14(log_m, z)) == pytest.approx(
            0.520 + (0.905 - 0.520) * np.exp(-0.617 * z ** 1.21))


def test_dekel_zhao_halos_of_few_stars_are_dark_matter_only():
    # At M_star / M_vir = 10^-6, s1 and c2 are those of the NFW halo of
    # the dark-matter-only concentration (to the precision of the fits)
    c_dmo = relations.cvir_dutton14(11, 0)
    s_dmo = (1 + 0.03 * c_dmo) / (1 + 0.01 * c_dmo)
    assert relations.dz_s1_nihao(5, 11) == pytest.approx(s_dmo, rel=1e-4)
    assert relations.dz_c2_nihao(5, 11) == pytest.approx(c_dmo, rel=1e-2)


def test_apostle_dekel_zhao_halos_of_few_stars_keep_no_core():
    # At M_star / M_vir -> 0: s1 = log10(20) + 0.158, and c2 that of the
    # dark matter only halo; more stars make the slope steeper
    assert relations.dz_s1_apostle(-10, 11) == pytest.approx(
        np.log10(20) + 0.158, rel=1e-12)
    assert relations.dz_c2_apostle(-10, 11) == pytest.approx(
        relations.cvir_dutton14(11, 0), rel=1e-12)
    assert relations.dz_s1_apostle(9, 11) > relations.dz_s1_apostle(7, 11)


def test_dc14_halos():
    # Of few stars (X = -4.1), nearly NFW (alpha, beta, gamma = 1, 3,
    # 1); and c puts the slope -2 of the Zhao profile at R_vir / c_-2,
    # c_-2 = c_DMO (1 + 3e-5 exp(3.4 (X + 4.5)))
    np.testing.assert_allclose(
        [relations.dc14_alpha(6.9, 11), relations.dc14_beta(6.9, 11),
         relations.dc14_gamma(6.9, 11)], [1, 3, 1], atol=0.12)
    log_mstar, log_mvir = 9.0, 11.0
    alpha, beta, gamma = (
        float(f(log_mstar, log_mvir)) for f in (
            relations.dc14_alpha, relations.dc14_beta, relations.dc14_gamma))
    c = float(relations.dc14_c(log_mstar, log_mvir))
    c_2 = relations.cvir_dutton14(log_mvir, 0) * (
        1 + 3e-5 * np.exp(3.4 * (log_mstar - log_mvir + 4.5)))
    x, step = c / c_2, 1e-6

    def log_density(x):
        return -gamma * np.log(x) - (beta - gamma) / alpha * np.log1p(
            x ** alpha)
    slope = (log_density(x * np.exp(step)) - log_density(
        x * np.exp(-step))) / (2 * step)
    assert slope == pytest.approx(-2, rel=1e-8)


def test_halo_masses_invert_their_stellar_mass_relations():
    # At M = M1: m / M = N (Moster et al. 2013), and log10 m = log10(eps
    # M1) (Behroozi et al. 2013); and the inverse of each relation
    from gbkfit.relations import _log_mstar_behroozi13, _log_mstar_moster13
    z = np.array([0.0, 1.5])
    w = z / (z + 1)
    log_m1 = 11.590 + 1.195 * w
    log_mstar = log_m1 + np.log10(0.0351 - 0.0247 * w)
    np.testing.assert_allclose(
        relations.log_mhalo_moster13(log_mstar, z), log_m1, atol=1e-10)
    log_mstar = _log_mstar_behroozi13(np.array([11.5, 11.5]), z)
    np.testing.assert_allclose(
        relations.log_mhalo_behroozi13(log_mstar, z), 11.5, atol=1e-10)
    log_mhalo = np.linspace(10, 14, 9)
    np.testing.assert_allclose(relations.log_mhalo_moster13(
        _log_mstar_moster13(log_mhalo, np.full(9, 2.0)), 2.0), log_mhalo,
        atol=1e-10)


def test_expressions_call_the_relations():
    params = ParamSpace.from_properties(
        dict(s1=ParamScalarDesc(), c2=ParamScalarDesc(),
             c=ParamScalarDesc()),
        dict(s1=1.0, c2=12.0, c='relations.dz_c(s1, c2)'))
    assert params.evaluate()['c'] == pytest.approx(
        float(relations.dz_c(1.0, 12.0)))
    with pytest.raises(Exception, match="cannot be called|not allowed"):
        ParamSpace.from_properties(
            dict(c=ParamScalarDesc()), dict(c='relations._dutton14(1)'))


def test_a_stellar_mass_beyond_a_relation_has_no_halo():
    # Behroozi et al. (2013) has no galaxies of 10^11.4 Msun at z = 2.6:
    # their stellar mass tops out below it, however massive the halo
    with pytest.raises(ValueError, match='beyond the stellar masses'):
        relations.log_mhalo_behroozi13(11.4, 2.6)


# Code review 2026-12 (top-level pass)


def test_a_stellar_mass_beyond_a_relation_names_the_limit_it_passes():
    # The message gave the stellar masses over halos of 10^4 to 10^20
    # Msun, e.g. -4.474 to 11.4
    with pytest.raises(ValueError, match=r"\(at most 11\.\d+\)$"):
        relations.log_mhalo_behroozi13(11.6, 2.6)
