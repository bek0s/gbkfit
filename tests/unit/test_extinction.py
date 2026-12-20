"""
Tests for the extinction laws of dust.
"""

import pytest

from gbkfit.model import (
    ExtinctionCCM, ExtinctionCalzetti, ExtinctionTable, extinction_law_parser)
from gbkfit.model.components.roles import DustOpacity


@pytest.mark.parametrize('wavelength, ratio', [
    # Those of the package dust_extinction (CCM89, Rv = 3.1)
    (0.15, 2.663879), (0.2175, 3.185101), (0.4862, 1.163952),
    (0.55, 0.998850), (0.6564, 0.817592), (1.25, 0.282070),
    (2.1661, 0.116396)])
def test_ccm(wavelength, ratio):
    assert ExtinctionCCM(3.1).ratio(wavelength) == pytest.approx(
        ratio, abs=1e-6)


def test_calzetti():
    # k(Halpha) = 3.33 and k(Hbeta) = 4.60 for R_V = 4.05
    law = ExtinctionCalzetti()
    assert law.ratio(0.6563) * 4.05 == pytest.approx(3.33, abs=0.005)
    assert law.ratio(0.4861) * 4.05 == pytest.approx(4.60, abs=0.005)


def test_calzetti_does_not_brighten():
    # Below R_V = 3.68, k(lambda) = R_V - 3.68 at 2.2 um: clipped at 0
    # (as dust_attenuation), where the dust would brighten the light
    assert list(ExtinctionCalzetti(3.1).ratio([1.65, 2.166, 2.2])) == [0] * 3
    assert ExtinctionCalzetti(3.1).ratio(1.0) > 0
    assert ExtinctionCalzetti(4.05).ratio(2.2) > 0


def test_table_interpolates_linearly():
    law = ExtinctionTable([0.5, 0.6, 0.8], [1.2, 1.0, 0.6])
    assert law.ratio(0.55) == pytest.approx(1.1)
    assert law.ratio(0.7) == pytest.approx(0.8)


@pytest.mark.parametrize('law, wavelength', [
    (ExtinctionCCM(), 0.05), (ExtinctionCCM(), 5),
    (ExtinctionCalzetti(), 0.1), (ExtinctionCalzetti(), 2.5),
    (ExtinctionTable([0.5, 0.6], [1, 1]), 0.7)])
def test_laws_raise_outside_their_range(law, wavelength):
    with pytest.raises(ValueError, match="is defined from"):
        law.ratio(wavelength)


def test_laws_of_the_same_options_are_equal():
    assert ExtinctionCCM(3.1) == extinction_law_parser.load(
        dict(type='ccm', rv=3.1))
    assert ExtinctionCCM(3.1) != ExtinctionCCM(5)
    assert len({ExtinctionCCM(), ExtinctionCCM(), ExtinctionCalzetti()}) == 2


def test_laws_of_equal_options_share_a_cube():
    # 3 and 3.0 are one option: the laws are one key of a dict
    assert len(dict.fromkeys([ExtinctionCCM(3), ExtinctionCCM(3.0)])) == 1


@pytest.mark.parametrize('law', [
    ExtinctionCCM(), ExtinctionCalzetti(),
    ExtinctionTable([0.3, 0.5, 0.9], [2, 1.2, 0.5])])
def test_laws_take_arrays(law):
    # An array of wavelengths (e.g. the channels of a cube) at once,
    # each as alone, across every branch of the law
    import numpy as np
    low, high = law.range()
    wavelengths = np.geomspace(low, high, 101).reshape(1, -1)
    ratios = law.ratio(wavelengths)
    assert ratios.shape == wavelengths.shape
    np.testing.assert_array_equal(
        ratios.ravel(), [law.ratio(w) for w in wavelengths.ravel()])
    with pytest.raises(ValueError, match=f"a wavelength is {high * 2:.6g}"):
        law.ratio([low, high * 2, high])


def test_dust_takes_an_extinction_law():
    # Not its name, which would fail later
    DustOpacity(ExtinctionCCM())
    with pytest.raises(TypeError, match="law: must be of type"):
        DustOpacity('ccm')
