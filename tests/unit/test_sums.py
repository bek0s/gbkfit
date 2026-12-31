"""
Tests for the errors of sums of pixels (gbkfit.prep.errors_of_sums) and
the correlation of their noise (gbkfit.prep.sky_correlation).
"""

import numpy as np
import pytest
import scipy.signal

from gbkfit.grid import Coords
from gbkfit.instrument import PSFGauss
from gbkfit.io import Beam
from gbkfit.prep import errors_of_sums, sky_correlation


# Pixels of 1.5 arcsec, turned on the sky
COORDS = Coords((1.5, 1.5), (0, 0), (0, 0), 25.0)
BEAM = Beam(9.0, 6.0, 40.0)


def test_the_errors_of_independent_pixels_add_in_quadrature():
    errors = np.full((3, 4, 5), 2.0)
    errors[0, 0, :3] = np.nan, 0, -1
    errors[2] = np.nan
    np.testing.assert_allclose(
        errors_of_sums(errors), [2 * 17 ** 0.5, 2 * 20 ** 0.5, np.nan])
    footprint = np.zeros((4, 5), bool)
    np.testing.assert_array_equal(
        errors_of_sums(errors, footprint=footprint), [np.nan] * 3)
    footprint[1:3, 2] = True
    np.testing.assert_allclose(
        errors_of_sums(errors, footprint=footprint), [8 ** 0.5] * 2 + [np.nan])


def test_the_error_of_a_sum_is_the_scatter_of_sums_of_beam_noise():
    # White noise smoothed by a beam over sqrt(2) has the correlation of
    # the beam. The sums are over an odd shape of some beams.
    kernel = PSFGauss.from_beam(
        BEAM.bmaj / 2 ** 0.5, BEAM.bmin / 2 ** 0.5, BEAM.bpa).asarray(
            COORDS.step, (31, 31), rota=COORDS.rota)
    white = np.random.default_rng(1).normal(size=(4000, 50, 54))
    noise = scipy.signal.fftconvolve(
        white, kernel[None] / np.sqrt(np.sum(kernel ** 2)), 'valid', axes=(1, 2))
    errors = 1 + np.linspace(0, 1, 24) * np.ones((1, 20, 1))
    footprint = np.ones((20, 24), bool)
    footprint[:8, 10:] = False
    sums = np.sum((errors * noise)[:, footprint], axis=1)
    error, = errors_of_sums(errors, sky_correlation(COORDS, BEAM), footprint)
    assert error == pytest.approx(sums.std(), rel=0.03)
    alone, = errors_of_sums(errors, None, footprint)
    assert error > 3 * alone


def test_the_error_of_a_sum_goes_from_one_beam_to_many():
    # Pixels well within a beam have one noise, whose errors add; many
    # beams of n pixels make sqrt(n) times the error of independent
    # pixels, as in a fit (see Dataset.beam_pixels)
    correlation = sky_correlation(COORDS, Beam(60.0, 60.0))
    assert errors_of_sums(np.ones((1, 2, 2)), correlation) == pytest.approx(
        4, rel=2e-3)
    many = np.ones((1, 300, 300))
    ratio = errors_of_sums(many, sky_correlation(COORDS, BEAM)) \
        / errors_of_sums(many)
    assert ratio == pytest.approx((BEAM.area() / 1.5 ** 2) ** 0.5, rel=0.01)


def test_the_channels_of_a_cube_can_have_their_own_beams(monkeypatch):
    # The beam of the second channel has no width: the channel is empty.
    # The channels are the same if they are not convolved at once.
    beams = Beam(*np.array([[9.0, 0, 6], [6.0, 0, 3], [40.0, 0, 10]]))
    errors = np.random.default_rng(2).uniform(1, 2, (3, 9, 11))
    together = errors_of_sums(errors, sky_correlation(COORDS, beams))
    monkeypatch.setattr('gbkfit.prep.sums._PIXELS_AT_ONCE', 99)
    np.testing.assert_allclose(
        errors_of_sums(errors, sky_correlation(COORDS, beams)), together)
    alone = [
        errors_of_sums(errors[i:i + 1], correlation)[0]
        for i, correlation in enumerate([
            sky_correlation(COORDS, BEAM), None,
            sky_correlation(COORDS, Beam(6.0, 3.0, 10.0))])]
    np.testing.assert_allclose(together, alone)


def test_the_correlation_given_for_the_data_counts_before_their_beam():
    assert sky_correlation(COORDS, None) is None
    given = PSFGauss.from_beam(4.0, 4.0)
    np.testing.assert_allclose(
        sky_correlation(COORDS, BEAM, given),
        sky_correlation(COORDS, Beam(4.0, 4.0)))
