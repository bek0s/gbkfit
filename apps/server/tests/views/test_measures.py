"""Measurements of cubes."""

import numpy as np
import pytest

from gbkfit import prep
from gbkfit_server.views.measures import model_moments_of


@pytest.mark.parametrize('errors', [True, False])
def test_the_maps_of_a_wrong_model_do_not_look_like_the_data(errors):
    # The data have a line of 20 at 20 km/s in three pixels, above noise
    # of 1. In the first pixel the model has its line at 20 km/s, in the
    # second at 70 km/s, and in the third it has almost no light. The
    # map of the model must show these differences and not repeat the
    # velocity of the data.
    velocities = np.arange(0.0, 110, 10)
    values = np.random.default_rng(3).normal(0, 1, (11, 12, 12))
    values[1:4, 0, :3] += 20
    model = np.full((11, 12, 12), 1e-3)
    model[1:4, 0, 0] = model[6:9, 0, 1] = 20
    noise = np.ones_like(values) if errors else prep.noise_errors(values)
    # Voxels without data have no known errors
    noise[5:, :, :] = np.nan
    signal = np.zeros(values.shape, bool)
    signal[1:4, 0, :3] = True
    maps = model_moments_of(model, velocities, signal, noise)
    np.testing.assert_allclose(
        maps['moment1'][0, :3], [20, 70, np.nan], atol=0.1)
    np.testing.assert_allclose(
        maps['moment2'][0, :2], [8.2, 8.2], atol=0.1)
    # The flux shows that the third line is faint. Pixels without signal
    # in the data have no value.
    assert maps['moment0'][0, 2] < 0.1
    assert np.isnan(maps['moment0'][1:]).all()
