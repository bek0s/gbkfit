"""What is measured of cubes."""

import numpy as np
import pytest

from gbkfit import prep
from gbkfit_server.views.measures import model_moments_of


@pytest.mark.parametrize('errors', [True, False])
def test_the_maps_of_a_wrong_model_do_not_look_like_the_data(errors):
    # Data of a line of 20 at 20 km/s, with noise of 1, in three pixels.
    # A model with the line there, at 70 km/s, and with next to none: in
    # the mask of the data, all three were at 20 km/s
    velocities = np.arange(0.0, 110, 10)
    values = np.random.default_rng(3).normal(0, 1, (11, 12, 12))
    values[1:4, 0, :3] += 20
    model = np.full((11, 12, 12), 1e-3)
    model[1:4, 0, 0] = model[6:9, 0, 1] = 20
    noise = np.ones_like(values) if errors else prep.noise_errors(values)
    # (of voxels left out of the data, the errors are not known)
    noise[5:, :, :] = np.nan
    signal = np.zeros(values.shape, bool)
    signal[1:4, 0, :3] = True
    maps = model_moments_of(model, velocities, signal, noise)
    np.testing.assert_allclose(
        maps['moment1'][0, :3], [20, 70, np.nan], atol=0.1)
    np.testing.assert_allclose(
        maps['moment2'][0, :2], [8.2, 8.2], atol=0.1)
    # Its flux says how faint it is; off the pixels of the data, nothing
    assert maps['moment0'][0, 2] < 0.1
    assert np.isnan(maps['moment0'][1:]).all()
