"""What is told of the arrays of an evaluation."""

import numpy as np

from gbkfit_server.evaluation.evaluated import _central_channel


def test_the_central_channel_of_data_is_that_of_their_line():
    # A line of 20 in channels 6 to 8 of 11, with noise of 1, and
    # without errors, of data cut to their light
    values = np.random.default_rng(3).normal(0, 1, (11, 12, 12))
    values[6:9, 4:8, 4:8] += 20
    assert _central_channel(values, np.ones_like(values)) == 7
    assert _central_channel(np.where(values > 5, values, np.nan), None) == 7
    assert _central_channel(np.zeros((11, 4, 4)), None) is None
