"""The facts of the arrays of an evaluation."""

import numpy as np

from gbkfit_server.evaluation.evaluated import central_channel


def test_the_central_channel_of_data_is_that_of_their_line():
    # The line has a flux of 20 in channels 6 to 8 of 11, above noise of
    # 1. The second data have only the voxels with light, and no errors.
    values = np.random.default_rng(3).normal(0, 1, (11, 12, 12))
    values[6:9, 4:8, 4:8] += 20
    assert central_channel(values, np.ones_like(values)) == 7
    assert central_channel(np.where(values > 5, values, np.nan), None) == 7
    assert central_channel(np.zeros((11, 4, 4)), None) is None
