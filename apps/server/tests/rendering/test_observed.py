"""What an observation sees of a galaxy."""

import numpy as np

from gbkfit_server.rendering.observed import ObservedArray, _middle_channel


def test_the_middle_of_the_light_of_data_is_of_their_line():
    # A line of 20 in channels 6 to 8 of 11, with noise of 1, and
    # without errors, of data cut to their light
    values = np.random.default_rng(3).normal(0, 1, (11, 12, 12))
    values[6:9, 4:8, 4:8] += 20

    def middle(data, **arrays):
        return _middle_channel([
            ObservedArray(kind, 'spectra', array, '', None)
            for kind, array in dict(data=data, **arrays).items()])
    assert middle(values, error=np.ones_like(values)) == 7
    assert middle(np.where(values > 5, values, np.nan)) == 7
    # No light, or no cube
    assert middle(np.zeros((11, 4, 4))) is None
    assert middle(np.ones((4, 4))) is None
