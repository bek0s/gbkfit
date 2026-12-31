"""
Tests of the light profiles of spheroids and bars.
"""

import numpy as np
import pytest

from gbkfit.model.components.light_profiles import LightMGE
from gbkfit.model.components.peaks import PEAK_CHANGE


@pytest.mark.parametrize('q', [0.4, 1.0, 1.5])
def test_the_core_of_a_gaussian_is_where_its_light_has_changed(q):
    # Along its short axis: across it if flattened, along it if not
    params = dict(
        i0=np.array([0.0, 3.0, 1.0]), sigma=np.array([0.1, 2.0, 5.0]),
        q=np.array([q, q, 1.0]))
    core = LightMGE(3).core(params, 1.0, None)
    # Of the narrowest Gaussian with light, the second
    m = core / min(q, 1)
    assert np.exp(-m ** 2 / (2 * 2.0 ** 2)) == pytest.approx(
        np.exp(-PEAK_CHANGE))
