"""What the tests of the models that a worker keeps loaded share."""

import os

import numpy as np


def age(path, when=0):
    """Let a file be written long before it is read, at a time (s)."""
    os.utime(path, (when, when))


def assert_same(evaluated, expected):
    """Check that two evaluations are the same, to the bit."""
    assert evaluated.facts == expected.facts
    assert evaluated.items.keys() == expected.items.keys()
    for item, kinds in expected.items.items():
        assert evaluated.items[item].keys() == kinds.keys()
        for kind, cube in kinds.items():
            np.testing.assert_array_equal(
                evaluated.items[item][kind].array, cube.array,
                err_msg=f'{item} {kind}')
