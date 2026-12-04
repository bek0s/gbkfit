"""
Tests for the interpolators: their values and pieces at the nodes, and
the range they interpolate in, the same for all.
"""

import typing

import numpy as np
import pytest

from gbkfit.math.interpolation import INTERPOLATORS, Interp, Interpolator

X = np.array([0.0, 1.0, 2.0, 4.0])
Y = np.array([0.0, 1.0, 4.0, 16.0])


@pytest.mark.parametrize('cls', INTERPOLATORS.values())
def test_interpolators_pass_through_the_nodes_and_give_their_pieces(cls):
    interpolator = cls(X, Y)
    np.testing.assert_allclose(interpolator(X), Y, atol=1e-12)
    pieces = interpolator.pieces()
    assert pieces.shape == (4, len(X) - 1)
    # Each piece starts at the value of its node
    np.testing.assert_allclose(pieces[3], Y[:-1], atol=1e-12)


def test_linear_interpolation_is_linear():
    interpolator = INTERPOLATORS['linear'](X, Y)
    np.testing.assert_allclose(interpolator([0.5, 3.0]), [0.5, 10.0])
    np.testing.assert_array_equal(interpolator.pieces()[:2], 0)


@pytest.mark.parametrize('cls', INTERPOLATORS.values())
def test_points_outside_the_nodes_are_refused_by_all(cls):
    # The kinds used to differ: an error, NaN, or an extrapolation
    interpolator = cls(X, Y)
    for points in ([-0.1], [4.0000001], [1.0, 5.0]):
        with pytest.raises(ValueError, match="within those of"):
            interpolator(points)


def test_the_option_of_an_interpolation_names_each_kind_with_its_title():
    names = typing.get_args(typing.get_args(Interp)[0])
    choices = typing.get_args(Interp)[1]
    assert names == tuple(INTERPOLATORS)
    assert dict(choices.titles) == {
        name: cls.type_title() for name, cls in INTERPOLATORS.items()}
    assert all(issubclass(cls, Interpolator) for cls in INTERPOLATORS.values())
