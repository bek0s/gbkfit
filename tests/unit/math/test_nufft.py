"""
Tests of the non-uniform FFTs of the drivers, against direct sums.
"""

import numpy as np
import pytest


# The tolerance asked of the NUFFTs, and the relative error allowed of
# them (of the 2-norm)
EPS, ERROR = 1e-12, 1e-11


def transform(driver, nufft, data, shape):
    out = driver.mem_alloc_d(shape, np.complex128)
    nufft(driver.mem_copy_h2d(data), out)
    return driver.mem_copy_d2h(out)


def modes(shape):
    """
    Return the integer frequencies k = q - shape // 2 of each axis.
    """
    return np.indices(shape) - np.array(shape)[:, None, None] // 2


def relative_error(result, expected):
    return np.linalg.norm(result - expected) / np.linalg.norm(expected)


def test_type3_is_the_direct_sum(driver):
    # Phases of up to 60 rad along each axis; two sets of values at once
    rng = np.random.default_rng(1)
    points = rng.uniform(-1, 1, (300, 3)) * [0.001, 0.001, 0.0005]
    frequencies = rng.uniform(-1, 1, (200, 3)) * 1e4
    strengths = rng.standard_normal((2, 300)) \
        + 1j * rng.standard_normal((2, 300))
    plan = driver.nufft().type3(points, frequencies, -1, EPS, ntransforms=2)
    result = transform(driver, plan, strengths, (2, 200))
    expected = strengths @ np.exp(-2j * np.pi * frequencies @ points.T).T
    assert relative_error(result, expected) < ERROR


def test_type1_is_the_direct_sum(driver):
    # An image of 5 x 8 pixels (odd and even axes): f[q] at the modes k
    # = q - shape // 2, a column of the points for each axis; two sets
    # of values at once
    rng = np.random.default_rng(2)
    shape = (5, 8)
    points = rng.uniform(-0.5, 0.5, (300, 2))
    strengths = rng.standard_normal((2, 300)) \
        + 1j * rng.standard_normal((2, 300))
    plan = driver.nufft().type1(points, shape, 1, EPS, ntransforms=2)
    result = transform(driver, plan, strengths, (2, *shape))
    ky, kx = modes(shape)
    phases = np.exp(2j * np.pi * (
        ky[..., None] * points[:, 0] + kx[..., None] * points[:, 1]))
    expected = np.einsum('yxj,tj->tyx', phases, strengths)
    assert relative_error(result, expected) < ERROR


def test_type2_is_the_direct_sum_of_each_array(driver):
    # Three arrays of 5 x 8 modes at once
    rng = np.random.default_rng(3)
    shape = (5, 8)
    points = rng.uniform(-0.5, 0.5, (300, 2))
    arrays = rng.standard_normal((3, *shape)) \
        + 1j * rng.standard_normal((3, *shape))
    plan = driver.nufft().type2(points, shape, -1, EPS, ntransforms=3)
    result = transform(driver, plan, arrays, (3, 300))
    ky, kx = modes(shape)
    phases = np.exp(-2j * np.pi * (
        points[:, 0, None, None] * ky + points[:, 1, None, None] * kx))
    expected = np.einsum('jyx,tyx->tj', phases, arrays)
    assert relative_error(result, expected) < ERROR


def test_moved_transforms_are_those_of_their_new_points(driver):
    # A type 2 and a type 3, made for other points and moved to these
    rng = np.random.default_rng(4)
    shape = (5, 8)
    points = rng.uniform(-0.5, 0.5, (300, 2))
    arrays = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    plan = driver.nufft().type2(np.zeros((300, 2)), shape, -1, EPS)
    plan.set_points(points)
    ky, kx = modes(shape)
    expected = np.exp(-2j * np.pi * (
        points[:, 0, None, None] * ky + points[:, 1, None, None] * kx)) \
        .reshape(300, -1) @ arrays.ravel()
    assert relative_error(
        transform(driver, plan, arrays, (300,)), expected) < ERROR
    frequencies = rng.uniform(-1, 1, (200, 3)) * 1e4
    points = rng.uniform(-1, 1, (300, 3)) * 1e-3
    strengths = rng.standard_normal(300) + 1j * rng.standard_normal(300)
    plan = driver.nufft().type3(points / 2, frequencies / 2, -1, EPS)
    plan.set_points(points, frequencies)
    expected = np.exp(-2j * np.pi * frequencies @ points.T) @ strengths
    assert relative_error(
        transform(driver, plan, strengths, (200,)), expected) < ERROR
    with pytest.raises(ValueError, match="type 3"):
        plan.set_points(points)


@pytest.mark.parametrize('arguments, message', [
    (dict(points=np.zeros((4, 4))), "shape \\(n, d\\)"),
    (dict(frequencies=np.zeros((4, 2))), "dimensions of the points"),
    (dict(sign=0), "sign"),
    (dict(eps=0), "eps")])
def test_type3_arguments_are_checked(driver, arguments, message):
    arguments = dict(
        points=np.zeros((4, 3)), frequencies=np.zeros((4, 3)), sign=-1,
        eps=EPS) | arguments
    with pytest.raises(ValueError, match=message):
        driver.nufft().type3(**arguments)


def test_arrays_need_an_axis_for_each_dimension(driver):
    with pytest.raises(ValueError, match="an axis for each dimension"):
        driver.nufft().type1(np.zeros((4, 2)), (8,), 1, EPS)


def test_transforms_need_a_positive_number_of_sets_of_values(driver):
    with pytest.raises(ValueError, match="ntransforms"):
        driver.nufft().type2(np.zeros((4, 2)), (8, 8), -1, EPS, 0)
