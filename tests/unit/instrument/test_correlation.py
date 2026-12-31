import numpy as np
import pytest

from gbkfit.math.correlation import whitening_matrix


def test_a_whitening_decorrelates_and_keeps_its_matrix():
    # W C' W^T = I for C' = (1 - f) C + f I; the matrix given is kept
    # (the whitening overwrites a copy of it)
    x = np.arange(200)
    matrix = np.exp(-0.5 * ((x[:, None] - x[None, :]) / 3.0) ** 2)
    given = matrix.copy()
    whitening = whitening_matrix(matrix, 0.05)
    np.testing.assert_array_equal(matrix, given)
    assert not np.triu(whitening, 1).any()
    floored = 0.95 * matrix + 0.05 * np.eye(len(x))
    np.testing.assert_allclose(
        whitening @ floored @ whitening.T, np.eye(len(x)), atol=1e-8)


def test_a_whitening_of_a_matrix_not_positive_definite_fails():
    with pytest.raises(np.linalg.LinAlgError):
        whitening_matrix(np.array([[1.0, 2.0], [2.0, 1.0]]), 0.0)
