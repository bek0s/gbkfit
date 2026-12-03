
"""
Interpolators of the values y at the points x (increasing) of nodes, by
the name of their kind (see INTERPOLATORS): each a cubic (or linear)
polynomial between two nodes, whose coefficients it gives
(see Interpolator.pieces).
"""

import abc
from typing import Annotated, Literal, TypeAlias

import numpy as np
import numpy.typing as npt
import scipy.interpolate

from gbkfit.config import Choices


class Interpolator(abc.ABC):
    """An interpolator of the values y at the points x."""

    @staticmethod
    @abc.abstractmethod
    def type() -> str:
        """Return the name of its kind."""

    @abc.abstractmethod
    def __init__(self, x: npt.ArrayLike, y: npt.ArrayLike):
        """Make the interpolator of the values y at the points x."""

    @abc.abstractmethod
    def __call__(self, x: npt.ArrayLike) -> np.ndarray:
        """Return the interpolated values at the points x."""

    @abc.abstractmethod
    def pieces(self) -> np.ndarray:
        """
        Return its polynomial between each two nodes, of shape (4, n -
        1) for n nodes: the coefficients c of piece i, between x[i] and
        x[i + 1], of the powers 3, 2, 1 and 0 of t = x - x[i] (c[0] t^3
        + c[1] t^2 + c[2] t + c[3]), as scipy.interpolate.PPoly has
        them.
        """


class InterpolatorLinear(Interpolator):
    """
    Linear interpolation between the points
    (scipy.interpolate.interp1d).
    """

    @staticmethod
    def type() -> str:
        return 'linear'

    def __init__(self, x: npt.ArrayLike, y: npt.ArrayLike):
        self._interp = scipy.interpolate.interp1d(x, y, 'linear')
        self._x = np.asarray(x, dtype=float)
        self._y = np.asarray(y, dtype=float)

    def __call__(self, x: npt.ArrayLike) -> np.ndarray:
        return self._interp(x)

    def pieces(self) -> np.ndarray:
        slopes = np.diff(self._y) / np.diff(self._x)
        zeros = np.zeros_like(slopes)
        return np.stack((zeros, zeros, slopes, self._y[:-1]))


class _PiecewiseCubic(Interpolator, abc.ABC):
    """
    An interpolator of piecewise cubics of scipy (a PPoly, whose
    coefficients are its pieces).
    """

    _interp: scipy.interpolate.PPoly

    def __call__(self, x: npt.ArrayLike) -> np.ndarray:
        return self._interp(x)

    def pieces(self) -> np.ndarray:
        return np.array(self._interp.c)


class InterpolatorAkima(_PiecewiseCubic):
    """
    Akima interpolation: piecewise cubics that do not wiggle near abrupt
    changes (scipy.interpolate.Akima1DInterpolator).
    """

    @staticmethod
    def type() -> str:
        return 'akima'

    def __init__(self, x: npt.ArrayLike, y: npt.ArrayLike):
        self._interp = scipy.interpolate.Akima1DInterpolator(x, y)


class InterpolatorPCHIP(_PiecewiseCubic):
    """
    PCHIP interpolation: piecewise cubics that keep the monotony of the
    values, without overshoot (scipy.interpolate.PchipInterpolator).
    """

    @staticmethod
    def type() -> str:
        return 'pchip'

    def __init__(self, x: npt.ArrayLike, y: npt.ArrayLike):
        self._interp = scipy.interpolate.PchipInterpolator(x, y)


# The interpolators, by the name of their kind
INTERPOLATORS: dict[str, type[Interpolator]] = {
    cls.type(): cls
    for cls in (InterpolatorLinear, InterpolatorAkima, InterpolatorPCHIP)}

# The names of the interpolations, and the option that chooses one, as
# the configurations take it
INTERPOLATIONS = ('linear', 'akima', 'pchip')
Interp: TypeAlias = Annotated[Literal[INTERPOLATIONS], Choices(
    linear='Linear', akima='Akima spline', pchip='Monotone cubic (PCHIP)')]
