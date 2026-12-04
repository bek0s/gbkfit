"""
Interpolators of the values y at the points x (increasing) of nodes, by
the name of their kind (see INTERPOLATORS): each a cubic (or linear)
polynomial between two nodes, whose coefficients it gives
(see Interpolator.pieces), from the first node to the last.
"""

import abc
from typing import Annotated, Literal, TypeAlias

import numpy as np
import numpy.typing as npt
import scipy.interpolate

from gbkfit.config import Choices


__all__ = [
    'INTERPOLATORS',
    'Interp',
    'Interpolator',
    'InterpolatorAkima',
    'InterpolatorLinear',
    'InterpolatorPCHIP'
]


class Interpolator(abc.ABC):
    """
    An interpolator of the values y at the points x, a piecewise cubic
    from the first point to the last (see pieces).

    Parameters
    ----------
    x : array_like
        The points, increasing.
    y : array_like
        The values at the points.
    """

    @staticmethod
    @abc.abstractmethod
    def type() -> str:
        """Return the name of its kind."""

    @staticmethod
    @abc.abstractmethod
    def type_title() -> str:
        """Return the title of its kind."""

    def __init__(self, x: npt.ArrayLike, y: npt.ArrayLike):
        self._x = np.asarray(x, dtype=float)
        self._polynomial = self._piecewise(self._x, np.asarray(y, float))

    @staticmethod
    @abc.abstractmethod
    def _piecewise(x: np.ndarray, y: np.ndarray) -> scipy.interpolate.PPoly:
        """Return the piecewise cubic of values y at points x."""

    def __call__(self, x: npt.ArrayLike) -> np.ndarray:
        """
        Return the interpolated values at the points x.

        Parameters
        ----------
        x : array_like
            The points.

        Returns
        -------
        ndarray
            The values.

        Raises
        ------
        ValueError
            If a point is before the first point of the interpolator or
            after its last.
        """
        x = np.asarray(x, dtype=float)
        first, last = self._x[0], self._x[-1]
        if x.size and (x.min() < first or x.max() > last):
            raise ValueError(
                f"the points must be within those of the interpolation, "
                f"from {float(first)} to {float(last)}; they are from "
                f"{float(x.min())} to {float(x.max())}")
        return self._polynomial(x)

    def pieces(self) -> np.ndarray:
        """
        Return its polynomial between each two nodes, of shape (4, n -
        1) for n nodes: the coefficients c of piece i, between x[i] and
        x[i + 1], of the powers 3, 2, 1 and 0 of t = x - x[i] (c[0] t^3
        + c[1] t^2 + c[2] t + c[3]), as scipy.interpolate.PPoly has
        them.
        """
        return np.array(self._polynomial.c)


class InterpolatorLinear(Interpolator):
    """Linear interpolation between the points."""

    @staticmethod
    def type() -> str:
        return 'linear'

    @staticmethod
    def type_title() -> str:
        return 'Linear'

    @staticmethod
    def _piecewise(x: np.ndarray, y: np.ndarray) -> scipy.interpolate.PPoly:
        slopes = np.diff(y) / np.diff(x)
        zeros = np.zeros_like(slopes)
        return scipy.interpolate.PPoly(
            np.stack((zeros, zeros, slopes, y[:-1])), x)


class InterpolatorAkima(Interpolator):
    """
    Akima interpolation: piecewise cubics that do not wiggle near abrupt
    changes (scipy.interpolate.Akima1DInterpolator).
    """

    @staticmethod
    def type() -> str:
        return 'akima'

    @staticmethod
    def type_title() -> str:
        return 'Akima spline'

    @staticmethod
    def _piecewise(x: np.ndarray, y: np.ndarray) -> scipy.interpolate.PPoly:
        return scipy.interpolate.Akima1DInterpolator(x, y)


class InterpolatorPCHIP(Interpolator):
    """
    PCHIP interpolation: piecewise cubics that keep the monotony of the
    values, without overshoot (scipy.interpolate.PchipInterpolator).
    """

    @staticmethod
    def type() -> str:
        return 'pchip'

    @staticmethod
    def type_title() -> str:
        return 'Monotone cubic (PCHIP)'

    @staticmethod
    def _piecewise(x: np.ndarray, y: np.ndarray) -> scipy.interpolate.PPoly:
        return scipy.interpolate.PchipInterpolator(x, y)


# The interpolators, by the name of their kind
INTERPOLATORS: dict[str, type[Interpolator]] = {
    cls.type(): cls
    for cls in (InterpolatorLinear, InterpolatorAkima, InterpolatorPCHIP)}

# The option that chooses an interpolation, as the configurations take
# it: the name of the kind of one
Interp: TypeAlias = Annotated[
    Literal[tuple(INTERPOLATORS)],
    Choices(**{name: cls.type_title() for name, cls in INTERPOLATORS.items()})]
