"""
The shapes of bars (see BarShape and bar_shape_parser): how the light
profile of a bar is laid out in its plane, in an oval or in a box with
round corners.

References
----------
Athanassoula E. et al., 1990, MNRAS 245, 130
"""

import abc
from typing import Any

import numpy as np
import scipy.special

from gbkfit.config import TypedParser, TypedSerializable, check_options
from gbkfit.params import ParamDesc, ParamScalarDesc, ParamValues


__all__ = [
    'BarBoxy',
    'BarOval',
    'BarShape',
    'bar_shape_parser'
]


class BarShape(TypedSerializable, abc.ABC):
    """
    The shape of a bar, its outline seen face-on: with x along it and y
    across it in the plane of its galaxy, its light there is that of its
    profile at the radius

        s = (|x|^c + |y / p|^c)^(1 / c),

    of the parameter p, its width over its length, and the exponent c
    (see corners): a generalised ellipse (Athanassoula et al. 1990). A
    thick bar has a height too (see ThickBar).
    """

    def dump(self) -> dict[str, Any]:
        return dict(type=self.type())

    def pdescs(self) -> dict[str, ParamDesc]:
        """Return its parameters, by name."""
        return dict(p=ParamScalarDesc(
            title='Width over length',
            desc="the width of the bar over its length",
            min=0, min_exclusive=True, max=1, unit='', default=0.35))

    def width(self, params: ParamValues) -> float:
        """
        Return its width p over its length, at the values of its
        parameters.
        """
        return float(params['p'])

    @abc.abstractmethod
    def corners(self, params: ParamValues) -> float:
        """
        Return the exponent c of its outline at the values of its
        parameters: 2 for an oval, more for a box, less for a diamond
        (1 at the least: below that, an outline has a waist).
        """

    def outline(self, params: ParamValues, azimuth: np.ndarray) -> np.ndarray:
        """
        Return the radius s of the points at the azimuths (radians, from
        its long axis) in its plane over their distance from its centre.
        """
        c = self.corners(params)
        x = np.abs(np.cos(azimuth))
        y = np.abs(np.sin(azimuth)) / self.width(params)
        return (x ** c + y ** c) ** (1 / c)

    def reach(self, params: ParamValues) -> float:
        """
        Return the largest distance of the points of its plane from its
        centre over their radius s: 1, or more for the corners of a box.
        """
        c = self.corners(params)
        p = self.width(params)
        if c <= 2:
            return max(1.0, p)
        # By Hoelder's inequality, of the norms of (1, p)
        power = 2 * c / (c - 2)
        return (1 + p ** power) ** (1 / power)

    def area(self, params: ParamValues) -> float:
        """
        Return the area within its outline of the radius s = 1 over that
        of the circle: p, or more for a box.
        """
        c = self.corners(params)
        log_gamma = scipy.special.gammaln
        return float(self.width(params) * 4 / np.pi * np.exp(
            2 * log_gamma(1 + 1 / c) - log_gamma(1 + 2 / c)))


class BarOval(BarShape):
    """
    An oval bar, an ellipse of the length of its profile and the width p
    (see BarShape); a thick one is an ellipsoid of three axes.
    """

    @staticmethod
    def type() -> str:
        return 'oval'

    @staticmethod
    def type_title() -> str:
        return 'Oval'

    def __init__(self):
        check_options(BarOval.__init__, locals())

    def corners(self, params: ParamValues) -> float:
        return 2.0


class BarBoxy(BarShape):
    """
    A bar whose outline, seen face-on, is a box with round corners (see
    BarShape), of the boxiness c0 = c - 2 of GALFIT: 0 is an oval, more
    a box and less a diamond. Seen from its side, a thick one is an
    oval.
    """

    @staticmethod
    def type() -> str:
        return 'boxy'

    @staticmethod
    def type_title() -> str:
        return 'Boxy'

    def __init__(self):
        check_options(BarBoxy.__init__, locals())

    def pdescs(self) -> dict[str, ParamDesc]:
        return super().pdescs() | dict(c0=ParamScalarDesc(
            title='Boxiness',
            desc="how boxy the bar is, seen face-on: 0 is an oval, more a "
                 "box, less a diamond", min=-1, unit='', default=1))

    def corners(self, params: ParamValues) -> float:
        return float(params['c0']) + 2


bar_shape_parser = TypedParser(
    BarShape, [BarOval, BarBoxy], family='bar_shape',
    family_title='Shape of a bar')
