"""
The shapes of bars (see BarShape and bar_shape_parser): how the light
profile of a bar is laid out in space, in an oval or in a box with round
edges.

References
----------
Athanassoula E. et al., 1990, MNRAS 245, 130
"""

import abc
from typing import Any

import numpy as np
import scipy.special

from gbkfit.config import TypedParser, TypedSerializable, check_options
from gbkfit.params import (
    ModelEvaluationError, ParamDesc, ParamScalarDesc, ParamValues)


__all__ = [
    'BarBoxy',
    'BarOval',
    'BarShape',
    'bar_shape_parser'
]


class BarShape(TypedSerializable, abc.ABC):
    """
    The shape of a bar: with x along it, y across it in the plane of its
    galaxy and z the height above that, its profile is of the radius

        m^2 = s^2 + (z / q)^2,  s = (|x|^c + |y / p|^c)^(1 / c),

    of the parameters p and q, its width and its height over its length,
    and the exponent c of its outline (see corners). Seen face-on, its
    light is that of its profile at the radius s, a generalised ellipse
    (Athanassoula et al. 1990).
    """

    def dump(self) -> dict[str, Any]:
        return dict(type=self.type())

    def pdescs(self) -> dict[str, ParamDesc]:
        """Return its parameters, by name."""
        return dict(
            p=ParamScalarDesc(
                title='Width over length',
                desc="the width of the bar over its length",
                min=0, min_exclusive=True, max=1, unit='', default=0.35),
            q=ParamScalarDesc(
                title='Height over length',
                desc="the height of the bar over its length: its "
                     "thickness over its long axis", min=0,
                min_exclusive=True, max=1, unit='', default=0.25))

    def axis_ratios(self, params: ParamValues) -> tuple[float, float]:
        """
        Return its width p and its height q, over its length, at the
        values of its parameters.

        Raises
        ------
        ModelEvaluationError
            If one is not greater than zero.
        """
        p, q = float(params['p']), float(params['q'])
        if not (p > 0 and q > 0):
            raise ModelEvaluationError(
                f"the width p and the height q of a bar must be above 0; "
                f"they are {p:g} and {q:g}")
        return p, q

    @abc.abstractmethod
    def corners(self, params: ParamValues) -> float:
        """
        Return the exponent c of its outline at the values of its
        parameters: 2 for an oval, more for a box, less for a diamond.

        Raises
        ------
        ModelEvaluationError
            If it is less than 1, of an outline with a waist.
        """

    def outline(self, params: ParamValues, azimuth: np.ndarray) -> np.ndarray:
        """
        Return the radius s of the points at the azimuths (radians, from
        its long axis) in its plane over their distance from its centre.
        """
        c = self.corners(params)
        x = np.abs(np.cos(azimuth))
        y = np.abs(np.sin(azimuth)) / self.axis_ratios(params)[0]
        return (x ** c + y ** c) ** (1 / c)

    def reach(self, params: ParamValues) -> float:
        """
        Return the largest distance of the points of its plane from its
        centre over their radius s: 1, or more for the corners of a box.
        """
        c = self.corners(params)
        p, _ = self.axis_ratios(params)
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
        p, _ = self.axis_ratios(params)
        log_gamma = scipy.special.gammaln
        return float(p * 4 / np.pi * np.exp(
            2 * log_gamma(1 + 1 / c) - log_gamma(1 + 2 / c)))


class BarOval(BarShape):
    """
    An oval bar, an ellipsoid of three axes: of the length of its
    profile, the width p and the height q (see BarShape).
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
    a box and less a diamond. Seen from its side, it is an oval.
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
        c = float(params['c0']) + 2
        if not c >= 1:
            raise ModelEvaluationError(
                f"the boxiness c0 of a bar must be at least -1; it is "
                f"{c - 2:g}")
        return c


bar_shape_parser = TypedParser(
    BarShape, [BarOval, BarBoxy], family='bar_shape',
    family_title='Shape of a bar')
