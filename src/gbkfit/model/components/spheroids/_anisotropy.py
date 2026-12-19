"""
The anisotropy of the Jeans kinematics of a spheroid with its velocity
ellipsoid aligned with spheres (JeansAnisotropy):
beta(r, theta) = 1 - sigma_theta^2 / sigma_r^2 at each point
(see _jeans_sph.SphericalJeans), of a formula (AnisotropyFormula).

References
----------
Baes M., Van Hese E., 2007, A&A 471, 419
Cappellari M., 2026, MNRAS 549, stag420 (C26)
"""

import abc
from typing import Any

import numpy as np

from gbkfit.config import (
    ExpressionText, TypedParser, TypedSerializable, check_options)
from gbkfit.params import (
    Expression, InvalidExpressionError, ParamDesc, ParamScalarDesc,
    ParamValues, expression_names)


class JeansAnisotropy(TypedSerializable, abc.ABC):
    """
    The anisotropy beta(r, theta) = 1 - sigma_theta^2 / sigma_r^2 of the
    velocity ellipsoid of the stars of a spheroid, aligned with spheres
    (see SphericalJeans), of its parameters.
    """

    def dump(self) -> dict[str, Any]:
        return dict(type=self.type())

    @abc.abstractmethod
    def pdescs(self) -> dict[str, ParamDesc]:
        """Return its parameters, by name."""

    @abc.abstractmethod
    def beta(
            self, params: ParamValues, r: np.ndarray, theta: np.ndarray
    ) -> np.ndarray:
        """
        Return beta at the values of its parameters (params, which can
        hold others), at the points of the spherical radius r (arcsec)
        and the polar angle theta from the axis of the spheroid
        (radians, from 0 to pi / 2; a little beyond, for its derivative
        along theta): an array of their shape.
        """


# The names of the points in the formulas of AnisotropyFormula
_POINT_NAMES = ('r', 'theta')


class AnisotropyFormula(JeansAnisotropy):
    """
    An anisotropy of a formula of the spherical radius r (arcsec) and
    the polar angle theta from the axis of the spheroid (radians), whose
    other names are its parameters, in the language of the expressions
    of parameters (numbers, arithmetic, numpy: np.cos, np.exp, ...;
    see gbkfit.params.expressions). E.g.

    - 'beta': a constant anisotropy, the parameter beta;
    - '1 - ratio**(-2 * np.cos(2 * theta))': sigma_theta / sigma_r from
      ratio on the midplane to 1 / ratio on the axis, the stand-in of
      C26 (eq 37) for a velocity ellipsoid aligned with cylinders, ratio
      about sigma_z / sigma_R;
    - 'b0 + (binf - b0) / (1 + (ra / r)**alpha)': from b0 at the centre
      to binf far out, around the radius ra (Baes & Van Hese 2007).

    Parameters
    ----------
    expr : str
        The formula.

    Raises
    ------
    ValueError
        If the formula is not valid, or one of its names cannot be that
        of a parameter.
    """

    config_titles = dict(expr='Formula')
    config_start = dict(expr='beta')

    @staticmethod
    def type() -> str:
        return 'formula'

    @staticmethod
    def type_title() -> str:
        return 'Formula'

    def dump(self) -> dict[str, Any]:
        return super().dump() | dict(expr=self._expr)

    def __init__(self, expr: ExpressionText):
        check_options(AnisotropyFormula.__init__, locals())
        # Its names but those of the points: its parameters
        try:
            names = [
                name for name in expression_names(expr)
                if name not in _POINT_NAMES]
        except InvalidExpressionError as e:
            raise ValueError(
                f"the anisotropy formula {expr!r} is not valid: {e}") \
                from None
        pdescs = {
            name: ParamScalarDesc(
                title=name, desc=f"the parameter {name} of the anisotropy "
                                 f"{expr}", unit='', default=0)
            for name in sorted(names)}
        try:
            self._expression = Expression(expr, pdescs, names=_POINT_NAMES)
        except InvalidExpressionError as e:
            raise ValueError(
                f"the anisotropy formula {expr!r} is not valid: {e}") \
                from None
        self._expr = expr
        self._pdescs = pdescs

    def expr(self) -> str:
        """Return its formula."""
        return self._expr

    def pdescs(self) -> dict[str, ParamDesc]:
        return self._pdescs

    def beta(
            self, params: ParamValues, r: np.ndarray, theta: np.ndarray
    ) -> np.ndarray:
        values = {name: float(params[name]) for name in self._pdescs}
        beta = self._expression.evaluate(values | dict(r=r, theta=theta))
        return np.broadcast_to(np.asarray(beta, dtype=float), np.shape(r))


jeans_anisotropy_parser = TypedParser(JeansAnisotropy, [
    AnisotropyFormula], family='jeans_anisotropy', family_title='Anisotropy')
