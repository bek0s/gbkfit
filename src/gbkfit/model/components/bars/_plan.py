"""
The evaluation of a bar (BarPlan), and its axes on the sky (bar_frame).
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from gbkfit.driver import Driver
from gbkfit.params import ParamValues
from ...geometries import Turn, plane_frame
from .._motion import ComponentMotion
from .._profiled_plan import ProfiledPlan
from ..peaks import Peak
from ..plan import FieldsLayout, NativeGrid

if TYPE_CHECKING:
    from .bar import Bar


# The parameters of a bar that are groups of its buffer as they are, by
# the names that the native BarArgs has for them
_NATIVE_PARAMS = dict(
    xpos='xpos', ypos='ypos', vsys='vsys', pattern='omega')


class BarPlan(ProfiledPlan):
    """
    The evaluation of a Bar on a driver and dtype (see ProfiledPlan): of
    a thick one, and of a thin one, a layer in its plane, on any grid.
    turn is the turn of its galaxy, if that is seen from another side.
    """

    NATIVE = 'Bar'

    def __init__(
            self, bar: Bar, driver: Driver, nlines: int, dtype: np.dtype,
            motion: ComponentMotion | None = None,
            opacity_rows: Sequence[int] | None = None,
            turn: Turn | None = None
    ):
        placement = dict.fromkeys(_NATIVE_PARAMS, 1) \
            | dict(frame=9, width=1, corners=1, reach=1) \
            | ({} if bar.is_thin() else dict(height=1))
        super().__init__(
            bar, driver, dtype, placement, nlines, motion, opacity_rows)
        self._bar = bar
        self._turn = turn

    def peaks(self, params: ParamValues, grid: NativeGrid) -> Sequence[Peak]:
        # Its centre: of its density, or of its projection (as that of a
        # thin one is on any grid), whose short axis is that of an oval
        # of its width and height
        profile = self._bar.profile()
        p = self._bar.bar_shape().width(params)
        q = self._bar.height(params)
        if grid['spat_step'][2] and not self._bar.is_thin():
            width = profile.core(params, min(p, q), None)
        else:
            width = profile.core(params, short_axis(
                bar_frame(self._seen(params)), p, q), 90.0)
        return [Peak(
            params['xpos'], params['ypos'], 0.0, width, compact=True)]

    def fields_layout(self) -> FieldsLayout:
        if self._bar.is_thin():
            return FieldsLayout(layer=True, nslots=4)
        return super().fields_layout()

    def _seen(self, params: ParamValues) -> ParamValues:
        """
        Return the values of its parameters with those of its plane as
        its galaxy is seen (see Turn).
        """
        return params if self._turn is None else self._turn.axis(params)

    def _write_placement(self, params: ParamValues) -> ParamValues:
        host = self._buffer.host
        shape = self._bar.bar_shape()
        for group, name in _NATIVE_PARAMS.items():
            host(group)[:] = params.get(name, 0.0)
        host('frame')[:] = bar_frame(self._seen(params)).ravel()
        host('width')[:] = shape.width(params)
        if not self._bar.is_thin():
            host('height')[:] = self._bar.height(params)
        host('corners')[:] = shape.corners(params)
        host('reach')[:] = shape.reach(params)
        return params

    def _takes_projection(
            self, params: ParamValues, projected: bool) -> bool:
        # A thin bar has the light of its profile seen face-on; that of
        # a thick box is added up along the line of sight
        return self._bar.is_thin() or (
            projected and self._bar.bar_shape().corners(params) == 2)

    def _terms(self, params: ParamValues, projection: bool) -> np.ndarray:
        # The kernels project the profile seen face-on, as its sphere is
        profile = self._bar.profile()
        if projection:
            return profile.projected_terms(params, 1.0, 0.0)
        return profile.terms(params, self._bar.height(params))


def bar_frame(params: ParamValues) -> np.ndarray:
    """
    Return the turn of the sky to the frame of a bar at the values of
    its parameters, whose rows are its axes on the sky
    (see plane_frame): x along it, y across it, and z the axis of its
    plane.
    """
    # A turned galaxy has the azimuth of its new line of nodes
    # (see Turn.axis)
    a = np.radians(params['azim'] - params.get('theta0', 0.0))
    along = np.array([
        [np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0],
        [0, 0, 1]])
    return along @ plane_frame(params['posa'], params['incl'])


def short_axis(frame: np.ndarray, p: float, q: float) -> float:
    """
    Return the short semi-axis on the sky of an ellipsoid of the
    semi-axes 1, p and q (0 of an ellipse), in the frame whose rows are
    its axes on the sky.
    """
    axes = np.array([1.0, p, q])
    # The outline of its projection is that of the points (a_i f_i . u),
    # f_i the parts of its axes on the plane of the sky
    projected = frame[:, :2] * axes[:, None]
    return float(np.linalg.svd(projected, compute_uv=False)[-1])
