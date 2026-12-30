"""
The smooth disks: evaluated at every pixel or voxel of their grid.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np

from gbkfit.driver import Driver
from gbkfit.params import ParamValues
from ...geometries import Turn
from ..plan import FieldsLayout
from . import _nodal


__all__ = [
    'SmoothDisk',
    'SmoothDiskPlan'
]


class SmoothDisk(_nodal.NodalDisk):
    """
    A disk evaluated smoothly: on the pixels or voxels of its grid.
    """

    def plan(
            self,
            driver: Driver,
            nlines: int,
            dtype: np.dtype,
            opacity_rows: Sequence[int] | None = None,
            turn: Turn | None = None
    ) -> _nodal.DiskPlan:
        return SmoothDiskPlan(
            self, driver, nlines, dtype, opacity_rows, turn)


class SmoothDiskPlan(_nodal.DiskPlan):
    """The evaluation of a SmoothDisk."""

    def fields_layout(self) -> FieldsLayout:
        # A thin disk is a layer where its plane crosses each line of
        # sight; a thick one fills the voxels with j, v, s and its line
        # opacity
        if self._disk.traits('rht'):
            nk = self._fields_lines()
            return FieldsLayout(
                layer=False, nslots=3 + nk, line_opacity=nk > 0)
        return FieldsLayout(layer=True, nslots=4)

    def _impl_evaluate(
            self,
            params: ParamValues,
            grid: Any,
            outputs: Any
    ) -> None:
        self._backend.smooth_disk_evaluate(
            self._native_disk, grid, outputs)
