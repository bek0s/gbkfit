"""
The part of a spheroid in the stage of its galaxy (SpheroidStage).
"""

from typing import TYPE_CHECKING

from gbkfit.params import ParamValues
from ...extras import Extras
from .._profiled_stage import ProfiledStage
from ..stage import ComponentState, GalaxyMass

if TYPE_CHECKING:
    from .spheroid import Spheroid


class SpheroidStage(ProfiledStage):
    """
    The part of a spheroid in the stage of its galaxy
    (see ProfiledStage), with its state: that of the motion of its
    kinematics, if any (see ComponentMotion.state; e.g. the tables of
    its Jeans kinematics), of its groundwork
    (see ComponentMotion.groundwork) and of the parameters that its
    motion declares (see ComponentMotion.state_params).
    """

    def __init__(self, spheroid: Spheroid, mass_per_unit: float | None):
        super().__init__(spheroid, mass_per_unit)
        self._spheroid = spheroid

    def state_params(self) -> tuple[str, ...]:
        motion = self._spheroid.motion()
        return () if motion is None else motion.state_params()

    def groundwork(
            self, values: ParamValues, mass: GalaxyMass | None
    ) -> object:
        spheroid = self._spheroid
        motion = spheroid.motion()
        if motion is None:
            return None
        return motion.groundwork(spheroid.light_density(values), mass)

    def state(
            self,
            values: ParamValues,
            groundwork: object,
            mass: GalaxyMass | None,
            out_extra: Extras | None
    ) -> ComponentState | None:
        motion = self._spheroid.motion()
        if motion is None:
            return None
        return motion.state(values, groundwork)
