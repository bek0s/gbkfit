"""
The part of a component of a light profile in the stage of its galaxy
(ProfiledStage).
"""

from typing import TYPE_CHECKING

from gbkfit.params import ParamValues
from ..extras import Extras
from ..mass.base import SpheroidDensity
from ..mass.placement import SpheroidAxis
from .stage import (
    ComponentStage, ComponentState, Frame, GalaxyMass, SkyPlacements)

if TYPE_CHECKING:
    from .profiled import ProfiledComponent


class ProfiledStage(ComponentStage):
    """
    The part of a component of a light profile in the stage of its
    galaxy (see ComponentStage): where it is (see Placed: its centre,
    and its axis, if it has one) and its density, which the mass of the
    galaxy follows (see ProfiledComponent.followed_terms), of the given
    mass surface density of one unit of its light (Msun/kpc^2;
    see _units.mass_per_unit), if its light has a unit. Its light reads
    the parameters of its profile and its shape
    (see ProfiledComponent.light_params). It has no state.
    """

    def __init__(
            self, component: ProfiledComponent, mass_per_unit: float | None
    ):
        self._component = component
        self._mass_per_unit = mass_per_unit

    def placement_params(self) -> tuple[str, ...]:
        frame = self._component.frame_params()
        return tuple(
            name for name in (frame.x, frame.y, frame.posa, frame.incl)
            if name is not None)

    def frames(self, values: ParamValues) -> list[Frame]:
        # One part: its centre, and its axis, if it has one
        frame = self._component.frame_params()
        angles = [
            None if name is None else float(values[name])
            for name in (frame.posa, frame.incl)]
        return [Frame(
            0.0, float(values[frame.x]), float(values[frame.y]), *angles)]

    def place(
            self,
            label: str,
            values: ParamValues,
            kpc_per_arcsec: float,
            placement: SkyPlacements
    ) -> None:
        """
        Add its centre (kpc) and its axis (of a sphere none) to the
        placement of the mass of its galaxy (see Placed.place).
        """
        frame = self._component.frame_params()
        angles = [
            None if name is None else float(values[name])
            for name in (frame.posa, frame.incl)]
        placement.add_axis(label, SpheroidAxis(
            float(values[frame.x]) * kpc_per_arcsec,
            float(values[frame.y]) * kpc_per_arcsec, *angles))

    def light_params(self) -> tuple[str, ...]:
        return self._component.light_params()

    def values(self, own: ParamValues) -> ParamValues:
        return own

    def density(
            self, values: ParamValues, kpc_per_arcsec: float
    ) -> SpheroidDensity:
        return SpheroidDensity(
            self._component.followed_terms(values, kpc_per_arcsec),
            self._mass_per_unit)

    def state(
            self,
            values: ParamValues,
            groundwork: object,
            mass: GalaxyMass | None,
            out_extra: Extras | None
    ) -> ComponentState | None:
        return None
