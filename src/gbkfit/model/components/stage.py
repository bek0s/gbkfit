"""
The part of a component in the stage of its galaxy (ComponentStage):
what the galaxy computes for it once per evaluation, from the values of
its parameters and the mass of the galaxy (GalaxyMass), its state
(ComponentState), and what a part can do besides: give the thickness
that the mass sets as it is built (Thickened), solve its layer with the
field of the mass (Balanced), or say where the parts of its component
are (Placed).
"""

import abc
import dataclasses
from collections.abc import Mapping
from typing import TYPE_CHECKING, NamedTuple, Protocol, runtime_checkable

import numpy as np

from gbkfit.params import ParamValues

if TYPE_CHECKING:
    from ..extras import Extras
    from ..gravity.gravities import GravityField
    from ..mass import MassModel
    from ..mass.base import ComponentDensity, MassContext
    from ..mass.placement import RingPlacement, SpheroidAxis


__all__ = [
    'ComponentState',
    'Placed'
]


class ComponentState:
    """
    What the stage of a galaxy computes for one of its components in an
    evaluation, which the plans of the component read
    (see ComponentStage.state): the base of such states (e.g. what a
    disk takes from its galaxy, or the tables of the Jeans equations of
    a spheroid).
    """

    def warnings(self) -> dict[str, str]:
        """
        Return what is wrong with it that an evaluation goes on with:
        messages, by the option of the component that lets it; none
        here.
        """
        return {}


@dataclasses.dataclass(frozen=True)
class GalaxyMass:
    """
    The mass of a galaxy in one evaluation: its model, the values of the
    parameters of the mass and the gravity of the galaxy, the context of
    the mass (with the length of an arcsec in the galaxy, kpc; None
    without a distance, which only what takes it needs,
    see Capability.DISTANCE), the field of the mass in the gravity of
    the galaxy (see Gravity; None while the mass is built,
    see Thickened), and the values of the parameters of the layers that
    the field sets and the mass follows, by the names of their
    components (see Balanced; none without them).
    """
    model: MassModel
    params: ParamValues
    context: MassContext
    field: GravityField | None
    layers: Mapping[str, ParamValues] = dataclasses.field(
        default_factory=dict)


class Frame(NamedTuple):
    """
    Where a part of a component is in the frame of the mass of its
    galaxy (see Placed.frames): its radius (arcsec; 0 for the whole of a
    component without rings), its centre (x, y; arcsec), and the
    orientation of its plane or axis (posa, incl; degrees), None for a
    part without one (e.g. a sphere).
    """
    radius: float
    x: float
    y: float
    posa: float | None
    incl: float | None


class ComponentStage(abc.ABC):
    """
    The part of a component in the stage of its galaxy: what the galaxy
    computes for it once per evaluation, for all the observations of the
    galaxy, from the values of its parameters and the mass of the
    galaxy, in three steps, each of the values of the parameters it
    declares: its light (see values), the groundwork of its state
    (see groundwork) and its state (see state).
    """

    @abc.abstractmethod
    def light_params(self) -> tuple[str, ...]:
        """
        Return the names of its parameters (its own names) that its
        light reads (see values and density).
        """

    @abc.abstractmethod
    def values(self, own: ParamValues) -> ParamValues:
        """
        Return the values of the parameters of its light, from those of
        its parameters that its light reads (see light_params; by its
        own names), with those it makes of them (e.g. the light of image
        traits).
        """

    def density(
            self, values: ParamValues, kpc_per_arcsec: float
    ) -> ComponentDensity | None:
        """
        Return its density at the values of the parameters of its light
        (see values), which the mass of its galaxy can follow
        (see mass.base.MassContext), in a galaxy of the given length of
        an arcsec (kpc); None here.
        """
        return None

    def state_params(self) -> tuple[str, ...]:
        """
        Return the names of its parameters (its own names) that its
        state reads besides those of its light (see state); none here.
        """
        return ()

    def groundwork(
            self, values: ParamValues, mass: GalaxyMass | None
    ) -> object:
        """
        Return the groundwork of its state: what the values of the
        parameters of its light (see values) and the mass of its galaxy
        (None without mass) alone set of it (e.g. the forces in the
        Jeans equations of a spheroid), so that a change of the other
        parameters of its state does not compute it again; none here.
        """
        return None

    def state(
            self,
            values: ParamValues,
            groundwork: object,
            mass: GalaxyMass | None,
            out_extra: Extras | None
    ) -> ComponentState | None:
        """
        Return what its galaxy gives it at the values of the parameters
        of its light (see values) and of those its state reads
        (see state_params), of its groundwork (see groundwork), in the
        mass of the galaxy (None without mass): its state, which its
        plans read (see ComponentPlan.evaluate_emission); none here. Its
        extra outputs, if wanted, go to out_extra (with the id of the
        component).
        """
        return None


@runtime_checkable
class Thickened(Protocol):
    """
    The part of a component in the stage of its galaxy
    (see ComponentStage) whose thickness the mass of the galaxy sets as
    it is built, before its field (e.g. the vertical equilibrium 'sheet'
    of a disk, of the surface density of its fluid): the density that
    the mass follows is of that thickness (see ComponentStage.density).
    """

    def thickness(
            self, values: ParamValues, mass: GalaxyMass
    ) -> ParamValues:
        """
        Return the values of the parameters of its thickness that the
        mass sets, by name (none if the mass sets none), at the values
        of the parameters of its light (see ComponentStage.values), in
        the mass of its galaxy as it is built (its field None).
        """


class BalancedLayer(Protocol):
    """
    The layer of a component in one evaluation, whose thickness is its
    vertical equilibrium in the field of the mass of its galaxy, while
    the mass follows it (see Balanced): of its height potential
    Phi(R, z) - Phi(R, 0) at the points of a grid (see grid), through a
    dimensionless unknown, e.g. that divided by the square of the
    vertical dispersion (see unknown), which a sum of such unknowns
    keeps a layer.
    """

    def grid(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Return the radii and the heights (kpc, increasing from 0) of the
        grid of its height potential.
        """

    def unknown(self, potential: np.ndarray) -> np.ndarray:
        """
        Return its unknown of its height potential ((km/s)^2, an array
        of the shape of its grid): finite everywhere, the same as of a
        uniform layer where it has no light.

        Raises
        ------
        ModelEvaluationError
            If the potential gives no layer where it has light.
        """

    def change(self, unknown: np.ndarray, new: np.ndarray) -> tuple[
            float, float]:
        """
        Return the change of its layer from an unknown to a new one: the
        largest change of the pdf of its height at a radius, relative to
        its peak there, and that radius (arcsec).
        """

    def values(self, unknown: np.ndarray) -> ParamValues:
        """
        Return the values of the parameters of its thickness, of an
        unknown, by name: those that its density takes
        (see ComponentStage.density) and its state draws.
        """


@runtime_checkable
class Balanced(Protocol):
    """
    The part of a component in the stage of its galaxy
    (see ComponentStage) whose thickness can be its vertical equilibrium
    in the field of the mass of the galaxy while the mass follows it
    (e.g. the vertical equilibrium 'galaxy' of a disk that a mass disk
    follows): the galaxy solves the two together.
    """

    def balanced(self) -> bool:
        """
        Check whether its thickness is its vertical equilibrium in the
        field of the mass while the mass follows it.
        """

    def layer(
            self, values: ParamValues, kpc_per_arcsec: float
    ) -> BalancedLayer:
        """
        Return its layer (see BalancedLayer) at the values of the
        parameters of its light (see values), in a galaxy of the given
        length of an arcsec (kpc).
        """


@runtime_checkable
class Placed(Protocol):
    """
    The part of a component in the stage of its galaxy
    (see ComponentStage) that says where the parts of the component are:
    of a component that is where the mass of the galaxy is (one that the
    mass moves, holds up or follows), which the gravity takes at one
    centre (that of the mass on the sky, where it is laid out there),
    and on which the mass components that follow it lie on the sky, for
    the lenses of the mass.
    """

    def placement_params(self) -> tuple[str, ...]:
        """
        Return the names of the parameters of its component (its own
        names) that say where its parts are (see frames): those of its
        geometry (e.g. its centre and orientation, at each ring of a
        disk) and of its displacements, if any.
        """

    def frames(self, values: ParamValues) -> list[Frame]:
        """
        Return where each of its parts is in the frame of the mass of
        its galaxy (see Frame), at the values of the parameters of its
        component (by its own names; those of placement_params among
        them): its centre and the plane (or axis) of each.
        """

    def place(
            self,
            label: str,
            values: ParamValues,
            kpc_per_arcsec: float,
            placement: SkyPlacements
    ) -> None:
        """
        Add where its component is on the sky to the placement of the
        mass of its galaxy (see SkyPlacements), for the mass components
        that follow it: a disk its rings, a spheroid its axis.

        Parameters
        ----------
        label : str
            The name of its component, by which the mass components that
            follow it ask for it (or its position, e.g. 'component0').
        values : ParamValues
            The values of all the parameters of its component (by its
            own names).
        kpc_per_arcsec : float
            The length of an arcsec in its galaxy (kpc).
        placement : SkyPlacements
            The placement.
        """


class SkyPlacements(Protocol):
    """
    The placement of the mass of a galaxy on the sky, as the components
    where the mass is add themselves to it (see Placed.place), by name:
    the rings of each disk and the axis of each spheroid
    (see mass.placement.SkyPlacement).
    """

    def add_rings(self, name: str, rings: RingPlacement) -> None:
        """
        Add the rings of a disk (see mass.placement.RingPlacement), by
        name.
        """

    def add_axis(self, name: str, axis: SpheroidAxis) -> None:
        """Add the centre and axis of a spheroid, by name."""
