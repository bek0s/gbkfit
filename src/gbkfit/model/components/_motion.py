"""
The motion of the stars of a component of a light profile
(ComponentMotion): its parameters, what it needs from the galaxy of the
component, its state in each evaluation, and its values in the plan of
the component; and that of traits (TraitsMotion, see traits_motion). A
spheroid can also move by the Jeans equations or on orbits
(see spheroids).
"""

import abc
from collections.abc import Sequence
from typing import Any

import numpy as np

from gbkfit.config import InputError
from gbkfit.driver import Driver
from gbkfit.grid import Length
from gbkfit.math.interpolation import Interp
from gbkfit.params import ParamDesc, ParamValues
from .._capabilities import Need
from . import traits
from ._native import ParamBuffer
from ._nodal import (
    NodalTraits, TraitTable, native_traits, parse_component_rnode_args,
    subring_radii)
from ._profile_light import SpheroidLight
from .component_traits import KinematicTraits, kinematic_traits
from .nodes import Nodes
from .stage import ComponentState, GalaxyMass
from .traits import Trait


class ComponentMotion(abc.ABC):
    """
    How the stars of one component of a light profile move
    (see ProfiledComponent): its parameters, what it needs from the
    galaxy of the component, its state in each evaluation, and its
    values in the plan of the component, in groups of its buffer
    (see _native.ParamBuffer) that its native class takes (e.g. the
    native SpheroidArgs).
    """

    @staticmethod
    @abc.abstractmethod
    def kind() -> str:
        """
        Return the kind of its kinematics, as messages name them
        (e.g. 'jeans': "the jeans kinematics of the spheroid 'stars'").
        """

    @abc.abstractmethod
    def pdescs(self) -> dict[str, ParamDesc]:
        """Return its parameters, by name."""

    @abc.abstractmethod
    def options(self) -> dict[str, Any]:
        """
        Return its options in the configuration of its component
        (see Component.dump).
        """

    def owners(self) -> dict[str, tuple[str | int, ...]]:
        """
        Return the option of each of its parameters that one makes
        (see Component.param_owners), by name; none by default: they are
        those of its component.
        """
        return {}

    def needs(self, label: str) -> tuple[Need, ...]:
        """
        Return what it needs from the galaxy of its component
        (see Component.needs), of the given label of its kinematics
        (e.g. "the jeans kinematics of the spheroid 'stars'"); nothing
        by default.
        """
        return ()

    @abc.abstractmethod
    def takes_light(self) -> bool:
        """
        Check whether it takes the light of its component (see state),
        so that its velocities change with it.
        """

    def takes_nodes(self) -> bool:
        """
        Check whether it takes the nodes of its component
        (see ProfiledComponent); not by default.
        """
        return False

    def orbit_weights(self) -> str | None:
        """
        Return its parameter of the weights of the orbits of the stars,
        if they move on orbits whose weights are solved
        (see linearity.orbit_weights); None by default.
        """
        return None

    def state_params(self) -> tuple[str, ...]:
        """
        Return the names of its parameters that its state reads
        (see state); none by default.
        """
        return ()

    def groundwork(
            self, light: SpheroidLight, mass: GalaxyMass | None
    ) -> object:
        """
        Return the groundwork of its state in an evaluation (see state):
        what the light of its component (see Spheroid.light_density)
        and the mass of its galaxy, if any, alone set of it; none by
        default.
        """
        return None

    @abc.abstractmethod
    def state(
            self, values: ParamValues, groundwork: object
    ) -> ComponentState | None:
        """
        Return its state in an evaluation, if it has one: of the values
        of the parameters of its component, those it reads among them
        (see state_params), and its groundwork (see groundwork).
        """

    @abc.abstractmethod
    def sizes(self) -> dict[str, int]:
        """
        Return the number of values of each of its groups of the buffer
        (see write), by name.
        """

    @abc.abstractmethod
    def native(
            self, driver: Driver, dtype: np.dtype, buffer: ParamBuffer
    ) -> dict[str, Any]:
        """
        Return the arguments of the native class of its component that
        describe it, with the device memory of its groups of the buffer.
        """

    @abc.abstractmethod
    def write(
            self,
            buffer: ParamBuffer,
            params: ParamValues,
            state: ComponentState | None
    ) -> None:
        """
        Write its values into the host memory of its groups of the
        buffer, at the values of the parameters of its component and its
        state.
        """


# The kinds of the traits of TraitsMotion: velocity (v) and dispersion
# (d) polar (p) and height (h) traits, which name their parameters
# (see _nodal.trait_prefixes)
TRAIT_KINDS = ('vpt', 'vht', 'dpt', 'dht')


class TraitsMotion(ComponentMotion):
    """
    The stars of a component moving as traits give, which it takes as it
    says (see TraitSpheroid and Bar): velocity polar traits, each times
    its height trait of |z| (of the factor one unless given), and
    dispersion polar traits, isotropic or along its directions. The
    traits are on radial nodes (see NodalTraits), radii on the midplane,
    by default 0 and the rmax of the component, evaluated at their
    subnodes, whose parameters are written to a group of the buffer for
    each kind. Its stars take neither the mass of their galaxy nor its
    gravity.

    Parameters
    ----------
    kinematics : KinematicTraits
        The traits (see component_traits.kinematic_traits).
    table : TraitTable
        The traits that the type of the component takes.
    rmax : float
        The rmax of the component (arcsec, see ProfiledComponent).
    rnodes : Nodes, optional
        The radii of the nodes of the component (arcsec, from 0 to rmax
        at least, which it checks); by default 0 and rmax.
    rstep : float, optional
        The width of the rings the traits are evaluated on
        (see _nodal.parse_component_rnode_args).
    interp : str, optional
        How the node-wise parameters are interpolated between the radii:
        'linear', 'akima' or 'pchip'.

    Raises
    ------
    ValueError
        If the component does not take one of the traits, or rstep is
        not valid.
    """

    @staticmethod
    def kind() -> str:
        return 'traits'

    def __init__(
            self,
            kinematics: KinematicTraits,
            table: TraitTable,
            rmax: float,
            rnodes: Nodes | None = None,
            rstep: Length | None = None,
            interp: Interp = 'linear'
    ):
        # The dispersion traits are of the distance from the centre:
        # their height traits are those of the factor one (it takes no
        # dhtraits), which the kernels take at the midplane
        traits_ = kinematics.traits_by_kind(heights=True)
        table.check(traits_)
        nodes = parse_component_rnode_args(
            Nodes((0.0, rmax)) if rnodes is None else rnodes, rstep, interp)
        radii = nodes['rnodes']
        self._kinematics = kinematics
        self._rstep = rstep
        self._radii = radii
        self._interp = nodes['interp']
        self._subrnodes = subring_radii(radii, nodes['rstep'])
        # No density traits: no amplitudes of densities
        self._traits = NodalTraits(
            TRAIT_KINDS, traits_, {}, {}, radii, self._subrnodes,
            self._interp)

    def pdescs(self) -> dict[str, ParamDesc]:
        return self._traits.pdescs()

    def options(self) -> dict[str, Any]:
        info = self._kinematics.dump()
        if self._rstep is not None:
            info.update(rstep=self._rstep)
        return info

    def owners(self) -> dict[str, tuple[str | int, ...]]:
        return self._traits.owners()

    def traits(self, kind: str) -> tuple[Trait, ...]:
        """Return its traits of one kind (see TRAIT_KINDS)."""
        return self._traits.traits(kind)

    def nodal_traits(self) -> NodalTraits:
        """Return its traits on its nodes."""
        return self._traits

    def trait_values(
            self, kind: str, params: ParamValues
    ) -> tuple[dict[str, np.ndarray], ...]:
        """
        Return the values of the parameters of each trait of one kind,
        by their names in the trait, from the values of the parameters
        of its component: the node-wise ones at the subnodes, as it is
        evaluated.
        """
        return self._traits.values(kind, params)

    def subrnodes(self) -> tuple[float, ...]:
        """Return the radii of its subnodes (arcsec, of R)."""
        return tuple(self._subrnodes)

    def other_traits(
            self,
            kind: str,
            traits_: Sequence[Trait],
            prefixes: Sequence[str],
            amplitude: traits.Amplitude,
            places: Sequence[tuple[str | int, ...]]
    ) -> NodalTraits:
        """
        Return traits of another kind of its component (e.g. the
        coefficients of its line opacity, 'opt'), with the prefix of the
        parameters of each, what their amplitudes are, and the place of
        each, on its nodes and subnodes, which the kernels share
        (see NodalTraits).
        """
        return NodalTraits(
            (kind,), {kind: traits_}, {kind: prefixes}, {kind: amplitude},
            self._radii, self._subrnodes, self._interp, {kind: places})

    def takes_light(self) -> bool:
        return False

    def takes_nodes(self) -> bool:
        return True

    def state(self, values: ParamValues, groundwork: object) -> None:
        return None

    def sizes(self) -> dict[str, int]:
        return self._traits.sizes()

    def native(
            self, driver: Driver, dtype: np.dtype, buffer: ParamBuffer
    ) -> dict[str, Any]:
        return dict(
            rnodes=driver.mem_copy_h2d(np.array(self._subrnodes, dtype)),
            **native_traits(driver, dtype, self._traits, buffer))

    def write(
            self,
            buffer: ParamBuffer,
            params: ParamValues,
            state: ComponentState | None
    ) -> None:
        # Fill replaces the node-wise values in the parameters it is
        # given
        self._traits.fill(buffer, dict(params))


def traits_motion(
        table: TraitTable,
        rmax: float,
        vptraits: traits.VPTrait | Sequence[traits.VPTrait] | None,
        dptraits: traits.DPTrait | Sequence[traits.DPTrait] | None,
        vhtraits: traits.VHTrait | Sequence[traits.VHTrait | None] | None,
        rnodes: Nodes | None,
        rstep: Length | None,
        interp: Interp
) -> TraitsMotion | None:
    """
    Return the motion of the traits that a component takes as options of
    its own (see TraitsMotion), or None if it has none.

    Raises
    ------
    ValueError
        If the traits are not valid (see kinematic_traits and
        TraitsMotion), or rstep is given without them.
    """
    kinematics = kinematic_traits(vptraits, dptraits, vhtraits)
    if kinematics is not None:
        return TraitsMotion(kinematics, table, rmax, rnodes, rstep, interp)
    if rstep is not None:
        raise InputError(
            f"this is the step of the traits of a {table.component}: give "
            f"it vptraits and dptraits", ['rstep'])
    return None
