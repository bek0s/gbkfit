"""
The components made of nodes (rings or shells along a radius: disks and
cones; see NodalShape) and the traits that they take as options of
their own (see traits): the checks of their density traits
(density_traits) and their kinematic traits (KinematicTraits, see
kinematic_traits).
"""

import abc
from collections.abc import Sequence
from typing import Any

from gbkfit.config import InputError, TypedParser
from gbkfit.params import ParamDesc
from gbkfit.utils import iterutils
from ..linearity import Additive, Orbits
from . import traits
from ._nodal import MAX_TRAITS, Nodal, with_default_height_traits
from ._profiles import traited_families
from .base import Component, FrameParams
from .nodes import Nodes
from .roles import Light, Opacity, light_pdescs


__all__ = [
]


def _polar_traits(
        option: str,
        value: traits.PTrait | Sequence[traits.PTrait] | None
) -> tuple[traits.PTrait, ...]:
    """
    Return the polar traits of an option as a tuple. Raise ValueError if
    there are none or too many.
    """
    value = iterutils.tuplify(value)
    if not value:
        raise InputError("give at least one trait", [option])
    if len(value) > MAX_TRAITS:
        raise InputError(
            f"at most {MAX_TRAITS} traits are supported; {len(value)} were "
            f"given", [option])
    return value


def _height_traits(
        option: str,
        value: traits.HTrait | Sequence[traits.HTrait | None] | None,
        npolar: int,
        polar_option: str
) -> tuple[traits.HTrait | None, ...] | None:
    """
    Return the height traits of an option as a tuple (None if not
    given), in which an item can be None (a default trait): one that
    every polar trait shares (one trait, or a list of one), or one for
    each polar trait, in their order. Raise ValueError for another
    number.
    """
    if value is None:
        return None
    value = iterutils.tuplify(value)
    if len(value) not in (1, npolar):
        raise InputError(
            f"give one trait, which every one of the {polar_option} shares, "
            f"or one for each of them ({npolar}); {len(value)} were given",
            [option])
    return value


def _check_rotation_at_heights(vptrait: traits.VPTrait) -> None:
    """
    Raise ValueError unless the velocity polar trait can pair with the
    velocity height trait 'mass': the trait 'mass'
    (see traits.VHTraitMass).
    """
    if not isinstance(vptrait, traits.VPTraitMass):
        raise InputError(
            f"the velocity height trait 'mass' is the rotation in the "
            f"gravity at each height: it pairs with the velocity trait "
            f"'mass' only, not {vptrait.type()!r}", ['vhtraits'])


def dump_traits(
        parser: TypedParser,
        value: tuple[traits.Trait | None, ...] | None
) -> list[dict[str, Any] | None] | None:
    """
    Return the configuration of traits (None items as None).

    Parameters
    ----------
    parser : TypedParser
        The parser of the traits.
    value : tuple of Trait, or None
        The traits.

    Returns
    -------
    list or None
        Their configurations.
    """
    if value is None:
        return None
    return [parser.dump(trait) for trait in value]


def density_traits(
        rptraits: traits.RPTrait | Sequence[traits.RPTrait],
        rhtraits: traits.RHTrait | Sequence[traits.RHTrait] | None,
        thick: bool
) -> tuple[tuple[traits.RPTrait, ...], tuple[traits.RHTrait, ...]]:
    """
    Return the density traits of a component as tuples: its polar
    traits, the density per unit area of its surface (the plane of a
    disk, seen face-on), and its height traits, the probability density
    of the distance from the surface of each (none if not given; those
    that its type takes, see TraitTable, are its own to check).

    Parameters
    ----------
    rptraits : RPTrait or Sequence of RPTrait
        The polar traits.
    rhtraits : RHTrait or Sequence of RHTrait, or None
        The height traits.
    thick : bool
        Whether the component is thick, which needs height traits.

    Returns
    -------
    tuple of RPTrait
        The polar traits.
    tuple of RHTrait
        The height traits.

    Raises
    ------
    ValueError
        If there are no polar traits or too many, a thick component has
        no height traits, or neither one height trait that the polar
        traits share nor one for each.
    """
    rptraits = _polar_traits('rptraits', rptraits)
    if rhtraits is None:
        if thick:
            raise ValueError(
                "a thick component needs the height traits of its density "
                "(rhtraits)")
        return rptraits, ()
    rhtraits = _height_traits(
        'rhtraits', rhtraits, len(rptraits), 'rptraits')
    if None in rhtraits:
        raise ValueError("rhtraits cannot have empty items")
    return rptraits, rhtraits


def kinematic_traits(
        vptraits: traits.VPTrait | Sequence[traits.VPTrait] | None,
        dptraits: traits.DPTrait | Sequence[traits.DPTrait] | None,
        vhtraits:
        traits.VHTrait | Sequence[traits.VHTrait | None] | None = None,
        dhtraits:
        traits.DHTrait | Sequence[traits.DHTrait | None] | None = None,
        equilibrium: traits.DispersionEquilibrium | None = None
) -> KinematicTraits | None:
    """
    Return the kinematic traits of a component (see KinematicTraits), or
    None if it has none: a component without velocity traits and a
    dispersion (its dispersion traits, or the vertical equilibrium of a
    thick disk) does not move (e.g. one seen only by images).

    Parameters
    ----------
    vptraits, dptraits : optional
        The polar traits of the velocity and of the dispersion.
    vhtraits, dhtraits : optional
        Their height traits.
    equilibrium : DispersionEquilibrium, optional
        The vertical equilibrium of the dispersion, if any.

    Returns
    -------
    KinematicTraits or None
        The kinematic traits, if any.

    Raises
    ------
    ValueError
        If height traits are given without polar traits, or the traits
        are not valid (see KinematicTraits).
    """
    if vptraits is None and dptraits is None and equilibrium is None:
        if vhtraits is not None or dhtraits is not None:
            raise ValueError(
                "vhtraits and dhtraits are the heights of the velocity and "
                "dispersion traits: give vptraits and dptraits")
        return None
    return KinematicTraits(
        vptraits, dptraits, vhtraits, dhtraits, equilibrium)


class KinematicTraits:
    """
    How a component moves as its traits give: the velocity and the
    velocity dispersion of each of its points (see traits). The velocity
    traits add up, so motions combine; the rotation of a disk in the
    gravity of the galaxy is the velocity trait 'mass'
    (see traits.VPTraitMass). Disks, cones and spheroids of traits take
    them as options of their own (see kinematic_traits).

    Parameters
    ----------
    vptraits : VPTrait or Sequence of VPTrait
        The velocity polar traits (parameters 'vpt_*').
    dptraits : DPTrait or Sequence of DPTrait, optional
        The velocity dispersion polar traits (parameters 'dpt_*'),
        isotropic or each along a direction (see traits). They add up;
        none with an equilibrium alone.
    vhtraits : VHTrait or Sequence of VHTrait, optional
        The velocity height traits of a thick component: one that every
        velocity polar trait shares (parameters 'vht_*'), or one for
        each (None items or none at all: the velocity does not change
        with the distance from the surface).
    dhtraits : DHTrait or Sequence of DHTrait, optional
        The dispersion height traits of a thick component, one shared or
        one for each dispersion polar trait (as vhtraits).
    equilibrium : DispersionEquilibrium, optional
        The vertical equilibrium of a thick disk, whose dispersion its
        galaxy derives and adds in quadrature to that of the dispersion
        traits (isothermal in z: it takes no height trait).

    Raises
    ------
    ValueError
        If it has no velocity traits or no dispersion (traits or an
        equilibrium), there are no polar traits or too many, neither one
        shared height trait nor one for each polar trait, several
        velocity traits 'mass' (the rotation in the gravity would count
        more than once), or a velocity height trait 'mass' that does not
        pair with the velocity trait 'mass' (see traits.VHTraitMass).
    """

    def dump(self) -> dict[str, Any]:
        """Return the options of the traits."""
        info = dict(vptraits=dump_traits(traits.vpt_parser, self._vptraits))
        if self._dptraits:
            info['dptraits'] = dump_traits(traits.dpt_parser, self._dptraits)
        if self._vhtraits is not None:
            info['vhtraits'] = dump_traits(traits.vht_parser, self._vhtraits)
        if self._dhtraits is not None:
            info['dhtraits'] = dump_traits(traits.dht_parser, self._dhtraits)
        if self._equilibrium is not None:
            info['equilibrium'] = self._equilibrium.dump()
        return info

    def __init__(
            self,
            vptraits: traits.VPTrait | Sequence[traits.VPTrait] | None,
            dptraits: traits.DPTrait | Sequence[traits.DPTrait] | None,
            vhtraits:
            traits.VHTrait | Sequence[traits.VHTrait | None] | None = None,
            dhtraits:
            traits.DHTrait | Sequence[traits.DHTrait | None] | None = None,
            equilibrium: traits.DispersionEquilibrium | None = None
    ):
        if vptraits is None or (dptraits is None and equilibrium is None):
            raise InputError(
                "a component that moves takes both its velocity traits and "
                "its dispersion traits (of a thick disk, or its "
                "equilibrium): give these too",
                ['vptraits' if vptraits is None else 'dptraits'])
        self._vptraits = _polar_traits('vptraits', vptraits)
        if sum(isinstance(trait, traits.VPTraitMass)
               for trait in self._vptraits) > 1:
            raise InputError(
                "a disk takes at most one velocity trait 'mass': each "
                "adds the whole rotation in the gravity", ['vptraits'])
        self._dptraits = () if dptraits is None \
            else _polar_traits('dptraits', dptraits)
        self._equilibrium = equilibrium
        self._vhtraits = _height_traits(
            'vhtraits', vhtraits, len(self._vptraits), 'vptraits')
        # A shared height trait pairs with every velocity trait
        vhtraits = self._vhtraits or ()
        if len(vhtraits) == 1:
            vhtraits *= len(self._vptraits)
        for vptrait, vhtrait in zip(self._vptraits, vhtraits):
            if isinstance(vhtrait, traits.VHTraitMass):
                _check_rotation_at_heights(vptrait)
        if dhtraits is not None and not self._dptraits:
            raise InputError(
                "these are the heights of the dispersion traits, and the "
                "equilibrium, isothermal in z, takes none: give none",
                ['dhtraits'])
        self._dhtraits = _height_traits(
            'dhtraits', dhtraits, len(self._dptraits), 'dptraits')

    def vptraits(self) -> tuple[traits.VPTrait, ...]:
        """Return the velocity polar traits."""
        return self._vptraits

    def dptraits(self) -> tuple[traits.DPTrait, ...]:
        """
        Return the velocity dispersion polar traits (none with an
        equilibrium alone).
        """
        return self._dptraits

    def equilibrium(self) -> traits.DispersionEquilibrium | None:
        """
        Return the vertical equilibrium, if any, whose dispersion the
        galaxy derives (see traits.DispersionEquilibrium).
        """
        return self._equilibrium

    def vhtraits(self) -> tuple[traits.VHTrait | None, ...] | None:
        """Return the velocity height traits, if given."""
        return self._vhtraits

    def dhtraits(self) -> tuple[traits.DHTrait | None, ...] | None:
        """Return the velocity dispersion height traits, if given."""
        return self._dhtraits

    def traits_by_kind(
            self, heights: bool
    ) -> dict[str, tuple[traits.Trait, ...]]:
        """
        Return the traits by kind (e.g. 'vpt'), with their height traits
        if heights (of a thick component): the default ones (of the
        factor one, see with_default_height_traits) where none are
        given, and none of the dispersion of an equilibrium alone.
        """
        result: dict[str, tuple[traits.Trait, ...]] = dict(
            vpt=self._vptraits, dpt=self._dptraits)
        if heights:
            result.update(
                vht=with_default_height_traits(
                    self._vhtraits, traits.VHTraitOne),
                dht=with_default_height_traits(
                    self._dhtraits, traits.DHTraitOne)
                if self._dptraits else ())
        return result


class NodalShape[N: Nodal](Component, abc.ABC):
    """
    A component made of one shape of traits on radial nodes (N, see
    Nodal): the base of disks and cones. It moves if it has kinematic
    traits; rnodes are its nodes in the form they were given, which its
    configuration keeps.
    """

    def __init__(
            self,
            *,
            nodal: N,
            rnodes: Nodes,
            kinematics: KinematicTraits | None,
            light: Light | None,
            opacity: Opacity | None,
            name: str | None
    ):
        super().__init__(name=name, light=light, opacity=opacity)
        self._nodal = nodal
        self._rnodes = rnodes
        self._kinematics = kinematics
        self._light_pdescs = light_pdescs(nodal.pdescs(), light)

    def kinematics(self) -> KinematicTraits | None:
        """Return its kinematic traits, if it moves."""
        return self._kinematics

    def moves(self) -> bool:
        return self._kinematics is not None

    def light_reach(self) -> float:
        return self._nodal.light_reach()

    def frame_params(self) -> FrameParams:
        return self._nodal.frame_params()

    def pdescs(self) -> dict[str, ParamDesc]:
        return self._nodal.pdescs() | self._light_pdescs

    def param_owners(self) -> dict[str, tuple[str | int, ...]]:
        owners = super().param_owners()
        owners.update({
            name: option
            for name, option in self._nodal.trait_owners().items()
            if name in owners})
        return owners

    def linear_params(self) -> dict[str, Additive | Orbits | str]:
        return {
            name: self._amplitude_nonlinear(trait) or Additive()
            for name, trait in self._amplitudes().items()}

    def _amplitudes(self) -> dict[str, traits.RPTrait]:
        """
        Return its density traits by the names of their amplitudes, but
        those whose amplitude its galaxy gives (see traits.WaveInput).
        """
        pdescs = self.pdescs()
        names = self._nodal.nodal_traits().params('rpt').pnames
        return {
            names_['a']: trait
            for trait, names_ in zip(self._nodal.traits('rpt'), names)
            if names_['a'] in pdescs}

    def _amplitude_nonlinear(self, trait: traits.RPTrait) -> str | None:
        """
        Return why its models are not linear in the amplitude of one of
        its density traits, if they are not.
        """
        if (opacity := self.opacity()) is not None:
            return opacity.nonlinear()
        return trait.amplitude_nonlinear()

    def constants(self) -> dict[str, Any]:
        return dict(
            rnodes=self._nodal.rnodes(), subrnodes=self._nodal.subrnodes())

    def profile_families(self) -> dict[str, tuple[float, float]]:
        # Along its radius (of a cone, from its apex, at the mid-surface
        # of its walls): those of its traits
        return traited_families(self._nodal)
