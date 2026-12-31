"""
Helpers of the cone component (Cone).
"""

from collections.abc import Sequence
from typing import Any

from gbkfit.config import InputError
from gbkfit.utils import iterutils
from .. import traits
from .._line_opacity import nodal_options
from .._nodal import (
    MAX_TRAITS, OFF_DISK_MOTION, TraitTable, parse_component_rnode_args)
from ..base import Component, dump_name
from ..component_traits import KinematicTraits
from ..nodes import Nodes
from ..roles import Light, Opacity, role_options
from . import _nodal


# The traits that the cones take: the polar traits of the radius and the
# azimuth alone (not the mixtures, maps and distortions of the plane of
# a disk), every height trait, and the traits of motion off a disk
# (see OFF_DISK_MOTION), around the axis ('tan') or out of the apex
# ('out'); dispersion traits isotropic only (a cone has no radial,
# tangential and vertical directions of a disk)
CONE_TRAITS = TraitTable('cone', dict(
    rpt=(
        traits.RPTraitUniform, traits.RPTraitExponential,
        traits.RPTraitGauss, traits.RPTraitGGauss, traits.RPTraitLorentz,
        traits.RPTraitMoffat, traits.RPTraitSech2,
        traits.RPTraitBrokenExponential, traits.RPTraitCoreSersic,
        traits.RPTraitFerrers, traits.RPTraitGaussRing,
        traits.RPTraitNWUniform, traits.RPTraitNWHarmonic),
    rht=tuple(
        cls for cls in traits.rht_parser.registered_classes().values()
        if cls is not traits.RHTraitEquilibrium),
    **OFF_DISK_MOTION,
    dht=tuple(traits.dht_parser.registered_classes().values()),
    spt=(
        traits.SPTraitRadialRange, traits.SPTraitAzimuthalRange,
        traits.SPTraitNWAzimuthalRange)),
    ('tan', 'out'), ('iso',))


def dump_cone_component(
        component: Component,
        cone: _nodal.NodalCone,
        rnodes: Nodes,
        kinematics: KinematicTraits | None
) -> dict[str, Any]:
    """
    Return the configuration of a cone component made of the given cone,
    with its shells in the form they were given (rnodes).
    """
    info = dict(type=component.type()) | dump_name(component) | dict(
        sides=cone.sides(), rnodes=rnodes.dump(),
        rstep=cone.rstep(),
        interp=cone.interp().type(),
        rptraits=traits.rpt_parser.dump(list(cone.traits('rpt'))),
        rhtraits=traits.rht_parser.dump(
            list(cone.traits('rht')[:1 if cone.shared('rht') else None])))
    if kinematics is not None:
        info.update(kinematics.dump())
    info.update(role_options(component.light(), component.opacity()))
    if cone.traits('spt'):
        info.update(sptraits=traits.spt_parser.dump(list(cone.traits('spt'))))
    return info


def make_cone(
        cone_class: type[_nodal.NodalCone],
        *,
        rptraits: tuple[traits.RPTrait, ...],
        rhtraits: tuple[traits.RHTrait, ...],
        kinematics: KinematicTraits | None,
        light: Light | None,
        opacity: Opacity | None,
        sptraits: traits.SPTrait | Sequence[traits.SPTrait] | None,
        sides: str,
        rnodes: Nodes,
        rstep: float | None,
        interp: str
) -> _nodal.NodalCone:
    """
    Return the cone of a cone component, of class cone_class, made of
    its traits (see Cone for the options). It takes the default height
    traits of its velocity and dispersion traits where it has none.

    Raises
    ------
    ValueError
        If the options are not valid, or the cone does not take one of
        the traits (see CONE_TRAITS).
    """
    sptraits = iterutils.tuplify(sptraits)
    if len(sptraits) > MAX_TRAITS:
        raise InputError(
            f"at most {MAX_TRAITS} traits are supported; {len(sptraits)} "
            f"were given", ['sptraits'])
    traits_: dict[str, tuple[traits.Trait, ...]] = dict(
        rpt=rptraits, rht=rhtraits, spt=sptraits)
    if kinematics is not None:
        traits_.update(kinematics.traits_by_kind(heights=True))
    CONE_TRAITS.check(traits_)
    # With the coefficient traits of its line opacity, if any, of its
    # shells
    return cone_class(
        sides=sides, **parse_component_rnode_args(rnodes, rstep, interp),
        **nodal_options(traits_, light, opacity))
