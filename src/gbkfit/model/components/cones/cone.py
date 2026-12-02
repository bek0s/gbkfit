"""
The cone component: shells around an apex, with traits.
"""

import abc
from collections.abc import Sequence
from typing import Annotated, Any, Literal

import astropy.units
import numpy as np

from gbkfit.config import Choices, check_options
from gbkfit.driver import Driver
from gbkfit.params import ParamDesc
from .. import traits
from .._common import Interp, RNodes, RStep
from .._native import light_pdescs
from .._profiles import ComponentProfiles, TraitProfiles, traited_families
from ..base import (
    Component, ComponentPart, ComponentPlan, FrameParams, SceneTarget)
from ..nodes import Nodes, as_nodes
from ..parts import KinematicTraits, density_traits, kinematic_traits
from .._line_opacity import LineOpacity
from ..extinction import ExtinctionLaw
from ..lines import Band, Line
from ..roles import (
    ContinuumRole, DustRole, Light, Opacity, SelfAbsorbingRole)
from ..tracers import View
from . import _build, _nodal


__all__ = [
    'Cone',
    'ContinuumCone',
    'DustCone',
    'LineCone'
]


# Its sides (see Cone)
Sides = Annotated[Literal[_nodal.SIDES], Choices(
    both='Both sides', positive='Positive side', negative='Negative side')]


class Cone(Component, abc.ABC):
    """
    A hollow cone, on one side of its apex or both (e.g. a biconical
    outflow): the base of the cones of lines (LineCone), of a continuum
    (ContinuumCone) and of dust (DustCone). It is evaluated at every
    voxel of a grid with a depth axis. Its walls are around the
    mid-surface at the angle wall (a parameter) from its axis, on one
    side of its apex or both; its traits are functions of the distance
    from the apex and the azimuth around the axis (polar traits), or of
    the distance from the mid-surface across the walls (height traits;
    see traits). Its density traits are the density per unit area of the
    mid-surface, and its density height traits its profile across the
    walls (uniform: a wall of hard edges).

    Parameters
    ----------
    rptraits : RPTrait or Sequence of RPTrait
        Its density polar traits: the density per unit area of its
        mid-surface (parameters 'rpt_*'): its light, or the optical
        depth of dust, of the role of its type.
    rhtraits : RHTrait or Sequence of RHTrait
        Its density height traits, its profile across the walls: one
        that every polar trait shares, or one for each (see ThickDisk).
    vptraits : VPTrait or Sequence of VPTrait, optional
        Its velocity polar traits (parameters 'vpt_*'), around the axis
        ('tan') or out of the apex ('out'). A cone with vptraits and
        dptraits moves, as a spectral axis needs to see its lines.
    dptraits : DPTrait or Sequence of DPTrait, optional
        Its velocity dispersion polar traits (parameters 'dpt_*').
    vhtraits, dhtraits : optional
        Its velocity and dispersion height traits, one for each polar
        trait (see parts.KinematicTraits).
    sptraits : SPTrait or Sequence of SPTrait, optional
        Its selection polar traits: the parts of the cone that are kept
        (e.g. a range of radii), for all its roles.
    sides : str, optional
        Its sides: 'both', 'positive' (along the positive side of its
        axis, away from the viewer for inclinations below 90 degrees) or
        'negative'.
    rnodes : Nodes or Sequence of float
        The radii of its shells (arcsec), from its apex (0): given, or
        evenly spaced (see Nodes), which its configuration keeps. Beyond
        its last radius, it goes on as a disk does beyond its last ring
        (see Disk).
    rstep : float, optional
        The width of the shells it is evaluated on, at most half the
        smallest separation of its radii; by default that, or 1 if less.
    interp : str, optional
        How its node-wise parameters are interpolated between its radii:
        'linear', 'akima' or 'pchip'.
    name : str, optional
        Its name (see Component).

    Raises
    ------
    ValueError
        If the options are not valid (e.g. the shells), the cone does
        not take one of the traits, or its parts and roles do not go
        together (e.g. lines without kinematics).
    """

    shape_name = 'cone'
    shape_title = 'Cone'

    config_titles = dict(
        rnodes='Shells',
        rstep='Shell width',
        rhtraits='Density across the walls',
        sides='Sides')
    config_start = dict(
        rnodes=dict(max=6, sep=1),
        rptraits=dict(type='uniform'),
        rhtraits=dict(type='gauss', zmax=2),
        vptraits=dict(type='uniform', direction='out'),
        dptraits=dict(type='uniform'))

    shape_parts = (
        ComponentPart('rnodes'), ComponentPart('rptraits', 'rhtraits'),
        ComponentPart('vptraits', 'vhtraits'),
        ComponentPart('dptraits', 'dhtraits'), ComponentPart('light'),
        ComponentPart('sptraits'), ComponentPart('opacity'))

    def dump(self) -> dict[str, Any]:
        return _build.dump_cone_component(
            self, self._cone, self._rnodes, self._kinematics)

    def __init__(
            self,
            *,
            rptraits: traits.RPTrait | Sequence[traits.RPTrait],
            rhtraits: traits.RHTrait | Sequence[traits.RHTrait],
            vptraits: traits.VPTrait | Sequence[traits.VPTrait] | None = None,
            dptraits: traits.DPTrait | Sequence[traits.DPTrait] | None = None,
            vhtraits:
            traits.VHTrait | Sequence[traits.VHTrait | None] | None = None,
            dhtraits:
            traits.DHTrait | Sequence[traits.DHTrait | None] | None = None,
            light: Light | None = None,
            opacity: Opacity | None = None,
            sptraits: traits.SPTrait | Sequence[traits.SPTrait] | None,
            sides: Sides,
            rnodes: Nodes | RNodes | None,
            rstep: RStep | None,
            interp: Interp,
            name: str | None
    ):
        # (the options are checked by the constructor of the subclass,
        # which passes those of its type by name: the others are those
        # of other cones, e.g. the kinematics of one that emits)
        super().__init__(name=name, light=light, opacity=opacity)
        rptraits, rhtraits, _ = density_traits(rptraits, rhtraits, True)
        self._kinematics = kinematics = kinematic_traits(
            vptraits, dptraits, vhtraits, dhtraits)
        # In the form it was given in, for its configuration (see dump)
        self._rnodes = rnodes = as_nodes(rnodes)
        self._cone = _build.make_cone(
            _nodal.SmoothCone, rptraits=rptraits, rhtraits=rhtraits,
            kinematics=kinematics, light=light, opacity=opacity,
            sptraits=sptraits, sides=sides, rnodes=rnodes, rstep=rstep,
            interp=interp)
        self._light_pdescs = light_pdescs(self._cone.pdescs(), light)

    def kinematics(self) -> KinematicTraits | None:
        """Return its kinematic traits, if it moves."""
        return self._kinematics

    def sides(self) -> str:
        """Return its sides."""
        return self._cone.sides()

    def needs_depth(self, view: View) -> bool:
        return True

    def moves(self) -> bool:
        return self._kinematics is not None

    def nodal_cone(self) -> _nodal.NodalCone:
        """
        Return its cone of traits (see NodalCone): e.g. for the profiles
        of its traits (see GalaxyFunctions).
        """
        return self._cone

    def frame_params(self) -> FrameParams:
        return self._cone.frame_params()

    def pdescs(self) -> dict[str, ParamDesc]:
        return self._cone.pdescs() | self._light_pdescs

    def param_owners(self) -> dict[str, tuple[str | int, ...]]:
        owners = super().param_owners()
        owners.update({
            name: option
            for name, option in self._cone.trait_owners().items()
            if name in owners})
        return owners

    def constants(self) -> dict[str, Any]:
        return dict(
            rnodes=self._cone.rnodes(), subrnodes=self._cone.subrnodes())

    def profile_families(self) -> dict[str, tuple[float, float]]:
        # (along the distance from its apex, at the mid-surface of its
        # walls: those of its traits)
        return traited_families(self._cone)

    def profiles(self, driver: Driver) -> ComponentProfiles:
        return TraitProfiles(
            self._cone, self._cone.plan(driver, 0, np.float64))

    def plan(
            self,
            target: SceneTarget,
            emits: bool,
            opacity_ratios: np.ndarray | None,
            redshift: float
    ) -> ComponentPlan:
        return _build.cone_plan(
            self._cone, self.light(), target.driver, target.spectral,
            target.dtype, target.view, emits, opacity_ratios,
            target.data_unit, redshift)


class LineCone(SelfAbsorbingRole, Cone):
    """
    A hollow cone that emits lines, and can absorb them (e.g. the gas of
    a biconical outflow; the coefficients of its self-absorption are
    traits of its shells, as its density traits). It moves with its
    velocity and dispersion traits, as a spectral axis and its
    self-absorption need; still, images see it.

    See Cone and SelfAbsorbingRole.
    """

    @staticmethod
    def type() -> str:
        return 'line_cone'

    @staticmethod
    def type_title() -> str:
        return 'Cone of lines'

    def __init__(
            self,
            rptraits: traits.RPTrait | Sequence[traits.RPTrait],
            rhtraits: traits.RHTrait | Sequence[traits.RHTrait],
            vptraits: traits.VPTrait | Sequence[traits.VPTrait] | None = None,
            dptraits: traits.DPTrait | Sequence[traits.DPTrait] | None = None,
            vhtraits:
            traits.VHTrait | Sequence[traits.VHTrait | None] | None = None,
            dhtraits:
            traits.DHTrait | Sequence[traits.DHTrait | None] | None = None,
            lines: str | Line | Sequence[str | Line] | None = None,
            unit: str | astropy.units.UnitBase | None = None,
            self_absorption: LineOpacity | None = None,
            sptraits: traits.SPTrait | Sequence[traits.SPTrait] | None = None,
            sides: Sides = 'both',
            rnodes: Nodes | RNodes | None = None,
            rstep: RStep | None = None,
            interp: Interp = 'linear',
            name: str | None = None
    ):
        check_options(LineCone.__init__, locals())
        self.check_absorption(
            self_absorption is not None, vptraits is not None)
        super().__init__(
            rptraits=rptraits, rhtraits=rhtraits, vptraits=vptraits,
            dptraits=dptraits, vhtraits=vhtraits, dhtraits=dhtraits,
            light=self.make_light(lines, unit), opacity=self_absorption,
            sptraits=sptraits, sides=sides, rnodes=rnodes, rstep=rstep,
            interp=interp, name=name)


class ContinuumCone(ContinuumRole, Cone):
    """
    A hollow cone that emits a continuum (e.g. the light of an outflow,
    seen in a band). Still, or moving with its velocity and dispersion
    traits.

    See Cone and ContinuumRole.
    """

    @staticmethod
    def type() -> str:
        return 'continuum_cone'

    @staticmethod
    def type_title() -> str:
        return 'Cone of continuum'

    def __init__(
            self,
            rptraits: traits.RPTrait | Sequence[traits.RPTrait],
            rhtraits: traits.RHTrait | Sequence[traits.RHTrait],
            vptraits: traits.VPTrait | Sequence[traits.VPTrait] | None = None,
            dptraits: traits.DPTrait | Sequence[traits.DPTrait] | None = None,
            vhtraits:
            traits.VHTrait | Sequence[traits.VHTrait | None] | None = None,
            dhtraits:
            traits.DHTrait | Sequence[traits.DHTrait | None] | None = None,
            bands: str | Band | Sequence[str | Band] | None = None,
            unit: str | astropy.units.UnitBase | None = None,
            sptraits: traits.SPTrait | Sequence[traits.SPTrait] | None = None,
            sides: Sides = 'both',
            rnodes: Nodes | RNodes | None = None,
            rstep: RStep | None = None,
            interp: Interp = 'linear',
            name: str | None = None
    ):
        check_options(ContinuumCone.__init__, locals())
        super().__init__(
            rptraits=rptraits, rhtraits=rhtraits, vptraits=vptraits,
            dptraits=dptraits, vhtraits=vhtraits, dhtraits=dhtraits,
            light=self.make_light(bands, unit), sptraits=sptraits,
            sides=sides, rnodes=rnodes, rstep=rstep, interp=interp,
            name=name)


class DustCone(DustRole, Cone):
    """
    A hollow cone of dust, which dims the light behind it and within it
    (e.g. the dust of an outflow).

    See Cone and DustRole.
    """

    @staticmethod
    def type() -> str:
        return 'dust_cone'

    @staticmethod
    def type_title() -> str:
        return 'Cone of dust'

    def __init__(
            self,
            rptraits: traits.RPTrait | Sequence[traits.RPTrait],
            rhtraits: traits.RHTrait | Sequence[traits.RHTrait],
            law: ExtinctionLaw | None = None,
            sptraits: traits.SPTrait | Sequence[traits.SPTrait] | None = None,
            sides: Sides = 'both',
            rnodes: Nodes | RNodes | None = None,
            rstep: RStep | None = None,
            interp: Interp = 'linear',
            name: str | None = None
    ):
        check_options(DustCone.__init__, locals())
        super().__init__(
            rptraits=rptraits, rhtraits=rhtraits,
            opacity=self.make_opacity(law), sptraits=sptraits, sides=sides,
            rnodes=rnodes, rstep=rstep, interp=interp, name=name)
