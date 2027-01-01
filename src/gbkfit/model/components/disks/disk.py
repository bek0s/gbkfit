"""
The disk components: a disk of rings with traits, thin (ThinDisk) or
thick (ThickDisk), smooth or made of clouds (a thick one; see Clouds).
"""

import abc
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Self

import astropy.units
import numpy as np

from gbkfit.config import (
    ConfigProblem, InputError, check_name, check_options)
from gbkfit.driver import Driver
from gbkfit.grid import Length
from gbkfit.math.interpolation import Interp
from gbkfit.params import ParamValues
from gbkfit.utils import iterutils
from ..._capabilities import Need
from ...geometries import Turn
from ...mass.base import DiskDensity, FollowedDensity
from .. import traits
from .._line_opacity import LineOpacity
from .._native import light_setup
from .._nodal import TraitTable
from .._profiles import ComponentProfiles
from ..base import ComponentLinks, ComponentPart, leave_thick_options
from ..component_traits import (
    KinematicTraits, NodalShape, density_traits, kinematic_traits)
from ..extinction import ExtinctionLaw
from ..lines import Band, Line
from ..nodes import Nodes, RNodes, as_nodes
from ..plan import ComponentPlan, SceneTarget
from ..roles import (
    ContinuumRole, DustRole, Light, LineRole, Opacity, SelfAbsorbingRole)
from ..stage import ComponentState
from . import _build, _nodal, _profiles, _stage
from ._images import ImageMaps
from .clouds import Clouds, clouds_parser
from .pressure import PressureSupport

if TYPE_CHECKING:
    from gbkfit.instrument import PSF


__all__ = [
    'ContinuumThickDisk',
    'ContinuumThinDisk',
    'Disk',
    'DustThickDisk',
    'LineThickDisk',
    'LineThinDisk',
    'ThickDisk',
    'ThinDisk'
]


# The options of a thick disk that a thin one does not take
_THICK_OPTIONS = (
    'vhtraits', 'dhtraits', 'zptraits', 'clouds', 'self_absorption')


def _fluid(value: str | Sequence[str] | None) -> tuple[str, ...]:
    """
    Return the names of the mass disks of the fluid of a disk as a tuple
    (none if not given). Raise ValueError if a name is not valid or
    repeats.
    """
    names = iterutils.tuplify(value) if value is not None else ()
    if value is not None and not names or len(set(names)) != len(names):
        raise ValueError(
            f"the fluid of a disk names mass disks, at least one and each "
            f"once; it is {list(names)}")
    for name in names:
        check_name(name)
    return names


def _height_equilibrium(
        rhtraits: tuple[traits.RHTrait, ...], thick: bool
) -> tuple[tuple[traits.RHTrait, ...], traits.RHTraitEquilibrium | None]:
    """
    Return the density height traits that a disk draws (of a thick one;
    none of a thin one), and its vertical equilibrium, if any
    (see traits.RHTraitEquilibrium): the one height trait that every
    density polar trait shares, drawn by a thick disk, and on a thin one
    not drawn.

    Raises
    ------
    ValueError
        If the equilibrium is not the one height trait, a thin disk has
        height traits but its equilibrium, or the equilibrium is
        'galaxy' on a thin disk, or of a zmax that it does not draw (or
        none that it draws).
    """
    equilibrium = next((
        trait for trait in rhtraits
        if isinstance(trait, traits.RHTraitEquilibrium)), None)
    if equilibrium is not None and len(rhtraits) != 1:
        raise ValueError(
            "the vertical equilibrium is the one density height trait of "
            "its disk, which every density polar trait shares: give it "
            "alone")
    if not thick and rhtraits and equilibrium is None:
        raise ValueError(
            "a thin disk takes one density height trait, its vertical "
            "equilibrium, which it does not draw (a disk whose density has "
            "a height is a thick disk)")
    if equilibrium is not None and not thick \
            and equilibrium.gravity() == 'galaxy':
        raise ValueError(
            "the vertical equilibrium 'galaxy' of a disk is its profile in "
            "the force of the mass, which a thick disk draws: a thin disk "
            "takes 'sheet' or 'rotation'")
    if equilibrium is not None and equilibrium.drawn() != thick:
        raise ValueError(
            "a thick disk draws its vertical equilibrium within its zmax: "
            "give it zmax" if thick else
            "a thin disk does not draw its vertical equilibrium: give it no "
            "zmax")
    return rhtraits if thick else (), equilibrium


def _check_balance(
        kinematics: KinematicTraits | None,
        rhtraits: Sequence[traits.RHTrait],
        height: traits.RHTraitEquilibrium | None,
        support: PressureSupport | None,
        fluid: tuple[str, ...],
        thick: bool
) -> None:
    """
    Check the vertical balance and the pressure of a disk of the given
    kinematics, density height traits, equilibrium of its thickness (if
    any), pressure support and fluid, thick or not. A disk derives one
    side of its balance: its dispersion (a thick disk's, from the
    integrals of its height profiles, which the sharp cut of the trait
    'uniform' leaves unresolved), or its thickness, from its dispersion,
    isothermal in z (which on a thin disk gives its pressure support the
    density at its midplane); the equilibrium 'rotation' takes the
    rotation of its tangential traits; the pressure corrects the
    rotation of its velocity trait 'mass', or without it, of its
    tangential traits (a fitted curve of circular velocity); a fluid is
    what the pressure or an equilibrium 'sheet' takes.

    Raises
    ------
    ValueError
        If one of these does not hold.
    """
    dispersion = kinematics.equilibrium() if kinematics is not None \
        else None
    if dispersion is not None and height is not None:
        raise InputError(
            "a disk derives one side of its vertical balance: its thickness "
            "(the equilibrium of its rhtraits) or its dispersion (this "
            "one), not both", ['equilibrium'])
    if dispersion is not None and any(
            isinstance(trait, traits.RHTraitUniform) for trait in rhtraits):
        raise InputError(
            "the equilibrium of the dispersion of a disk cannot take the "
            "density height trait 'uniform', whose sharp cut it does not "
            "resolve: give it another", ['rhtraits'])
    if height is not None and kinematics is None:
        raise InputError(
            "the vertical equilibrium of the thickness of a disk takes its "
            "dispersion: give it vptraits and dptraits", ['dptraits'])
    if height is not None and any(
            trait is not None and not isinstance(trait, traits.DHTraitOne)
            for trait in kinematics.dhtraits() or ()):
        raise InputError(
            "the vertical equilibrium of the thickness of a disk takes its "
            "dispersion, isothermal in z: these must be 'one'",
            ['dhtraits'])
    if height is not None and not thick and support is None:
        raise InputError(
            "a thin disk does not draw its vertical equilibrium, which "
            "gives its pressure support the density at its midplane: give "
            "it this support", ['pressure_support'])
    equilibrium = dispersion if dispersion is not None else height
    vptraits = kinematics.vptraits() if kinematics is not None else ()
    if equilibrium is not None and equilibrium.gravity() == 'rotation' \
            and not any(trait.direction() == 'tan' for trait in vptraits):
        raise InputError(
            "the vertical equilibrium 'rotation' takes the rotation of the "
            "tangential velocity traits of the disk: it has none",
            ['vptraits'])
    if support is not None \
            and not any(trait.direction() == 'tan' for trait in vptraits):
        raise InputError(
            "the pressure support corrects the rotation of the tangential "
            "velocity traits of the disk: it has none", ['vptraits'])
    sheet = equilibrium is not None and equilibrium.gravity() == 'sheet'
    if fluid and support is None and not sheet:
        raise InputError(
            "the fluid of a disk is the gas whose density its pressure "
            "support and its equilibrium 'sheet' take: it has neither",
            ['fluid'])


class Disk(NodalShape[_nodal.NodalDisk], abc.ABC):
    """
    A disk of rings, whose properties are the traits of its parts
    (see traits): the base of the thin disks (ThinDisk), whose light is
    in their plane, and the thick ones (ThickDisk), whose density has a
    height. Its rings are given by their radii (rnodes), where its
    node-wise parameters are given; beyond its last ring, its density
    fades out exponentially: by the slope of its profile, or within
    about half its last ring for node-wise or flat density
    (see traits.RPTrait.tail_scale), and its other node-wise parameters
    keep their values there.
    """

    config_titles = dict(
        pressure_support='Pressure support',
        fluid='Mass disks that are gas',
        loose='Centre per ring',
        tilted='Orientation per ring',
        clouds='Clouds')
    config_references = dict(fluid='mass')

    def dump(self) -> dict[str, Any]:
        info = _build.dump_disk_component(
            self, self._nodal, self._rnodes, self._kinematics)
        if self._clouds is not None:
            info['clouds'] = clouds_parser.dump(self._clouds)
        return info

    def __init__(
            self,
            *,
            rptraits: traits.RPTrait | Sequence[traits.RPTrait],
            rhtraits: traits.RHTrait | Sequence[traits.RHTrait] | None,
            vptraits: traits.VPTrait | Sequence[traits.VPTrait] | None,
            dptraits: traits.DPTrait | Sequence[traits.DPTrait] | None,
            vhtraits:
            traits.VHTrait | Sequence[traits.VHTrait | None] | None = None,
            dhtraits:
            traits.DHTrait | Sequence[traits.DHTrait | None] | None = None,
            equilibrium: traits.DispersionEquilibrium | None = None,
            pressure_support: PressureSupport | None = None,
            fluid: str | Sequence[str] | None,
            light: Light | None = None,
            opacity: Opacity | None = None,
            zptraits: traits.ZPTrait | Sequence[traits.ZPTrait] | None = None,
            sptraits: traits.SPTrait | Sequence[traits.SPTrait] | None,
            loose: bool,
            tilted: bool,
            rnodes: Nodes | RNodes | None,
            rstep: Length | None,
            interp: Interp,
            clouds: Clouds | None = None,
            name: str | None
    ):
        # The options are checked by the constructor of the subclass,
        # which passes those of its type by name: the others are those
        # of other disks, e.g. the clouds of a thick one
        thick = self.has_height()
        rptraits, rhtraits = density_traits(rptraits, rhtraits, thick)
        rhtraits, height = _height_equilibrium(rhtraits, thick)
        kinematics = kinematic_traits(
            vptraits, dptraits, vhtraits, dhtraits, equilibrium)
        fluid = _fluid(fluid)
        _check_balance(
            kinematics, rhtraits, height, pressure_support, fluid, thick)
        self._clouds = clouds
        rnodes = as_nodes(rnodes)
        super().__init__(
            nodal=_build.make_disk(
                rptraits=rptraits, rhtraits=rhtraits, height=height,
                kinematics=kinematics, pressure_support=pressure_support,
                fluid=fluid, light=light, opacity=opacity,
                zptraits=zptraits, sptraits=sptraits, thick=thick,
                loose=loose, tilted=tilted, rnodes=rnodes, rstep=rstep,
                interp=interp, clouds=clouds),
            rnodes=rnodes, kinematics=kinematics, light=light,
            opacity=opacity, name=name)

    @staticmethod
    @abc.abstractmethod
    def has_height() -> bool:
        """
        Check whether its density has a height (a thick disk), which
        every observation of it needs a depth axis to see.
        """

    def check_psf(self, psf: PSF | None) -> None:
        # The light of its image traits is blurred by their own PSFs
        for trait in self._nodal.traits('rpt'):
            if isinstance(trait, traits.RPTraitImage):
                trait.check_psf(psf)

    def is_thin(self) -> bool:
        return not self.has_height()

    def needs_depth(self, spectral: bool) -> bool:
        return self.has_height()

    def value_problems(self, params: ParamValues) -> list[ConfigProblem]:
        # The heights of an equilibrium are not among its parameters
        if self.height_equilibrium() is not None:
            return []
        return [
            ConfigProblem('warning', ['rhtraits', cut.trait, 'zmax'], str(cut))
            for cut in _build.height_cuts(self._nodal, params)]

    def images_as_maps(
            self, params: ParamValues, sky_origin: tuple[float, float]
    ) -> ParamValues:
        if not self._nodal.image_params():
            return {}
        return ImageMaps(self._nodal, sky_origin).as_maps(params)

    def sky_gap(self) -> str | None:
        """
        Return why a mass that follows it cannot be laid out on the sky
        (see Followable), if its rings are not ellipses there: of
        vertical distortions of an order of 2 or more (those of the
        orders 0 and 1 move and tilt a ring, which stays an ellipse).
        """
        orders = sorted({
            trait.order() for trait in self._nodal.traits('zpt')
            if trait.order() > 1})
        if not orders:
            return None
        return (
            f"{self.mention('disk')} has vertical distortions of the "
            f"orders {orders}, whose rings are not ellipses on the sky "
            f"(those of the orders 0 and 1 are)")

    def equilibrium(self) -> traits.DispersionEquilibrium | None:
        """
        Return the vertical equilibrium of its dispersion, if any (a
        thick disk's: the last of its dispersion traits,
        see traits.DispersionEquilibrium).
        """
        return self._nodal.equilibrium()

    def height_equilibrium(self) -> traits.RHTraitEquilibrium | None:
        """
        Return the vertical equilibrium of its thickness, if any (its
        one density height trait, see traits.RHTraitEquilibrium).
        """
        return self._nodal.height_equilibrium()

    def pressure_support(self) -> PressureSupport | None:
        """
        Return its pressure support, if any (see traits.VPTraitMass).
        """
        return self._nodal.pressure_support()

    def fluid(self) -> tuple[str, ...]:
        """
        Return the names of the mass disks of its fluid, if given
        (see PressureSupport and traits.BalanceGravity).
        """
        return self._nodal.fluid()

    def clouds(self) -> Clouds | None:
        """Return its clouds, if it is made of clouds."""
        return self._clouds

    def needs(
            self, links: ComponentLinks = ComponentLinks()
    ) -> tuple[Need, ...]:
        # Its vertical balance, against the mass of its galaxy
        label = self.mention()
        gravity = self.balance_gravity()
        if links.mass and gravity == 'rotation':
            raise ValueError(
                f"the vertical equilibrium 'rotation' of {label} takes the "
                f"vertical frequency of a sphere, Omega, not that of its "
                f"galaxy of mass (of a disk 2.5-3 Omega where it "
                f"dominates): give it the equilibrium 'galaxy' or 'sheet'")
        if links.mass and gravity == 'sheet' \
                and not self._nodal.galaxy_fluid(links.followers):
            raise ValueError(
                f"the vertical equilibrium 'sheet' of {label} takes the "
                f"surface density of its fluid: give it a fluid, or a mass "
                f"disk that follows it")
        return self._nodal.needs(label, links.followers)

    def moved_by_mass(self) -> bool:
        return bool(self._nodal.circular_velocity_params())

    def _amplitude_nonlinear(self, trait: traits.RPTrait) -> str | None:
        if (reason := super()._amplitude_nonlinear(trait)) is not None:
            return reason
        single = trait.params_sm()['a'].is_scalar()
        if self._clouds is not None:
            if self._clouds.counts_flux():
                return "the number of its clouds follows its light"
            if not single:
                return "its clouds are where its light is"
        # The one amplitude of a density leaves its shape as it is
        single = single and len(self._amplitudes()) == 1
        if not single and self._density_moves():
            return "its velocities take the shape of its density"
        if not single and self._nodal.trait_params('rpt').wave:
            return ("the light of its spiral beyond the last ring falls as "
                    "its light at the rings does")
        return None

    def _density_moves(self) -> bool:
        """
        Check whether its velocities change with the shape of its
        density: of a pressure support of no other fluid, or of an
        equilibrium of its dispersion, a mean over its density traits,
        if they have heights of their own.
        """
        if self.pressure_support() is not None and not self.fluid():
            return True
        return self.equilibrium() is not None \
            and len(self._nodal.traits('rht')) > 1 \
            and not self._nodal.shared('rht')

    def density_disk(self) -> _nodal.NodalDisk:
        """
        Return its disk: the mass of its galaxy can follow the density
        of the disk (see mass.SurfaceComponent and
        mass.VerticalComponent).
        """
        return self._nodal

    def gives_flux(self) -> bool:
        # Not of the part that selection traits keep
        return self.light() is not None and not self._nodal.traits('spt')

    def flux(self, params: ParamValues, state: ComponentState | None) -> float:
        return _profiles.flux(
            self._nodal, params, _profiles.disk_state(state))

    def profiles(self, driver: Driver) -> ComponentProfiles:
        return _profiles.DiskProfiles(
            self._nodal, self._nodal.plan(driver, 0, np.float64))

    def followed_density(self) -> FollowedDensity:
        """
        Return what the mass can follow of its density (see Followable):
        a disk, thick if its density has a height.
        """
        return FollowedDensity(DiskDensity, thick=self.has_height())

    def balance_gravity(self) -> str | None:
        """
        Return the gravity that its vertical equilibrium balances, of
        its dispersion or its thickness (see traits.BalanceGravity), if
        it has one.
        """
        return self._nodal.balance_gravity()

    def plan_stage(
            self,
            driver: Driver,
            sky_origin: tuple[float, float] | None,
            links: ComponentLinks,
            label: str
    ) -> _stage.DiskStage | None:
        return _stage.plan_disk_stage(
            self._nodal, self.light(), driver, sky_origin, links, label)

    def plan(
            self,
            target: SceneTarget,
            emits: bool,
            opacity_ratios: np.ndarray | None,
            redshift: float,
            turn: Turn | None = None
    ) -> ComponentPlan:
        disk = self._nodal
        setup = light_setup(
            self.light(), target, emits, redshift, disk.opacity_lines())
        return _build.DiskComponentPlan(
            target.driver, disk,
            disk.plan(
                target.driver, setup.nlines, target.dtype,
                setup.opacity_rows, turn),
            setup, opacity_ratios)


class ThinDisk(Disk, abc.ABC):
    """
    A disk of rings whose light is in its plane: the base of the thin
    disks of lines (LineThinDisk) and of a continuum
    (ContinuumThinDisk). It is evaluated at every pixel of the grid
    (where its plane crosses the line of sight of the pixel, on a grid
    with a depth axis), and its properties are the traits of its parts
    (see traits). A disk whose density has a height, of dust, that
    absorbs its lines, with vertical distortions or clouds, is a thick
    disk (see ThickDisk).

    A pixel takes the light of each ring that crosses it (several where
    the rings of a tilted or loose disk overlap on the sky) at its
    centre. Where the light changes within a pixel, that is not its
    mean: near edge-on, and where the rings fold on the sky (an
    orientation that changes fast with the radius), whose light is
    unbounded on the fold. A thick disk of clouds has no such limit.

    Parameters
    ----------
    rptraits : RPTrait or Sequence of RPTrait
        Its density polar traits: the density per unit area of its
        plane, seen face-on (parameters 'rpt_*'): its light, of the role
        of its type.
    rhtraits : RHTraitEquilibrium, optional
        Its vertical equilibrium, which it does not draw: the thickness
        that gives its pressure support the density at its midplane
        (see traits.RHTraitEquilibrium); none by default.
    vptraits : VPTrait or Sequence of VPTrait, optional
        Its velocity polar traits (parameters 'vpt_*';
        see component_traits.KinematicTraits). A disk with vptraits
        and dptraits moves, as a spectral axis needs to see its lines.
    dptraits : DPTrait or Sequence of DPTrait, optional
        Its velocity dispersion polar traits (parameters 'dpt_*'),
        isotropic or each along a direction: once one is along a
        direction, every direction needs its own or an isotropic one.
    pressure_support : PressureSupport, optional
        How the rotation of its velocity trait 'mass', or without it of
        its tangential velocity traits, is corrected for its pressure:
        none (the default) or 'jeans' (see PressureSupport).
    fluid : str or Sequence of str, optional
        The names of the mass disks of its galaxy whose densities its
        pressure support takes instead of its own (e.g. its atomic and
        molecular gas), and whose surface density holds the disk up in
        the equilibrium 'sheet' (by default, the mass disks that follow
        the disk).
    sptraits : SPTrait or Sequence of SPTrait, optional
        Its selection polar traits: the parts of the disk that are kept
        (e.g. a range of azimuths), for all its roles.
    loose : bool, optional
        Whether its centre and systemic velocity are node-wise (a value
        for each ring).
    tilted : bool, optional
        Whether its position angle and inclination are node-wise.
    rnodes : Nodes or Sequence of float
        The radii of its rings (arcsec), from 0: given, or evenly spaced
        (in configurations {max, sep} or {max, len}; see Nodes), which
        its configuration keeps. They say where its node-wise parameters
        are given, not where it ends: beyond its last radius, its
        density fades out exponentially, by the slope of its profile, or
        within about half its last ring for node-wise or flat density
        (see traits.RPTrait.tail_scale), and its other node-wise
        parameters keep their values there.
    rstep : float, optional
        The width of the rings it is evaluated on, at most half the
        smallest separation of its radii; by default that, or 1 if less.
    interp : str, optional
        How its node-wise parameters are interpolated between its radii:
        'linear', 'akima' or 'pchip'.
    name : str, optional
        Its name (see Component).

    Raises
    ------
    ValueError
        If the options are not valid (e.g. the rings), or its parts and
        roles do not go together (e.g. lines without kinematics).
    """

    shape_name = 'thin_disk'
    shape_title = 'Thin disk'

    config_titles = dict(rhtraits='Vertical equilibrium')
    config_start = dict(
        rnodes=dict(max=16, sep=2),
        rptraits=dict(type='exponential'),
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'))

    shape_parts = (
        ComponentPart('rnodes'), ComponentPart('rptraits'),
        ComponentPart('vptraits'), ComponentPart('dptraits'),
        ComponentPart('light'), ComponentPart('sptraits'),
        ComponentPart('pressure_support'), ComponentPart('rhtraits'))

    @classmethod
    def load(cls, info: dict[str, Any]) -> Self:
        return super().load(leave_thick_options(info, _THICK_OPTIONS, 'disk'))

    @staticmethod
    def has_height() -> bool:
        return False

    @classmethod
    def trait_table(cls) -> TraitTable:
        return _build.THIN_DISK_TRAITS


class ThickDisk(Disk, abc.ABC):
    """
    A disk of rings whose density has a height, smooth or made of
    clouds: the base of the thick disks of lines (LineThickDisk), of a
    continuum (ContinuumThickDisk) and of dust (DustThickDisk). It is
    evaluated at every voxel of a grid with a depth axis (its clouds
    drawn at random from its density; see Clouds), and its properties
    are the traits of its parts (see traits), with the height of each
    density trait (its density height traits).

    A smooth one takes the light of each ring that crosses a voxel
    (several where the rings of a tilted or loose disk overlap), along
    the whole line of sight through the centre of the voxel: a layer
    thinner than a voxel is deep keeps its light. Where the light
    changes across the voxel on the sky, that is not its mean (e.g. a
    layer thinner than a voxel seen near edge-on): the subpixels of an
    observation take the mean of more lines of sight. Its clouds have no
    such limit.

    Parameters
    ----------
    rptraits : RPTrait or Sequence of RPTrait
        Its density polar traits: the density per unit area of its
        plane, seen face-on (parameters 'rpt_*'): its light, or the
        optical depth of dust, of the role of its type.
    rhtraits : RHTrait or Sequence of RHTrait
        Its density height traits, the probability density of the
        distance from its plane: one that every polar trait shares
        (parameters 'rht_*'), or one for each polar trait, in their
        order (parameters 'rht_*', 'rht2_*', ...); or its vertical
        equilibrium, the one that they all share, which its galaxy
        derives (see traits.RHTraitEquilibrium).
    vptraits, dptraits : optional
        Its velocity and dispersion polar traits (as those of ThinDisk).
        A disk with both moves, as a spectral axis needs to see its
        lines.
    vhtraits : VHTrait or Sequence of VHTrait, optional
        Its velocity height traits, one shared or one for each velocity
        polar trait (as rhtraits; None items or none at all: the
        velocity does not change with the height).
    dhtraits : DHTrait or Sequence of DHTrait, optional
        Its dispersion height traits, one shared or one for each
        dispersion polar trait (as vhtraits).
    equilibrium : DispersionEquilibrium, optional
        The dispersion of its vertical equilibrium, which its galaxy
        derives and adds in quadrature to that of its dispersion traits
        (see traits.DispersionEquilibrium): with velocity traits, it
        moves with this dispersion alone, or with dispersion traits too.
    pressure_support, fluid : optional
        As those of ThinDisk.
    zptraits : ZPTrait or Sequence of ZPTrait, optional
        Its vertical distortion polar traits (e.g. a warp out of its
        plane).
    sptraits : SPTrait or Sequence of SPTrait, optional
        Its selection polar traits: the parts of the disk that are kept
        (e.g. a range of azimuths), for all its roles.
    loose : bool, optional
        Whether its centre and systemic velocity are node-wise (a value
        for each ring).
    tilted : bool, optional
        Whether its position angle and inclination are node-wise.
    rnodes : Nodes or Sequence of float
        The radii of its rings (arcsec), from 0: given, or evenly spaced
        (in configurations {max, sep} or {max, len}; see Nodes), which
        its configuration keeps. They say where its node-wise parameters
        are given, not where it ends: beyond its last radius, its
        density fades out exponentially, by the slope of its profile, or
        within about half its last ring for node-wise or flat density
        (see traits.RPTrait.tail_scale), and its other node-wise
        parameters keep their values there.
    rstep : float, optional
        The width of the rings it is evaluated on, at most half the
        smallest separation of its radii; by default that, or 1 if less.
    interp : str, optional
        How its node-wise parameters are interpolated between its radii:
        'linear', 'akima' or 'pchip'.
    clouds : Clouds, optional
        Its clouds, if it is made of clouds; by default, it is smooth.
        Fits of thick or warped disks are usually faster, and closer to
        the data, with clouds.
    name : str, optional
        Its name (see Component).

    Raises
    ------
    ValueError
        If the options are not valid (e.g. the rings), or its parts and
        roles do not go together (e.g. lines without kinematics).
    """

    shape_name = 'thick_disk'
    shape_title = 'Thick disk'

    config_titles = dict(equilibrium='Dispersion from equilibrium')
    config_start = ThinDisk.config_start | dict(
        rhtraits=dict(type='sech2', zmax=6))

    shape_parts = (
        ComponentPart('rnodes'), ComponentPart('rptraits', 'rhtraits'),
        ComponentPart('vptraits', 'vhtraits'),
        ComponentPart('dptraits', 'dhtraits'), ComponentPart('equilibrium'),
        ComponentPart('light'), ComponentPart('zptraits'),
        ComponentPart('sptraits'), ComponentPart('opacity'),
        ComponentPart('clouds'), ComponentPart('pressure_support'))

    @staticmethod
    def has_height() -> bool:
        return True

    @classmethod
    def trait_table(cls) -> TraitTable:
        return _build.THICK_DISK_TRAITS


class LineThinDisk(LineRole, ThinDisk):
    """
    A flat disk of rings that emits lines (e.g. the ionised or atomic
    gas of a disk galaxy). It moves with its velocity and dispersion
    traits, as a spectral axis needs; still, images see it.

    See ThinDisk and LineRole.
    """

    @staticmethod
    def type() -> str:
        return 'line_thin_disk'

    @staticmethod
    def type_title() -> str:
        return 'Thin disk of lines'

    def __init__(
            self,
            rptraits: traits.RPTrait | Sequence[traits.RPTrait],
            rhtraits: traits.RHTrait | Sequence[traits.RHTrait] | None = None,
            vptraits: traits.VPTrait | Sequence[traits.VPTrait] | None = None,
            dptraits: traits.DPTrait | Sequence[traits.DPTrait] | None = None,
            pressure_support: PressureSupport | None = None,
            fluid: str | Sequence[str] | None = None,
            lines: str | Line | Sequence[str | Line] | None = None,
            unit: str | astropy.units.UnitBase | None = None,
            sptraits: traits.SPTrait | Sequence[traits.SPTrait] | None = None,
            loose: bool = False,
            tilted: bool = False,
            rnodes: Nodes | RNodes | None = None,
            rstep: Length | None = None,
            interp: Interp = 'linear',
            name: str | None = None
    ):
        check_options(LineThinDisk.__init__, locals())
        super().__init__(
            rptraits=rptraits, rhtraits=rhtraits, vptraits=vptraits,
            dptraits=dptraits, pressure_support=pressure_support,
            fluid=fluid, light=self.make_light(lines, unit),
            sptraits=sptraits, loose=loose, tilted=tilted, rnodes=rnodes,
            rstep=rstep, interp=interp, name=name)


class ContinuumThinDisk(ContinuumRole, ThinDisk):
    """
    A flat disk of rings that emits a continuum (e.g. the stars of a
    disk, seen in a band). Still, as images see it, or moving with its
    velocity and dispersion traits, as the velocities of stars (losvd)
    see it.

    See ThinDisk and ContinuumRole.
    """

    @staticmethod
    def type() -> str:
        return 'continuum_thin_disk'

    @staticmethod
    def type_title() -> str:
        return 'Thin disk of continuum'

    def __init__(
            self,
            rptraits: traits.RPTrait | Sequence[traits.RPTrait],
            rhtraits: traits.RHTrait | Sequence[traits.RHTrait] | None = None,
            vptraits: traits.VPTrait | Sequence[traits.VPTrait] | None = None,
            dptraits: traits.DPTrait | Sequence[traits.DPTrait] | None = None,
            pressure_support: PressureSupport | None = None,
            fluid: str | Sequence[str] | None = None,
            bands: str | Band | Sequence[str | Band] | None = None,
            unit: str | astropy.units.UnitBase | None = None,
            sptraits: traits.SPTrait | Sequence[traits.SPTrait] | None = None,
            loose: bool = False,
            tilted: bool = False,
            rnodes: Nodes | RNodes | None = None,
            rstep: Length | None = None,
            interp: Interp = 'linear',
            name: str | None = None
    ):
        check_options(ContinuumThinDisk.__init__, locals())
        super().__init__(
            rptraits=rptraits, rhtraits=rhtraits, vptraits=vptraits,
            dptraits=dptraits, pressure_support=pressure_support,
            fluid=fluid, light=self.make_light(bands, unit),
            sptraits=sptraits, loose=loose, tilted=tilted, rnodes=rnodes,
            rstep=rstep, interp=interp, name=name)


class LineThickDisk(SelfAbsorbingRole, ThickDisk):
    """
    A thick disk of rings that emits lines, and can absorb them
    (e.g. HI, with its self-absorption). It moves with its velocity
    traits and a dispersion (its dispersion traits, its equilibrium, or
    both), as a spectral axis and its self-absorption need; still,
    images see it.

    See ThickDisk and SelfAbsorbingRole.
    """

    @staticmethod
    def type() -> str:
        return 'line_thick_disk'

    @staticmethod
    def type_title() -> str:
        return 'Thick disk of lines'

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
            equilibrium: traits.DispersionEquilibrium | None = None,
            pressure_support: PressureSupport | None = None,
            fluid: str | Sequence[str] | None = None,
            lines: str | Line | Sequence[str | Line] | None = None,
            unit: str | astropy.units.UnitBase | None = None,
            self_absorption: LineOpacity | None = None,
            zptraits: traits.ZPTrait | Sequence[traits.ZPTrait] | None = None,
            sptraits: traits.SPTrait | Sequence[traits.SPTrait] | None = None,
            loose: bool = False,
            tilted: bool = False,
            rnodes: Nodes | RNodes | None = None,
            rstep: Length | None = None,
            interp: Interp = 'linear',
            clouds: Clouds | None = None,
            name: str | None = None
    ):
        check_options(LineThickDisk.__init__, locals())
        self.check_absorption(
            self_absorption is not None, vptraits is not None)
        super().__init__(
            rptraits=rptraits, rhtraits=rhtraits, vptraits=vptraits,
            dptraits=dptraits, vhtraits=vhtraits, dhtraits=dhtraits,
            equilibrium=equilibrium, pressure_support=pressure_support,
            fluid=fluid, light=self.make_light(lines, unit),
            opacity=self_absorption, zptraits=zptraits, sptraits=sptraits,
            loose=loose, tilted=tilted, rnodes=rnodes, rstep=rstep,
            interp=interp, clouds=clouds, name=name)


class ContinuumThickDisk(ContinuumRole, ThickDisk):
    """
    A thick disk of rings that emits a continuum (e.g. the stars of a
    thick disk, seen in a band). Still, or moving with its velocity
    traits and a dispersion, as the velocities of stars (losvd) see it.

    See ThickDisk and ContinuumRole.
    """

    @staticmethod
    def type() -> str:
        return 'continuum_thick_disk'

    @staticmethod
    def type_title() -> str:
        return 'Thick disk of continuum'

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
            equilibrium: traits.DispersionEquilibrium | None = None,
            pressure_support: PressureSupport | None = None,
            fluid: str | Sequence[str] | None = None,
            bands: str | Band | Sequence[str | Band] | None = None,
            unit: str | astropy.units.UnitBase | None = None,
            zptraits: traits.ZPTrait | Sequence[traits.ZPTrait] | None = None,
            sptraits: traits.SPTrait | Sequence[traits.SPTrait] | None = None,
            loose: bool = False,
            tilted: bool = False,
            rnodes: Nodes | RNodes | None = None,
            rstep: Length | None = None,
            interp: Interp = 'linear',
            clouds: Clouds | None = None,
            name: str | None = None
    ):
        check_options(ContinuumThickDisk.__init__, locals())
        super().__init__(
            rptraits=rptraits, rhtraits=rhtraits, vptraits=vptraits,
            dptraits=dptraits, vhtraits=vhtraits, dhtraits=dhtraits,
            equilibrium=equilibrium, pressure_support=pressure_support,
            fluid=fluid, light=self.make_light(bands, unit),
            zptraits=zptraits, sptraits=sptraits, loose=loose,
            tilted=tilted, rnodes=rnodes, rstep=rstep, interp=interp,
            clouds=clouds, name=name)


class DustThickDisk(DustRole, ThickDisk):
    """
    A thick disk of rings of dust, which dims the light of every
    component behind it and within it (e.g. a dust lane). It does not
    move, but for the vertical equilibrium of its thickness (rhtraits of
    the type equilibrium), which takes its dispersion (and for the
    gravity 'rotation' its velocity traits; 'sheet' takes its fluid): it
    then has velocity and dispersion traits, but no systemic velocity.

    See ThickDisk and DustRole.

    Raises
    ------
    ValueError
        If it has velocity or dispersion traits without the vertical
        equilibrium of its thickness.
    """

    @staticmethod
    def type() -> str:
        return 'dust_thick_disk'

    @staticmethod
    def type_title() -> str:
        return 'Thick disk of dust'

    def __init__(
            self,
            rptraits: traits.RPTrait | Sequence[traits.RPTrait],
            rhtraits: traits.RHTrait | Sequence[traits.RHTrait],
            vptraits: traits.VPTrait | Sequence[traits.VPTrait] | None = None,
            dptraits: traits.DPTrait | Sequence[traits.DPTrait] | None = None,
            fluid: str | Sequence[str] | None = None,
            law: ExtinctionLaw | None = None,
            zptraits: traits.ZPTrait | Sequence[traits.ZPTrait] | None = None,
            sptraits: traits.SPTrait | Sequence[traits.SPTrait] | None = None,
            loose: bool = False,
            tilted: bool = False,
            rnodes: Nodes | RNodes | None = None,
            rstep: Length | None = None,
            interp: Interp = 'linear',
            clouds: Clouds | None = None,
            name: str | None = None
    ):
        check_options(DustThickDisk.__init__, locals())
        super().__init__(
            rptraits=rptraits, rhtraits=rhtraits, vptraits=vptraits,
            dptraits=dptraits, fluid=fluid, opacity=self.make_opacity(law),
            zptraits=zptraits, sptraits=sptraits, loose=loose,
            tilted=tilted, rnodes=rnodes, rstep=rstep, interp=interp,
            clouds=clouds, name=name)
        if self.kinematics() is not None \
                and self.height_equilibrium() is None:
            raise InputError(
                "dust moves only for the vertical equilibrium of its "
                "thickness: give it rhtraits of the type equilibrium, or "
                "no vptraits and dptraits", ['vptraits'])
