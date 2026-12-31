"""
The bar components: the light of a bar of stars of a barred galaxy, a
light profile (LightProfile) laid out in a shape (see shapes.BarShape),
which turns as a whole, while its stars stream along it: thin (ThinBar),
in its plane, or thick (ThickBar).

References
----------
Tremaine S., Weinberg M. D., 1984, ApJ 282, L5
"""

import abc
from collections.abc import Sequence
from typing import Any, Self

import astropy.units
import numpy as np

from gbkfit.config import InputError, check_options
from gbkfit.driver import Driver
from gbkfit.grid import Length
from gbkfit.math.interpolation import Interp
from gbkfit.params import ParamDesc, ParamScalarDesc, ParamValues
from ...geometries import Turn, geometry_pdesc
from ...mass.base import DiskDensity, FollowedDensity, SpheroidDensity
from ...mass.shapes import ShapeFlattened
from .. import traits
from .._line_opacity import LineOpacity
from .._motion import ComponentMotion, TraitsMotion, traits_motion
from .._nodal import OFF_DISK_MOTION, TraitTable
from ..base import ComponentPart, leave_thick_options
from ..extinction import ExtinctionLaw
from ..light_profiles import LightProfile
from ..lines import Band, Line
from ..nodes import Nodes, RNodes, as_nodes
from ..profiled import ProfiledComponent, RMax
from ..roles import (
    ContinuumRole, DustRole, Light, LineRole, Opacity, SelfAbsorbingRole)
from ..stage import ComponentState
from ._density import ThinBarDensity
from ._plan import BarPlan, bar_frame
from ._profiles import (
    BarProfiles, bar_families, outline_means, share_beyond)
from .shapes import BarOval, BarShape, bar_shape_parser


__all__ = [
    'Bar',
    'ContinuumThickBar',
    'ContinuumThinBar',
    'DustThickBar',
    'LineThickBar',
    'LineThinBar',
    'ThickBar',
    'ThinBar'
]


# The options of a thick bar that a thin one does not take
_THICK_OPTIONS = ('vhtraits', 'self_absorption')

# The geometric parameters of a bar: its centre, the orientation of its
# plane, that of the disk it is in, and its azimuth there; and with
# kinematics, its systemic velocity and its pattern speed
_PLACE_PDESCS = {
    name: geometry_pdesc(name)
    for name in ('xpos', 'ypos', 'posa', 'incl')} | dict(
        azim=ParamScalarDesc(
            title='Bar azimuth',
            desc="the azimuth of the long axis of the bar in its plane, from "
                 "the major axis of the plane", unit='deg', default=30,
            period=180))
_MOTION_PDESCS = dict(
    vsys=geometry_pdesc('vsys'),
    omega=ParamScalarDesc(
        title='Pattern speed',
        desc="the angular speed of the bar as a whole, positive in the "
             "direction of a positive rotation", unit='km / (s arcsec)',
        default=20))

# The traits that the stars of a thick bar take (see Bar): the traits of
# motion off a disk (see OFF_DISK_MOTION) that are the same all around,
# as a stream that keeps the shape of the bar is, along its curves
# ('tan'); and dispersion traits isotropic or along its axes, of the
# factor one in height
THICK_BAR_TRAITS = TraitTable('thick bar', dict(
    vpt=tuple(
        cls for cls in OFF_DISK_MOTION['vpt']
        if cls is not traits.VPTraitNWHarmonic),
    vht=OFF_DISK_MOTION['vht'],
    dpt=OFF_DISK_MOTION['dpt'],
    dht=(traits.DHTraitOne,)),
    ('tan',), traits.DPT_BAR_DIRECTIONS)

# Those of a thin bar: the same, but for the height traits
THIN_BAR_TRAITS = TraitTable(
    'thin bar', THICK_BAR_TRAITS.classes | dict(vht=(traits.VHTraitOne,)),
    THICK_BAR_TRAITS.directions, THICK_BAR_TRAITS.dispersion_directions)


class Bar(ProfiledComponent[BarShape], abc.ABC):
    """
    A bar of stars in the plane of a barred galaxy: a light profile laid
    out in a shape (see BarShape and ProfiledComponent) along its long
    axis, at the azimuth azim in the plane of the position angle posa
    and the inclination incl (that of its disk, whose parameters its own
    can be tied to): the base of the thin bars (ThinBar), whose light is
    in their plane, and the thick ones (ThickBar), which have a height.
    Its profile is that of its light seen face-on, along its long axis.

    With kinematics, it turns as a whole around the axis of its plane,
    of the pattern speed omega, while its stars stream along the curves
    of a constant radius s of its shape: at the point (x, y), x along
    the bar and y across it, their mean velocity is

        omega (-y, x) + V p (-ds/dy, ds/dx),

    of the speed V(s) where they cross the short axis, that of its
    velocity traits. The stream follows the shape, so that it keeps the
    bar as it is while it turns (the equation of continuity holds at
    every point, as the method of Tremaine and Weinberg 1984 for the
    pattern speed needs). The dispersion is that of a velocity ellipsoid
    along the axes of the bar, of its dispersion traits of the radius
    and the azimuth from its long axis. Its stars take neither the mass
    of their galaxy nor its gravity.

    The gravity of a mass that follows it is that of its mean around the
    axis of its plane (as of a disk of spiral arms).
    """

    noun = 'bar'

    config_start = dict(
        profile=dict(type='ferrers'),
        vptraits=dict(type='uniform', direction='tan'),
        dptraits=dict(type='uniform'))

    def _shape_options(self) -> dict[str, Any]:
        return dict(shape=bar_shape_parser.dump(self._bar_shape))

    def __init__(
            self,
            *,
            profile: LightProfile,
            rmax: RMax,
            shape: BarShape | None,
            light: Light | None = None,
            vptraits: traits.VPTrait | Sequence[traits.VPTrait] | None = None,
            dptraits: traits.DPTrait | Sequence[traits.DPTrait] | None = None,
            vhtraits:
            traits.VHTrait | Sequence[traits.VHTrait | None] | None = None,
            rnodes: Nodes | RNodes | None,
            rstep: Length | None = None,
            interp: Interp,
            opacity: Opacity | None = None,
            name: str | None
    ):
        # The options are checked by the constructor of the subclass,
        # which passes those of its type by name. The nodes are in the
        # form they were given in, for its configuration
        if not profile.takes_shape():
            raise InputError(
                f"the light profile '{profile.type()}' has the axis ratios "
                f"of its terms, of spheroids: a bar does not take it",
                ['profile'])
        self._bar_shape = BarOval() if shape is None else shape
        nodes = None if rnodes is None else as_nodes(rnodes)
        self._traits_motion = traits_motion(
            self.trait_table(), float(rmax), vptraits, dptraits, vhtraits,
            nodes, rstep, interp)
        geometry = _PLACE_PDESCS if self._traits_motion is None \
            else _PLACE_PDESCS | _MOTION_PDESCS
        super().__init__(
            profile=profile, rmax=rmax, shape=self._bar_shape,
            geometry=geometry, motion=self._traits_motion, light=light,
            opacity=opacity, rnodes=nodes, interp=interp, name=name)

    @classmethod
    @abc.abstractmethod
    def trait_table(cls) -> TraitTable:
        """Return the traits that it takes."""

    def bar_shape(self) -> BarShape:
        """Return its shape."""
        return self._bar_shape

    def traits_motion(self) -> TraitsMotion | None:
        """Return how its stars move, if they do."""
        return self._traits_motion

    @abc.abstractmethod
    def height(self, params: ParamValues) -> float:
        """
        Return its height over its length, at the values of its
        parameters: 0 of a thin one.
        """

    def reach(self, params: ParamValues) -> float:
        return max(self._bar_shape.reach(params), self.height(params))

    def flux(self, params: ParamValues, state: ComponentState | None) -> float:
        # That of its profile, within its outline
        return self._profile.flux(params) * self._bar_shape.area(params)

    def sky_gap(self) -> str | None:
        return (
            f"{self.mention('bar')} is followed by its mean around the axis "
            f"of its plane, not by its shape on the sky")

    def profile_families(self) -> dict[str, tuple[float, float]]:
        return bar_families(self)

    def profiles(self, driver: Driver) -> BarProfiles:
        return BarProfiles(self, driver)

    def traits_plan(self, driver: Driver) -> BarPlan:
        """
        Plan the evaluation of the traits of its motion at points
        (see _profiles.TraitsPlan) on a driver, in float64.
        """
        return BarPlan(self, driver, 0, np.float64, self._traits_motion)

    def _plan(
            self,
            driver: Driver,
            dtype: np.dtype,
            nlines: int,
            motion: ComponentMotion | None,
            opacity_rows: Sequence[int] | None,
            turn: Turn | None
    ) -> BarPlan:
        return BarPlan(
            self, driver, nlines, dtype, motion, opacity_rows, turn)


class ThinBar(Bar, abc.ABC):
    """
    A bar whose light is in its plane: the base of the thin bars of
    lines (LineThinBar) and of a continuum (ContinuumThinBar), e.g. of
    the gas of a thin disk. It is evaluated at every pixel of the grid,
    where its plane crosses the line of sight (as a thin disk is, see
    ThinDisk; edge-on, it is not seen).

    The bars of stars are thick: a thin one that fits the image of a
    thick one is too wide (e.g. by 40% at an inclination of 60 degrees,
    of a width of 0.35 and a height of 0.2 of its length, along the
    major axis). A bar that has a height, is of dust or absorbs its
    lines is a thick bar (see ThickBar).

    Parameters
    ----------
    profile : LightProfile
        Its light profile, of one that takes a shape.
    rmax : float
        How far it is drawn on a grid with a depth axis: the radius
        (arcsec) of the sphere around its centre that holds its light
        there, which sets the depth axis (see Bounded). On a grid
        without one, it is drawn to any radius.
    shape : BarShape, optional
        Its shape: an oval (the default), or boxy.
    vptraits : VPTrait or Sequence of VPTrait, optional
        The velocity polar traits of its stream (parameters 'vpt_*'),
        along it ('tan'). A bar with vptraits and dptraits moves.
    dptraits : DPTrait or Sequence of DPTrait, optional
        The velocity dispersion polar traits (parameters 'dpt_*'):
        isotropic, or each along an axis of the bar ('along' it,
        'across' it, or 'ver', the vertical).
    rnodes : Nodes or Sequence of float, optional
        The radii of its nodes along its long axis (arcsec), from 0 to
        rmax at least; by default 0 and rmax. A profile given at nodes
        (see LightNodewise) takes them, and its traits.
    rstep : float, optional
        The width of the rings its traits are evaluated on, at most half
        the smallest separation of its radii; by default that, or 1 if
        less.
    interp : str, optional
        How the values at its nodes are interpolated between them:
        'linear', 'akima' or 'pchip'.
    name : str, optional
        Its name (see Component).

    Raises
    ------
    ValueError
        If rmax is not a finite number greater than zero, the profile
        has axis ratios of its own, the nodes are not valid or not from
        0 to rmax at least, the traits are not valid
        (see component_traits.KinematicTraits) or a thin bar does not
        take one of them (see THIN_BAR_TRAITS), or an option of nodes or
        traits is given without them.
    """

    shape_name = 'thin_bar'
    shape_title = 'Thin bar'

    shape_parts = (
        ComponentPart('profile'), ComponentPart('shape'),
        ComponentPart('vptraits'), ComponentPart('dptraits'),
        ComponentPart('light'))

    @classmethod
    def load(cls, info: dict[str, Any]) -> Self:
        return super().load(leave_thick_options(info, _THICK_OPTIONS, 'bar'))

    @classmethod
    def trait_table(cls) -> TraitTable:
        return THIN_BAR_TRAITS

    @staticmethod
    def has_height() -> bool:
        return False

    def is_thin(self) -> bool:
        return True

    def needs_depth(self, spectral: bool) -> bool:
        return False

    def height(self, params: ParamValues) -> float:
        return 0.0

    def extent_cut(self, params: ParamValues) -> tuple[str, float]:
        # Of its light in its plane
        return 'rmax', share_beyond(
            self._profile, params, self._rmax / self.reach(params))

    def _depth_at(self, params: ParamValues, r: float) -> None:
        return None

    def followed_density(self) -> FollowedDensity:
        """
        Return what the mass can follow of its density (see Followable):
        a thin disk, its mean around the axis of its plane.
        """
        return FollowedDensity(DiskDensity, thick=False)

    def mass_density(
            self,
            params: ParamValues,
            kpc_per_arcsec: float,
            mass_per_unit_: float | None
    ) -> ThinBarDensity:
        return ThinBarDensity(self, params, kpc_per_arcsec, mass_per_unit_)


class ThickBar(Bar, abc.ABC):
    """
    A bar with a height: the base of the thick bars of lines
    (LineThickBar), of a continuum (ContinuumThickBar) and of dust
    (DustThickBar). At the height z above its plane, its profile is of
    the radius m^2 = s^2 + (z / q)^2, s that of its shape
    (see BarShape), of its height q over its length. As an image alone
    does not tell how thick a bar is, tie q, or give it a prior.

    The speed of its stream changes with |z| as its height traits give,
    and its dispersion traits are of the radius sqrt(s^2 + z^2). A bar
    as wide as it is long, without a pattern speed, is a flattened
    spheroid of the same traits. The mean of its density around the axis
    of its plane, which a mass that follows it has, is exactly a mean of
    flattened spheroids, one for each azimuth.

    Parameters
    ----------
    profile : LightProfile
        Its light profile (of the optical depth of a bar of dust), of
        one that takes a shape.
    rmax : float
        How far it is drawn on a grid with a depth axis: the radius
        (arcsec) of the sphere around its centre that holds its light
        there, which sets the depth axis (see Bounded).
    shape, vptraits, dptraits : optional
        As those of ThinBar.
    vhtraits : VHTrait or Sequence of VHTrait, optional
        The velocity height traits, one for each velocity polar trait
        (of the factor one where none are given).
    rnodes, rstep, interp, name : optional
        As those of ThinBar.

    Raises
    ------
    ValueError
        As ThinBar (of the traits THICK_BAR_TRAITS).
    """

    shape_name = 'thick_bar'
    shape_title = 'Thick bar'

    shape_parts = (
        ComponentPart('profile'), ComponentPart('shape'),
        ComponentPart('vptraits', 'vhtraits'), ComponentPart('dptraits'),
        ComponentPart('light'), ComponentPart('opacity'))

    @classmethod
    def trait_table(cls) -> TraitTable:
        return THICK_BAR_TRAITS

    def shape_pdescs(self) -> dict[str, ParamDesc]:
        return super().shape_pdescs() | dict(q=ParamScalarDesc(
            title='Height over length',
            desc="the height of the bar over its length: its thickness over "
                 "its long axis",
            min=0, min_exclusive=True, max=1, unit='', default=0.25))

    def height(self, params: ParamValues) -> float:
        return float(params['q'])

    def _depth_at(self, params: ParamValues, r: float) -> float:
        # That of its profile seen face-on (as a sphere), times the
        # length of its body of the radius 1 along the line of sight
        # over that of the sphere (exactly, of an oval)
        R, z = np.array([r]), np.zeros(1)
        round_ = float(
            self._profile.projected_density(params, 1.0, 0.0, R, z)[0]
            / self._profile.light(params, 1.0)(R, z)[0][0])
        x, y, z = bar_frame(params)[:, 2]
        s = np.hypot(x, y) * self._bar_shape.outline(
            params, np.arctan2(y, x))
        return round_ / float(np.hypot(s, z / self.height(params)))

    def mass_density(
            self,
            params: ParamValues,
            kpc_per_arcsec: float,
            mass_per_unit_: float | None
    ) -> SpheroidDensity:
        # Its mean around the axis: at each azimuth, where the radius of
        # its outline is g R, m^2 = g^2 (R^2 + z^2 / (q g)^2), a
        # flattened spheroid of the axis ratio q g and of its profile, g
        # times smaller
        shape, terms, q = ShapeFlattened(), [], self.height(params)
        for g, share in outline_means(self._bar_shape, params):
            seen = dict(params) | dict(q=q * g) | {
                name: np.asarray(params[name]) * share
                for name in self._profile.amplitudes()}
            terms += self._profile.mass_terms(
                seen, shape, kpc_per_arcsec / g)
        return SpheroidDensity(terms, mass_per_unit_)


class LineThinBar(LineRole, ThinBar):
    """
    A flat bar that emits lines (e.g. of its gas). It moves as its
    traits give, as a spectral axis needs; still, images see it.

    See ThinBar and LineRole.
    """

    @staticmethod
    def type() -> str:
        return 'line_thin_bar'

    @staticmethod
    def type_title() -> str:
        return 'Thin bar of lines'

    def __init__(
            self,
            profile: LightProfile,
            rmax: RMax,
            shape: BarShape | None = None,
            vptraits: traits.VPTrait | Sequence[traits.VPTrait] | None = None,
            dptraits: traits.DPTrait | Sequence[traits.DPTrait] | None = None,
            lines: str | Line | Sequence[str | Line] | None = None,
            unit: str | astropy.units.UnitBase | None = None,
            rnodes: Nodes | RNodes | None = None,
            rstep: Length | None = None,
            interp: Interp = 'linear',
            name: str | None = None
    ):
        check_options(LineThinBar.__init__, locals())
        super().__init__(
            profile=profile, rmax=rmax, light=self.make_light(lines, unit),
            shape=shape, vptraits=vptraits, dptraits=dptraits,
            rnodes=rnodes, rstep=rstep, interp=interp, name=name)


class ContinuumThinBar(ContinuumRole, ThinBar):
    """
    A flat bar that emits a continuum (its stars, seen in a band).
    Still, or moving as its traits give.

    See ThinBar and ContinuumRole.
    """

    @staticmethod
    def type() -> str:
        return 'continuum_thin_bar'

    @staticmethod
    def type_title() -> str:
        return 'Thin bar of continuum'

    def __init__(
            self,
            profile: LightProfile,
            rmax: RMax,
            shape: BarShape | None = None,
            vptraits: traits.VPTrait | Sequence[traits.VPTrait] | None = None,
            dptraits: traits.DPTrait | Sequence[traits.DPTrait] | None = None,
            bands: str | Band | Sequence[str | Band] | None = None,
            unit: str | astropy.units.UnitBase | None = None,
            rnodes: Nodes | RNodes | None = None,
            rstep: Length | None = None,
            interp: Interp = 'linear',
            name: str | None = None
    ):
        check_options(ContinuumThinBar.__init__, locals())
        super().__init__(
            profile=profile, rmax=rmax, light=self.make_light(bands, unit),
            shape=shape, vptraits=vptraits, dptraits=dptraits,
            rnodes=rnodes, rstep=rstep, interp=interp, name=name)


class LineThickBar(SelfAbsorbingRole, ThickBar):
    """
    A thick bar that emits lines, and can absorb them (e.g. of its gas;
    the coefficients of its self-absorption are traits of the radius and
    the azimuth of its dispersion traits). It moves as its traits give,
    as a spectral axis and its self-absorption need; still, images see
    it.

    See ThickBar and SelfAbsorbingRole.
    """

    @staticmethod
    def type() -> str:
        return 'line_thick_bar'

    @staticmethod
    def type_title() -> str:
        return 'Thick bar of lines'

    def __init__(
            self,
            profile: LightProfile,
            rmax: RMax,
            shape: BarShape | None = None,
            vptraits: traits.VPTrait | Sequence[traits.VPTrait] | None = None,
            dptraits: traits.DPTrait | Sequence[traits.DPTrait] | None = None,
            vhtraits:
            traits.VHTrait | Sequence[traits.VHTrait | None] | None = None,
            lines: str | Line | Sequence[str | Line] | None = None,
            unit: str | astropy.units.UnitBase | None = None,
            self_absorption: LineOpacity | None = None,
            rnodes: Nodes | RNodes | None = None,
            rstep: Length | None = None,
            interp: Interp = 'linear',
            name: str | None = None
    ):
        check_options(LineThickBar.__init__, locals())
        self.check_absorption(
            self_absorption is not None, vptraits is not None)
        super().__init__(
            profile=profile, rmax=rmax, light=self.make_light(lines, unit),
            shape=shape, vptraits=vptraits, dptraits=dptraits,
            vhtraits=vhtraits, rnodes=rnodes, rstep=rstep, interp=interp,
            opacity=self_absorption, name=name)


class ContinuumThickBar(ContinuumRole, ThickBar):
    """
    A thick bar that emits a continuum (its stars, seen in a band).
    Still, or moving as its traits give.

    See ThickBar and ContinuumRole.
    """

    @staticmethod
    def type() -> str:
        return 'continuum_thick_bar'

    @staticmethod
    def type_title() -> str:
        return 'Thick bar of continuum'

    def __init__(
            self,
            profile: LightProfile,
            rmax: RMax,
            shape: BarShape | None = None,
            vptraits: traits.VPTrait | Sequence[traits.VPTrait] | None = None,
            dptraits: traits.DPTrait | Sequence[traits.DPTrait] | None = None,
            vhtraits:
            traits.VHTrait | Sequence[traits.VHTrait | None] | None = None,
            bands: str | Band | Sequence[str | Band] | None = None,
            unit: str | astropy.units.UnitBase | None = None,
            rnodes: Nodes | RNodes | None = None,
            rstep: Length | None = None,
            interp: Interp = 'linear',
            name: str | None = None
    ):
        check_options(ContinuumThickBar.__init__, locals())
        super().__init__(
            profile=profile, rmax=rmax, light=self.make_light(bands, unit),
            shape=shape, vptraits=vptraits, dptraits=dptraits,
            vhtraits=vhtraits, rnodes=rnodes, rstep=rstep, interp=interp,
            name=name)


class DustThickBar(DustRole, ThickBar):
    """
    A thick bar of dust: its profile is that of the optical depth at V,
    which dims the light behind it and within it.

    See ThickBar and DustRole.
    """

    @staticmethod
    def type() -> str:
        return 'dust_thick_bar'

    @staticmethod
    def type_title() -> str:
        return 'Thick bar of dust'

    def __init__(
            self,
            profile: LightProfile,
            rmax: RMax,
            shape: BarShape | None = None,
            law: ExtinctionLaw | None = None,
            rnodes: Nodes | RNodes | None = None,
            interp: Interp = 'linear',
            name: str | None = None
    ):
        check_options(DustThickBar.__init__, locals())
        super().__init__(
            profile=profile, rmax=rmax, shape=shape, rnodes=rnodes,
            interp=interp, opacity=self.make_opacity(law), name=name)
