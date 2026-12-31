"""
The bar components: the light of a bar of stars of a barred galaxy
(Bar), a light profile (LightProfile) laid out in a shape
(see shapes.BarShape), which turns as a whole, while its stars stream
along it.

References
----------
Tremaine S., Weinberg M. D., 1984, ApJ 282, L5
"""

import abc
from collections.abc import Sequence
from typing import Any

import astropy.units
import numpy as np

from gbkfit.config import InputError, check_options
from gbkfit.driver import Driver
from gbkfit.grid import Length
from gbkfit.math.interpolation import Interp
from gbkfit.params import ParamScalarDesc, ParamValues
from ...geometries import Turn, geometry_pdesc, plane_frame
from ...mass.profiles import SpheroidProfile
from ...mass.shapes import ShapeFlattened, SpheroidShape
from .. import traits
from .._line_opacity import LineOpacity
from .._motion import ComponentMotion, TraitsMotion, traits_motion
from .._nodal import OFF_DISK_MOTION, TraitTable
from .._profiled_plan import ProfiledPlan
from ..base import ComponentPart
from ..extinction import ExtinctionLaw
from ..light_profiles import LightProfile
from ..lines import Band, Line
from ..nodes import Nodes, RNodes, as_nodes
from ..peaks import Peak
from ..plan import NativeGrid
from ..profiled import ProfiledComponent, RMax
from ..roles import (
    ContinuumRole, DustRole, Light, Opacity, SelfAbsorbingRole)
from ..stage import ComponentState
from ._profiles import BarProfiles, bar_families, outline_means
from .shapes import BarOval, BarShape, bar_shape_parser


__all__ = [
    'Bar',
    'ContinuumBar',
    'DustBar',
    'LineBar'
]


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

# The traits that the stars of a bar take (see Bar): the traits of
# motion off a disk (see OFF_DISK_MOTION) that are the same all around,
# as a stream that keeps the shape of the bar is, along its curves
# ('tan'); and dispersion traits isotropic or along its axes, of the
# factor one in height
BAR_TRAITS = TraitTable('bar', dict(
    vpt=tuple(
        cls for cls in OFF_DISK_MOTION['vpt']
        if cls is not traits.VPTraitNWHarmonic),
    vht=OFF_DISK_MOTION['vht'],
    dpt=OFF_DISK_MOTION['dpt'],
    dht=(traits.DHTraitOne,)),
    ('tan',), traits.DPT_BAR_DIRECTIONS)


class Bar(ProfiledComponent[BarShape], abc.ABC):
    """
    A bar of stars in the plane of a barred galaxy: a light profile laid
    out in a shape (see BarShape and ProfiledComponent) along its long
    axis, at the azimuth azim in the plane of the position angle posa
    and the inclination incl (that of its disk, whose parameters its own
    can be tied to). Its profile is that of its light seen face-on,
    along its long axis; as an image alone does not tell how thick a bar
    is, tie its height q, or give it a prior.

    With kinematics, it turns as a whole around the axis of its plane,
    of the pattern speed omega, while its stars stream along the curves
    of a constant radius s of its shape: at the point (x, y), x along
    the bar and y across it, at the height z, their mean velocity is

        omega (-y, x) + V p (-ds/dy, ds/dx),

    of the speed V(s, |z|) where they cross the short axis, that of its
    velocity traits (of s) times their height traits. The stream follows
    the shape, so that it keeps the bar as it is while it turns (the
    equation of continuity holds at every point, as the method of
    Tremaine and Weinberg 1984 for the pattern speed needs). The
    dispersion is that of a velocity ellipsoid along the axes of the
    bar, of its dispersion traits of the radius sqrt(s^2 + z^2) and the
    azimuth from its long axis. A bar as wide as it is long, without a
    pattern speed, is a flattened spheroid of the same traits. Its stars
    take neither the mass of their galaxy nor its gravity.

    The gravity of a mass that follows it is that of its mean around the
    axis of its plane (as of a disk of spiral arms): exactly a mean of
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
    shape : BarShape, optional
        Its shape: an oval (the default), or boxy.
    vptraits : VPTrait or Sequence of VPTrait, optional
        The velocity polar traits of its stream (parameters 'vpt_*'),
        along it ('tan'). A bar with vptraits and dptraits moves.
    dptraits : DPTrait or Sequence of DPTrait, optional
        The velocity dispersion polar traits (parameters 'dpt_*'):
        isotropic, or each along an axis of the bar ('along' it,
        'across' it, or 'ver', the vertical).
    vhtraits : optional
        The velocity height traits, one for each velocity polar trait
        (of the factor one where none are given).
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
        (see component_traits.KinematicTraits) or a bar does not take
        one of them (see BAR_TRAITS), or an option of nodes or traits is
        given without them.
    """

    noun = 'bar'
    shape_name = 'bar'
    shape_title = 'Bar'

    config_start = dict(
        profile=dict(type='ferrers'),
        vptraits=dict(type='uniform', direction='tan'),
        dptraits=dict(type='uniform'))

    shape_parts = (
        ComponentPart('profile'), ComponentPart('shape'),
        ComponentPart('vptraits', 'vhtraits'), ComponentPart('dptraits'),
        ComponentPart('light'), ComponentPart('opacity'))

    @classmethod
    def trait_table(cls) -> TraitTable:
        return BAR_TRAITS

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
            BAR_TRAITS, float(rmax), vptraits, dptraits, vhtraits, nodes,
            rstep, interp)
        geometry = _PLACE_PDESCS if self._traits_motion is None \
            else _PLACE_PDESCS | _MOTION_PDESCS
        super().__init__(
            profile=profile, rmax=rmax, shape=self._bar_shape,
            geometry=geometry, motion=self._traits_motion, light=light,
            opacity=opacity, rnodes=nodes, interp=interp, name=name)

    def bar_shape(self) -> BarShape:
        """Return its shape."""
        return self._bar_shape

    def traits_motion(self) -> TraitsMotion | None:
        """Return how its stars move, if they do."""
        return self._traits_motion

    def reach(self, params: ParamValues) -> float:
        return max(
            self._bar_shape.reach(params),
            self._bar_shape.axis_ratios(params)[1])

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
        return round_ / float(np.hypot(
            s, z / self._bar_shape.axis_ratios(params)[1]))

    def flux(self, params: ParamValues, state: ComponentState | None) -> float:
        # That of its profile, within its outline
        return self._profile.flux(params) * self._bar_shape.area(params)

    def followed_terms(
            self, params: ParamValues, kpc_per_arcsec: float
    ) -> list[tuple[SpheroidShape, SpheroidProfile, ParamValues]]:
        # Its mean around the axis: at each azimuth, where the radius of
        # its outline is g R, m^2 = g^2 (R^2 + z^2 / (q g)^2), a
        # flattened spheroid of the axis ratio q g and of its profile, g
        # times smaller
        shape, terms = ShapeFlattened(), []
        _, q = self._bar_shape.axis_ratios(params)
        for g, share in outline_means(self._bar_shape, params):
            seen = dict(params) | dict(q=q * g) | {
                name: np.asarray(params[name]) * share
                for name in self._profile.amplitudes()}
            terms += self._profile.mass_terms(
                seen, shape, kpc_per_arcsec / g)
        return terms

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


class LineBar(SelfAbsorbingRole, Bar):
    """
    A bar that emits lines, and can absorb them (e.g. of its gas; the
    coefficients of its self-absorption are traits of the radius and the
    azimuth of its dispersion traits). It moves as its traits give, as a
    spectral axis and its self-absorption need; still, images see it.

    See Bar and SelfAbsorbingRole.
    """

    @staticmethod
    def type() -> str:
        return 'line_bar'

    @staticmethod
    def type_title() -> str:
        return 'Bar of lines'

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
        check_options(LineBar.__init__, locals())
        self.check_absorption(
            self_absorption is not None, vptraits is not None)
        super().__init__(
            profile=profile, rmax=rmax, light=self.make_light(lines, unit),
            shape=shape, vptraits=vptraits, dptraits=dptraits,
            vhtraits=vhtraits, rnodes=rnodes, rstep=rstep, interp=interp,
            opacity=self_absorption, name=name)


class ContinuumBar(ContinuumRole, Bar):
    """
    A bar that emits a continuum (its stars, seen in a band). Still, or
    moving as its traits give.

    See Bar and ContinuumRole.
    """

    @staticmethod
    def type() -> str:
        return 'continuum_bar'

    @staticmethod
    def type_title() -> str:
        return 'Bar of continuum'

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
        check_options(ContinuumBar.__init__, locals())
        super().__init__(
            profile=profile, rmax=rmax, light=self.make_light(bands, unit),
            shape=shape, vptraits=vptraits, dptraits=dptraits,
            vhtraits=vhtraits, rnodes=rnodes, rstep=rstep, interp=interp,
            name=name)


class DustBar(DustRole, Bar):
    """
    A bar of dust: its profile is that of the optical depth at V, which
    dims the light behind it and within it.

    See Bar and DustRole.
    """

    @staticmethod
    def type() -> str:
        return 'dust_bar'

    @staticmethod
    def type_title() -> str:
        return 'Bar of dust'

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
        check_options(DustBar.__init__, locals())
        super().__init__(
            profile=profile, rmax=rmax, shape=shape, rnodes=rnodes,
            interp=interp, opacity=self.make_opacity(law), name=name)


# The parameters of a bar that are groups of its buffer as they are, by
# the names that the native BarArgs has for them
_NATIVE_PARAMS = dict(
    xpos='xpos', ypos='ypos', vsys='vsys', width='p', height='q',
    pattern='omega')


class BarPlan(ProfiledPlan):
    """
    The evaluation of a Bar on a driver and dtype (see ProfiledPlan).
    turn is the turn of its galaxy, if that is seen from another side.
    """

    NATIVE = 'Bar'

    def __init__(
            self, bar: Bar, driver: Driver, nlines: int, dtype: np.dtype,
            motion: ComponentMotion | None = None,
            opacity_rows: Sequence[int] | None = None,
            turn: Turn | None = None
    ):
        placement = dict.fromkeys(_NATIVE_PARAMS, 1) \
            | dict(frame=9, corners=1, reach=1)
        super().__init__(
            bar, driver, dtype, placement, nlines, motion, opacity_rows)
        self._bar = bar
        self._turn = turn

    def peaks(self, params: ParamValues, grid: NativeGrid) -> Sequence[Peak]:
        # Its centre: of its density, or of its projection, whose short
        # axis is that of an oval of its width and height
        profile = self._bar.profile()
        if grid['spat_step'][2]:
            width = profile.core(params, min(params['p'], params['q']), None)
        else:
            width = profile.core(params, short_axis(
                bar_frame(self._seen(params)), params), 90.0)
        return [Peak(
            params['xpos'], params['ypos'], 0.0, width, compact=True)]

    def _seen(self, params: ParamValues) -> ParamValues:
        """
        Return the values of its parameters with those of its plane as
        its galaxy is seen (see Turn).
        """
        return params if self._turn is None else self._turn.axis(params)

    def _write_placement(self, params: ParamValues) -> ParamValues:
        host = self._buffer.host
        shape = self._bar.bar_shape()
        for group, name in _NATIVE_PARAMS.items():
            host(group)[:] = params.get(name, 0.0)
        host('frame')[:] = bar_frame(self._seen(params)).ravel()
        host('corners')[:] = shape.corners(params)
        host('reach')[:] = shape.reach(params)
        return params

    def _takes_projection(
            self, params: ParamValues, projected: bool) -> bool:
        # The light of a box is added up along the line of sight
        return projected and self._bar.bar_shape().corners(params) == 2

    def _terms(self, params: ParamValues, projection: bool) -> np.ndarray:
        # The kernels project the profile seen face-on, as its sphere is
        profile = self._bar.profile()
        if projection:
            return profile.projected_terms(params, 1.0, 0.0)
        return profile.terms(params, params['q'])


def bar_frame(params: ParamValues) -> np.ndarray:
    """
    Return the turn of the sky to the frame of a bar at the values of
    its parameters, whose rows are its axes on the sky
    (see plane_frame): x along it, y across it, and z the axis of its
    plane.
    """
    # A turned galaxy has the azimuth of its new line of nodes
    # (see Turn.axis)
    a = np.radians(params['azim'] - params.get('theta0', 0.0))
    along = np.array([
        [np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0],
        [0, 0, 1]])
    return along @ plane_frame(params['posa'], params['incl'])


def short_axis(frame: np.ndarray, params: ParamValues) -> float:
    """
    Return the short semi-axis on the sky of an ellipsoid of the
    semi-axes 1, p and q, in the frame whose rows are its axes on the
    sky.
    """
    axes = np.array([1.0, params['p'], params['q']])
    # The outline of its projection is that of the points (a_i f_i . u),
    # f_i the parts of its axes on the plane of the sky
    projected = frame[:, :2] * axes[:, None]
    return float(np.linalg.svd(projected, compute_uv=False)[-1])
