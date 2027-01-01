"""
The components of a light profile (ProfiledComponent): the light of a
profile (see LightProfile) laid out in a shape, and how its stars move,
if they do (see ComponentMotion): the base of spheroids and bars.
"""

import abc
import functools
import math
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Protocol, TypeAlias

import numpy as np
import scipy.optimize

from gbkfit.config import InputError
from gbkfit.driver import Driver
from gbkfit.grid import Length
from gbkfit.math.interpolation import Interp
from gbkfit.params import ParamDesc, ParamValues, pdescs_with_units
from .._capabilities import Need
from ..geometries import Turn
from ..linearity import Additive, Orbits
from ..mass.base import (
    ComponentDensity, FollowedDensity, SpheroidDensity)
from ._cuts import MAX_CUT, enough_extent
from ._line_opacity import coefficient_amplitude, line_opacity_traits
from ._motion import ComponentMotion, TraitsMotion
from ._native import NativeComponentPlan, light_setup
from ._nodal import NodalTraits
from ._profiled_plan import ProfiledPlan
from ._profiled_stage import ProfiledStage
from ._units import density_unit, mass_per_unit
from .base import (
    Component, ComponentLinks, ComponentPart, ExtentCut, FrameParams,
    dump_name)
from .light_profiles import LightProfile, light_profile_parser
from .nodes import Nodes
from .plan import SceneTarget
from .roles import Light, Opacity, light_pdescs, role_options


# The logarithm of the radius of half the light of a component is within
# this of that of its rmax
_HALF_LIGHT_SPAN = 20.0

# The largest radius of a component of a light profile
RMax: TypeAlias = Length


class LightShape(Protocol):
    """
    The shape that a component lays its light profile out in, of
    parameters of its own (see mass.shapes.SpheroidShape and BarShape).
    """

    def pdescs(self) -> dict[str, ParamDesc]:
        """Return its parameters, by name."""
        ...


class ProfiledComponent[S: LightShape](Component, abc.ABC):
    """
    A component whose light is a light profile (see LightProfile) laid
    out in a shape, within the sphere of radius rmax around its centre:
    the base of the spheroids (see Spheroid) and the bars (see Bar). Its
    stars move as its type says, or not at all (see ComponentMotion).

    On a grid without a depth axis (e.g. the line of sight flat), it is
    its projection on the sky, to any radius; its motion needs one. On a
    grid with a depth axis (where dust can dim it, or for its motion),
    it is evaluated at every voxel, within the sphere of radius rmax
    around its centre: each term of the profile (see LightProfile) as
    far as the largest body of its shape in the sphere; a warning says
    when that cuts more than 1% of its light. The voxels (or pixels)
    near its centre hold the mean of its density over them (where it can
    be infinite, e.g. a Sersic profile of n > 1), the others the density
    at their centre. (A thin bar is a layer in its plane, on any grid:
    see ThinBar.)
    """

    # What messages call it (e.g. 'spheroid')
    noun: ClassVar[str]

    config_titles = dict(
        profile='Profile',
        shape='Shape',
        rmax='Largest radius',
        rnodes='Nodes',
        interp='Interpolation')
    config_start = dict(profile=dict(type='sersic'), rmax=10)

    shape_parts = (
        ComponentPart('profile'), ComponentPart('shape'),
        ComponentPart('light'))

    def dump(self) -> dict[str, Any]:
        info = dict(type=self.type()) | dump_name(self) | dict(
            profile=light_profile_parser.dump(self._profile),
            rmax=self._rmax)
        info.update(self._shape_options())
        if self._motion is not None:
            info.update(self._motion.options())
        if self._rnodes is not None:
            info.update(rnodes=self._rnodes.dump())
        if self._takes_nodes:
            info.update(interp=self._interp)
        info.update(role_options(self.light(), self.opacity()))
        return info

    @abc.abstractmethod
    def _shape_options(self) -> dict[str, Any]:
        """Return its shape, if it has one, for its configuration."""

    def __init__(
            self,
            *,
            profile: LightProfile,
            rmax: RMax,
            shape: S | None,
            geometry: Mapping[str, ParamDesc],
            motion: ComponentMotion | None,
            light: Light | None,
            opacity: Opacity | None,
            rnodes: Nodes | None,
            interp: Interp,
            name: str | None
    ):
        """
        geometry has the parameters that place it, by name: its centre
        (xpos, ypos), and those its type has of its orientation (posa,
        incl) and its systemic velocity (vsys, with a motion), and any
        of its own. motion is how its stars move, if they do, of its
        rmax and its nodes, which the constructor of the subclass makes,
        once it has checked the options; opacity its dust or its line
        opacity, if any.
        """
        takes_nodes = profile.takes_nodes() \
            or (motion is not None and motion.takes_nodes())
        if not takes_nodes and (rnodes is not None or interp != 'linear'):
            raise InputError(
                f"this is of the nodes of the parts of a {self.noun} "
                f"given at nodes (a nodewise profile, or its traits): it "
                f"has none", ['interp' if rnodes is None else 'rnodes'])
        radii = np.asarray(
            (Nodes((0.0, float(rmax))) if rnodes is None else rnodes)
            .radii(), dtype=float)
        if radii[-1] < rmax:
            raise InputError(
                f"the nodes of a {self.noun} go to its rmax ({rmax}) at "
                f"least, where its light is; they go to {radii[-1]:g}",
                ['rnodes'])
        super().__init__(name=name, light=light, opacity=opacity)
        profile = profile.on_nodes(radii, interp)
        self._rnodes = rnodes
        self._interp = interp
        self._takes_nodes = takes_nodes
        self._profile = profile
        self._rmax = float(rmax)
        self._shape = shape
        self._motion = motion
        # The amplitudes of the profile in the unit of its light, or of
        # the optical depth of its dust
        amplitudes = pdescs_with_units(
            profile.pdescs(
                'surface brightness' if light is not None
                else 'optical depth (V)'),
            dict.fromkeys(profile.amplitudes(), density_unit(light)))
        others = dict(geometry) | amplitudes | self.shape_pdescs()
        motion_pdescs = motion.pdescs() if motion is not None else {}
        if clashes := sorted(set(motion_pdescs) & set(others)):
            raise ValueError(
                f"the parameters of the motion of a {self.noun} have the "
                f"names of others of it: {', '.join(clashes)}")
        own = others | motion_pdescs
        self._geometry_pdescs = dict(geometry)
        self._pdescs = own | light_pdescs(own, light)
        # Its line opacity, if any: the coefficient traits of each line,
        # on the nodes of the traits of its motion (it emits lines, so
        # it moves)
        coefficients, prefixes, lines, places = line_opacity_traits(
            opacity, light)
        self._opacity_traits = None
        self._opacity_lines = lines
        if coefficients and isinstance(motion, TraitsMotion):
            self._opacity_traits = motion.other_traits(
                'opt', coefficients, prefixes, coefficient_amplitude(light),
                places)
            self._pdescs = self._pdescs | self._opacity_traits.pdescs()

    def profile(self) -> LightProfile:
        """Return its light profile."""
        return self._profile

    def shape(self) -> S | None:
        """Return its shape; none for a profile with its axis ratios."""
        return self._shape

    def shape_pdescs(self) -> dict[str, ParamDesc]:
        """Return the parameters of its shape, by name, if any."""
        return {} if self._shape is None else self._shape.pdescs()

    def motion(self) -> ComponentMotion | None:
        """Return how its stars move (its kinematics), if they do."""
        return self._motion

    def opacity_traits(self) -> NodalTraits | None:
        """
        Return the coefficient traits of its line opacity, on its nodes
        (kind 'opt', see LineOpacity), if it has line opacity.
        """
        return self._opacity_traits

    def opacity_lines(self) -> tuple[int, ...]:
        """
        Return the line of each trait of its line opacity
        (see opacity_traits): its index among the lines of its light.
        """
        return self._opacity_lines

    def rmax(self) -> float:
        """Return the radius (arcsec) beyond which it has no light."""
        return self._rmax

    @abc.abstractmethod
    def reach(self, params: ParamValues) -> float:
        """
        Return how far its shape reaches from its centre along any
        direction, over its radius in its profile, at the values of its
        parameters: its profile ends at the radius rmax / reach (at
        rmax, if reach is less than 1) in the sphere of radius rmax.
        """

    def light_params(self) -> tuple[str, ...]:
        """
        Return the names of its parameters that its density reads: those
        of its profile and its shape.
        """
        return (*self._profile.pdescs(), *self.shape_pdescs())

    @abc.abstractmethod
    def mass_density(
            self,
            params: ParamValues,
            kpc_per_arcsec: float,
            mass_per_unit_: float | None
    ) -> ComponentDensity:
        """
        Return its density that the mass of its galaxy follows, of the
        kind of its followed_density, at the values of its parameters,
        in a galaxy of the given length of an arcsec (kpc), of the given
        mass surface density of one unit of its light, if that has a
        unit.
        """

    def gives_flux(self) -> bool:
        return self.light() is not None

    def linear_params(self) -> dict[str, Additive | Orbits | str]:
        # The amplitudes of the terms of its profile; its motion can
        # take its light, e.g. the density of the Jeans equations; and
        # the weights of the orbits of its stars, if they move on orbits
        # whose weights are solved
        reason = self._profile.amplitudes_nonlinear()
        if (opacity := self.opacity()) is not None:
            reason = opacity.nonlinear()
        elif self._motion is not None and self._motion.takes_light():
            reason = f"its {self._motion.kind()} kinematics take its light"
        params: dict[str, Additive | Orbits | str] = dict.fromkeys(
            self._profile.amplitudes(), reason or Additive())
        if self._motion is not None \
                and (weights := self._motion.orbit_weights()) is not None:
            params[weights] = Orbits()
        return params

    def needs_depth(self, spectral: bool) -> bool:
        # An image is its projection. On a spectral axis, its velocities
        # change along the line of sight
        return spectral

    def light_takes_state(self) -> bool:
        # Its state is the motion of its stars, which does not shape
        # their light
        return False

    def moves(self) -> bool:
        return self._motion is not None

    def frame_params(self) -> FrameParams:
        names = [
            name if name in self._geometry_pdescs else None
            for name in ('vsys', 'posa', 'incl')]
        return FrameParams('xpos', 'ypos', *names)

    def needs(
            self, links: ComponentLinks = ComponentLinks()
    ) -> tuple[Need, ...]:
        if self._motion is None:
            return ()
        return self._motion.needs(
            f"the {self._motion.kind()} kinematics of "
            f"{self.mention(self.noun)}")

    def moved_by_mass(self) -> bool:
        # What its motion needs is the mass and what comes with it
        return bool(self.needs())

    def pdescs(self) -> dict[str, ParamDesc]:
        return self._pdescs

    def param_owners(self) -> dict[str, tuple[str | int, ...]]:
        owners = super().param_owners()
        for option, pdescs in (
                (('profile',), self._profile.pdescs()),
                (('shape',), self.shape_pdescs())):
            owners.update(dict.fromkeys(pdescs, option))
        for made in (self._motion, self._opacity_traits):
            if made is not None:
                owners.update(made.owners())
        return owners

    def bounding_radius(self) -> float:
        """Return its rmax: the radius of its sphere (see Bounded)."""
        return self._rmax

    def extent_cut(self, params: ParamValues) -> ExtentCut | None:
        """
        Return what its rmax, which sets its sphere, cuts of its light
        at the values of its parameters (see Bounded).
        """
        beyond = functools.partial(self._share_beyond, params)
        share = beyond(self._rmax)
        return ExtentCut('rmax', share, enough_extent(beyond, self._rmax)) \
            if share > MAX_CUT else None

    def _share_beyond(self, params: ParamValues, rmax: float) -> float:
        """
        Return the share of its light that a sphere of the radius rmax
        cuts, at the values of its parameters.
        """
        return self._profile.cut(params, self.reach(params), rmax)

    def light_depth(self, params: ParamValues) -> float | None:
        """
        Return how deep its light is along the line of sight
        (see Bounded), at the radius of its profile that holds half of
        it (infinite without light); None of a layer.
        """
        if not self._profile.flux(params) > 0:
            return math.inf

        def beyond(log_r: float) -> float:
            return self._profile.cut(params, 1.0, np.exp(log_r)) - 0.5
        middle = np.log(self._rmax)
        r = np.exp(scipy.optimize.brentq(
            beyond, middle - _HALF_LIGHT_SPAN, middle + _HALF_LIGHT_SPAN))
        return self._depth_at(params, float(r))

    @abc.abstractmethod
    def _depth_at(self, params: ParamValues, r: float) -> float | None:
        """
        Return its surface density on a line of sight over its largest
        density there, at the point of its profile of the radius r; None
        of a layer, whose light is in one voxel of each line of sight.
        """

    def followed_density(self) -> FollowedDensity:
        """
        Return what the mass can follow of its density (see Followable):
        that of spheroids, which have a height, by default.
        """
        return FollowedDensity(SpheroidDensity, thick=True)

    def sky_gap(self) -> str | None:
        """
        Return why a mass that follows it cannot be laid out on the sky
        (see Followable), if it cannot; it can by default.
        """
        return None

    def plan_stage(
            self,
            driver: Driver,
            sky_origin: tuple[float, float] | None,
            links: ComponentLinks,
            label: str
    ) -> ProfiledStage | None:
        # It has a part when the mass follows it, or for its kinematics
        # in the gravity
        if not links.followed and not self.needs(links):
            return None
        return self._stage(mass_per_unit(self.light()))

    def _stage(self, mass_per_unit_: float | None) -> ProfiledStage:
        """
        Return its part in the stage of its galaxy, of the given mass
        surface density of one unit of its light, if that has a unit.
        """
        return ProfiledStage(self, mass_per_unit_)

    def plan(
            self,
            target: SceneTarget,
            emits: bool,
            opacity_ratios: np.ndarray | None,
            redshift: float,
            turn: Turn | None = None
    ) -> NativeComponentPlan:
        setup = light_setup(
            self.light(), target, emits, redshift, self.opacity_lines())
        # Only the lines of a cube see its motion
        motion = self.motion() if setup.nlines else None
        return NativeComponentPlan(
            target.driver,
            self._plan(
                target.driver, target.dtype, setup.nlines, motion,
                setup.opacity_rows, turn),
            setup, opacity_ratios)

    @abc.abstractmethod
    def _plan(
            self,
            driver: Driver,
            dtype: np.dtype,
            nlines: int,
            motion: ComponentMotion | None,
            opacity_rows: Sequence[int] | None,
            turn: Turn | None
    ) -> ProfiledPlan:
        """
        Plan its evaluation (see ProfiledPlan) on a driver and dtype:
        with nlines lines, of the motion of its stars, if they need it,
        the row of the line of each trait of its line opacity among
        them, and the turn of its galaxy, if that is seen from another
        side.
        """
