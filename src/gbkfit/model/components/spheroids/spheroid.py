"""
The spheroid components: the light of a spheroid of stars (e.g. a bulge,
or an elliptical galaxy), a light profile (LightProfile) laid out in a
shape, whose type says how its stars move: as traits give, or not at all
(TraitSpheroid), by the Jeans equations in the gravity of its galaxy
(JeansSpheroid), or as a superposition of orbits in it (OrbitSpheroid).

References
----------
Cappellari M., 2008, MNRAS 390, 71
Cappellari M., 2026, MNRAS 549, stag420
Schwarzschild M., 1979, ApJ 232, 236
"""

import abc
from collections.abc import Callable, Sequence
from typing import Annotated, Any, Literal, TypeAlias

from annotated_types import Gt, Lt
from pydantic import PositiveInt

import astropy.units
import numpy as np
import numpy.typing as npt

from gbkfit.config import (
    Choices, FinitePositive, InputError, Seed, check_options)
from gbkfit.driver import DeviceArray, Driver
from gbkfit.grid import Length
from gbkfit.math.interpolation import Interp
from gbkfit.params import ParamDesc, ParamValues, pdescs_with_units
from ..._capabilities import Need
from ...geometries import Turn, geometry_pdesc
from ...linearity import Additive, Orbits
from ...mass.base import FollowedDensity, SpheroidDensity
from ...mass.shapes import ShapeSphere, SpheroidShape, spheroid_shape_parser
from .. import traits
from .._line_opacity import (
    LineOpacity, coefficient_amplitude, line_opacity_traits)
from .._native import BufferedPlan, NativeComponentPlan, light_setup
from .._nodal import (
    NodalTraits, TraitTable, evaluate_native_traits, native_traits)
from .._units import density_unit, mass_per_unit
from ..base import (
    Component, ComponentLinks, ComponentPart, FrameParams, dump_name)
from ..component_traits import kinematic_traits
from ..extinction import ExtinctionLaw
from ..lines import Band, Line
from ..nodes import Nodes, RNodes, as_nodes
from ..peaks import Peak
from ..plan import PIXEL_CENTRE, NativeGrid, PixelPoint, SceneTarget
from ..roles import (
    ContinuumRole, DustRole, Light, LineRole, Opacity, SelfAbsorbingRole,
    light_pdescs, role_options)
from ..stage import ComponentState
from ._anisotropy import (
    AnisotropyFormula, JeansAnisotropy, jeans_anisotropy_parser)
from ._jeans_cyl import CylindricalJeans
from ._jeans_sph import SphericalJeans
from ._light import SpheroidLight
from ._motion import SPHEROID_TRAITS, SpheroidMotion, TraitsMotion
from ._profiles import (
    JeansSpheroidProfiles, SpheroidProfiles, TraitSpheroidProfiles,
    spheroid_families)
from ._schwarzschild import SchwarzschildMotion
from ._stage import SpheroidStage
from .light_profiles import LightProfile, light_profile_parser


__all__ = [
    'JEANS_ALIGNMENTS',
    'AnisotropyFormula',
    'ContinuumJeansSpheroid',
    'ContinuumOrbitSpheroid',
    'ContinuumSpheroid',
    'DustSpheroid',
    'JeansAnisotropy',
    'JeansSpheroid',
    'LineJeansSpheroid',
    'LineSpheroid',
    'OrbitSpheroid',
    'Spheroid',
    'TraitSpheroid',
    'jeans_anisotropy_parser'
]


# The largest radius of a spheroid
RMax: TypeAlias = Length


# The geometric parameters of a spheroid: its centre, the orientation of
# its axis unless it is a sphere without kinematics, and with
# kinematics, its systemic velocity
GEOMETRY_PDESCS = {
    name: geometry_pdesc(name)
    for name in ('xpos', 'ypos', 'posa', 'incl', 'vsys')}


class Spheroid(Component, abc.ABC):
    """
    A spheroid of stars (e.g. a bulge, or an elliptical galaxy): a light
    profile laid out in a shape, whose stars move as its type says
    (see TraitSpheroid, JeansSpheroid and OrbitSpheroid). It is the
    density of its light profile, laid out in its shape (unless the
    profile has its own axis ratios, see LightMGE), and the motion of
    its stars, if they move (its kinematics, see SpheroidMotion; with a
    systemic velocity vsys). Its axis is the spin axis of a disk of its
    posa and incl; a sphere without kinematics has none (no posa or
    incl). Its light is a continuum (its stars: seen in images, and with
    kinematics, by the tracer losvd, the velocities of the stars), or
    with kinematics, emission lines (e.g. a halo of gas, or planetary
    nebulae of the stars of the Jeans equations; not of stars on orbits,
    which are recorded for the tracer losvd only).

    The stars of a spheroid of traits or of the Jeans equations move, at
    each point, with a Gaussian distribution of velocities, of a mean
    and a dispersion on the line of sight: the systemic velocity vsys
    and a rotation around its axis, and a velocity ellipsoid, aligned
    with spheres (of traits, see TraitSpheroid; of the Jeans equations,
    see JeansSpheroid) or with cylinders (of the Jeans equations), its
    radial, tangential and vertical dispersions those of the cylinder at
    the midplane. The mean and the dispersion of the velocities of a
    line of sight (or of a bin) are then those of its stars, but not the
    shape of their distribution, which a Gaussian at each point does not
    give: its h3, h4 and the sigma of a Gauss-Hermite series fitted to
    it (e.g. by pPXF) are not those of the stars (a sigma 5% low, in a
    test of an isotropic Hernquist sphere). Fit their mean and
    dispersion: observations of moments of the method 'moments', with
    the data of pPXF converted
    (see gbkfit.moments.gauss_hermite_moments). The orbits of an
    OrbitSpheroid give the shape of the distribution as well
    (see SchwarzschildMotion).

    On a grid without a depth axis (e.g. the line of sight flat), it is
    its projection on the sky, exactly, to any radius; its kinematics
    need one. On a grid with a depth axis (where dust can dim it, or for
    its kinematics), it is evaluated at every voxel, within the sphere
    of radius rmax around its centre: each term of the profile
    (see LightProfile) up to its spheroidal radius m = rmax / max(1, q),
    the largest spheroid of its axis ratio q in the sphere; a warning
    says when that cuts more than 1% of its light. The voxels (or
    pixels) near its centre hold the mean of its density over them
    (where it can be infinite, e.g. a Sersic profile of n > 1), the
    others the density at their centre.

    The options that every spheroid takes:

    Parameters
    ----------
    profile : LightProfile
        Its light profile (of the optical depth of a spheroid of dust).
    rmax : float
        How far it is drawn on a grid with a depth axis: the radius
        (arcsec) of the sphere around its centre that holds its light
        there, which sets the depth axis (see Bounded).
    shape : SpheroidShape, optional
        Its shape (see mass.shapes): a sphere (the default), or
        flattened of the axis ratio q (a parameter), with the face-on
        projection of the sphere; none for a profile with its own axis
        ratios.
    rnodes : Nodes or Sequence of float, optional
        The radii of its nodes (arcsec), from 0 to rmax at least; by
        default 0 and rmax. They are radii on its midplane, where the
        distance from the axis and the spheroidal radius are one: each
        of its parts given at nodes takes them along its own radius, a
        profile given at nodes (see LightNodewise) along the spheroidal
        radius m (its shells), and its traits along the distance from
        the axis R (cylinders; see TraitSpheroid).
    interp : str, optional
        How the values at its nodes are interpolated between them:
        'linear', 'akima' or 'pchip'.
    name : str, optional
        Its name (see Component).

    Raises
    ------
    ValueError
        If rmax is not a finite number greater than zero, the light is
        not in bands, the profile has its own axis ratios and a shape is
        given, the nodes are not valid or not from 0 to rmax at least,
        or nodes are given and none of its parts are given at nodes.
    """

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
        if self._profile.takes_shape():
            info.update(shape=spheroid_shape_parser.dump(self._shape))
        info.update(self._motion_options())
        if self._rnodes is not None:
            info.update(rnodes=self._rnodes.dump())
        if self._takes_nodes:
            info.update(interp=self._interp)
        info.update(role_options(self.light(), self.opacity()))
        return info

    def _motion_options(self) -> dict[str, Any]:
        """
        Return the options of how its stars move, those of its type, for
        its configuration (see dump); none by default.
        """
        return {}

    def __init__(
            self,
            *,
            profile: LightProfile,
            rmax: RMax,
            light: Light | None,
            shape: SpheroidShape | None,
            motion: SpheroidMotion | None,
            name: str | None,
            opacity: Opacity | None = None,
            rnodes: Nodes | None = None,
            interp: Interp = 'linear'
    ):
        """
        motion is how its stars move, if they do, of its rmax: that of
        its type, which the constructor of the subclass makes, once it
        has checked the options (rmax among them; with its nodes, for
        its traits); opacity its dust or its line opacity, if any
        (see TraitSpheroid).
        """
        if not profile.takes_shape() and shape is not None:
            raise InputError(
                f"the light profile '{profile.type()}' has the axis ratios "
                f"of its terms: it takes no shape", ['shape'])
        takes_nodes = profile.takes_nodes() \
            or (motion is not None and motion.takes_nodes())
        if not takes_nodes and (rnodes is not None or interp != 'linear'):
            raise InputError(
                "this is of the nodes of the parts of a spheroid given at "
                "nodes (a nodewise profile, or its traits): it has none",
                ['interp' if rnodes is None else 'rnodes'])
        radii = np.asarray(
            (Nodes((0.0, float(rmax))) if rnodes is None else rnodes)
            .radii(), dtype=float)
        if radii[-1] < rmax:
            raise InputError(
                f"the nodes of a spheroid go to its rmax ({rmax}) at least, "
                f"where its light is; they go to {radii[-1]:g}", ['rnodes'])
        super().__init__(name=name, light=light, opacity=opacity)
        if shape is None and profile.takes_shape():
            shape = ShapeSphere()
        profile = profile.on_nodes(radii, interp)
        self._rnodes = rnodes
        self._interp = interp
        self._takes_nodes = takes_nodes
        self._profile = profile
        self._rmax = float(rmax)
        self._shape = shape
        self._motion = motion
        axis = motion is not None \
            or not (shape is not None and shape.spherical())
        self._geometry_pdescs = {
            name: pdesc for name, pdesc in GEOMETRY_PDESCS.items()
            if name in ('xpos', 'ypos')
            or (name in ('posa', 'incl') and axis)
            or (name == 'vsys' and motion is not None)}
        # The amplitudes of the profile in the unit of its light, or of
        # the optical depth of its dust
        amplitudes = pdescs_with_units(
            profile.pdescs(
                'surface brightness' if light is not None
                else 'optical depth (V)'),
            dict.fromkeys(profile.amplitudes(), density_unit(light)))
        others = self._geometry_pdescs | amplitudes \
            | (shape.pdescs() if shape is not None else {})
        motion_pdescs = motion.pdescs() if motion is not None else {}
        if clashes := sorted(set(motion_pdescs) & set(others)):
            raise ValueError(
                f"the parameters of the motion of a spheroid have the names "
                f"of others of it: {', '.join(clashes)}")
        own = others | motion_pdescs
        self._pdescs = own | light_pdescs(own, light)

    def profile(self) -> LightProfile:
        """Return its light profile."""
        return self._profile

    def shape(self) -> SpheroidShape | None:
        """Return its shape; none for a profile with its axis ratios."""
        return self._shape

    def motion(self) -> SpheroidMotion | None:
        """Return how its stars move (its kinematics), if they do."""
        return self._motion

    def opacity_traits(self) -> NodalTraits | None:
        """
        Return the coefficient traits of its line opacity, on its nodes
        (kind 'opt', see LineOpacity), if it has line opacity; none by
        default.
        """
        return None

    def opacity_lines(self) -> tuple[int, ...]:
        """
        Return the line of each trait of its line opacity
        (see opacity_traits): its index among the lines of its light.
        """
        return ()

    def rmax(self) -> float:
        """Return the radius (arcsec) beyond which it has no light."""
        return self._rmax

    def axis_ratio(self, params: ParamValues) -> float:
        """
        Return the axis ratio of its shape at the values of its
        parameters (1 for a sphere, or a profile with its own axis
        ratios).
        """
        shape = self._shape
        return params['q'] if shape is not None and not shape.spherical() \
            else 1.0

    def light_params(self) -> tuple[str, ...]:
        """
        Return the names of its parameters that the terms of its light
        read (see light_density): those of its profile and its shape.
        """
        shape = {} if self._shape is None else self._shape.pdescs()
        return (*self._profile.pdescs(), *shape)

    def light_density(self, params: ParamValues) -> SpheroidLight:
        """
        Return its light at the values of its parameters, as its motion
        takes it (see SpheroidLight): that of its profile, laid out in
        its shape.
        """
        return self._profile.light(params, self.axis_ratio(params))

    def surface_density(
            self, params: ParamValues, x: np.ndarray, y: np.ndarray
    ) -> np.ndarray:
        """
        Return its surface density (its projection on the sky, in the
        unit of its light, itself per area of the sky) at the values of
        its parameters, at the points (x, y) of the sky from its centre
        (arcsec, as xpos and ypos): that of its profile
        (see LightProfile.projected_density), as its images have it.
        """
        p = np.radians(params.get('posa', 0.0))
        major = -x * np.sin(p) + y * np.cos(p)
        minor = -x * np.cos(p) - y * np.sin(p)
        return self._profile.projected_density(
            params, self.axis_ratio(params), params.get('incl', 0.0),
            major, minor)

    def gives_flux(self) -> bool:
        return self.light() is not None

    def flux(self, params: ParamValues, state: ComponentState | None) -> float:
        # Of its profile to any radius, as its images have it
        return self._profile.flux(params)

    def linear_params(self) -> dict[str, Additive | Orbits | str]:
        # The amplitudes of the terms of its profile; its motion can
        # take its light, e.g. the density of the Jeans equations; and
        # the weights of the orbits of its stars, if they move on orbits
        # whose weights are solved
        reason = self._profile.amplitudes_nonlinear()
        if self._motion is not None and self._motion.takes_light():
            reason = f"its {self._motion.kind()} kinematics take its light"
        params: dict[str, Additive | Orbits | str] = dict.fromkeys(
            self._profile.amplitudes(), reason or Additive())
        if self._motion is not None \
                and (weights := self._motion.orbit_weights()) is not None:
            params[weights] = Orbits()
        return params

    def profile_families(self) -> dict[str, tuple[float, float]]:
        return spheroid_families(self, False)

    def profiles(self, driver: Driver) -> SpheroidProfiles:
        return SpheroidProfiles(self)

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
            f"{self.mention('spheroid')}")

    def moved_by_mass(self) -> bool:
        # What its motion needs is the mass and what comes with it
        return bool(self.needs())

    def pdescs(self) -> dict[str, ParamDesc]:
        return self._pdescs

    def param_owners(self) -> dict[str, tuple[str | int, ...]]:
        # Its profile and its shape; those of its motion are its own
        # (see TraitSpheroid)
        owners = super().param_owners()
        parts = [(('profile',), self._profile.pdescs())]
        if self._shape is not None:
            parts.append((('shape',), self._shape.pdescs()))
        for option, pdescs in parts:
            owners.update(dict.fromkeys(pdescs, option))
        return owners

    def bounding_radius(self) -> float:
        """Return its rmax: the radius of its sphere (see Bounded)."""
        return self._rmax

    def extent_cut(self, params: ParamValues) -> tuple[str, float]:
        """
        Return its rmax, which sets its sphere, and the share of its
        light that it cuts at the values of its parameters
        (see Bounded).
        """
        return 'rmax', self._profile.cut(
            params, self.axis_ratio(params), self._rmax)

    def followed_density(self) -> FollowedDensity:
        """
        Return what the mass can follow of its density (see Followable):
        a spheroid, which has a height.
        """
        return FollowedDensity(SpheroidDensity, thick=True)

    def plan_stage(
            self,
            driver: Driver,
            sky_origin: tuple[float, float] | None,
            links: ComponentLinks,
            label: str
    ) -> SpheroidStage | None:
        # It has a part when the mass follows it, or for its kinematics
        # in the gravity
        if not links.followed and not self.needs(links):
            return None
        return SpheroidStage(self, mass_per_unit(self.light()))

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
            SpheroidPlan(
                self, target.driver, setup.nlines, target.dtype, motion,
                setup.opacity_rows, turn),
            setup, opacity_ratios)


class TraitSpheroid(Spheroid, abc.ABC):
    """
    A spheroid whose stars move as traits give, or do not move (without
    traits; e.g. a bulge seen only by images; see TraitsMotion): the
    base of the spheroids of lines (LineSpheroid), of a continuum
    (ContinuumSpheroid) and of dust (DustSpheroid). Its stars rotate
    around its axis, as velocity traits of the distance from the axis
    give, times height traits (cylinders, as the rotation of a boxy
    bulge), with a velocity ellipsoid aligned with spheres, as
    dispersion traits of the spherical radius give. Its traits take its
    nodes, radii on its midplane. Its stars take neither the mass of
    their galaxy nor its gravity. See Spheroid for the options it
    shares.

    Parameters
    ----------
    profile, rmax, shape, name :
        As those of Spheroid.
    vptraits : VPTrait or Sequence of VPTrait, optional
        The velocity polar traits (parameters 'vpt_*'), around the axis
        ('tan'). A spheroid with vptraits and dptraits moves.
    dptraits : DPTrait or Sequence of DPTrait, optional
        The velocity dispersion polar traits (parameters 'dpt_*'), of
        the spherical radius and the azimuth: isotropic, or each along a
        direction of the sphere ('rad' along the radius, 'tan' along the
        azimuth, 'ver' along the polar angle: the directions of the
        cylinder at the midplane).
    vhtraits : optional
        The velocity height traits, one for each velocity polar trait
        (of the factor one where none are given).
    rnodes, interp :
        As those of Spheroid: its velocity traits take its nodes along
        the distance from the axis, its dispersion traits along the
        spherical radius.
    rstep : float, optional
        The width of the rings its traits are evaluated on, at most half
        the smallest separation of its radii; by default that, or 1 if
        less.

    Raises
    ------
    ValueError
        As Spheroid, or if the traits are not valid
        (see component_traits.KinematicTraits) or a spheroid does not
        take one of them (see SPHEROID_TRAITS), or rstep is given
        without traits.
    """

    shape_name = 'spheroid'
    shape_title = 'Spheroid'

    config_titles = dict(rnodes='Nodes')
    config_start = dict(
        vptraits=dict(type='uniform', direction='tan'),
        dptraits=dict(type='uniform'))

    shape_parts = (
        ComponentPart('profile'), ComponentPart('shape'),
        ComponentPart('vptraits', 'vhtraits'), ComponentPart('dptraits'),
        ComponentPart('light'), ComponentPart('opacity'))

    @classmethod
    def trait_table(cls) -> TraitTable:
        return SPHEROID_TRAITS

    def __init__(
            self,
            *,
            profile: LightProfile,
            rmax: RMax,
            light: Light | None = None,
            shape: SpheroidShape | None,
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
        # which passes those of its type by name: the others are those
        # of other spheroids, e.g. the kinematics of one that emits
        kinematics = kinematic_traits(vptraits, dptraits, vhtraits, None)
        # The nodes in the form they were given in, for its
        # configuration
        nodes = None if rnodes is None else as_nodes(rnodes)
        motion = None
        if kinematics is not None:
            motion = TraitsMotion(
                kinematics, float(rmax), nodes, rstep, interp)
        elif rstep is not None:
            raise InputError(
                "this is the step of the traits of a spheroid: give it "
                "vptraits and dptraits", ['rstep'])
        super().__init__(
            profile=profile, rmax=rmax, light=light, shape=shape,
            motion=motion, name=name, opacity=opacity, rnodes=nodes,
            interp=interp)
        self._kinematics = kinematics
        self._traits_motion = motion
        self._rstep = rstep
        # Its line opacity, if any: the coefficient traits of each line,
        # on the nodes of its traits (it emits lines, so it moves)
        opacity_traits, prefixes, lines, places = line_opacity_traits(
            opacity, light)
        self._opacity_traits = None
        self._opacity_lines = lines
        if opacity_traits:
            self._opacity_traits = motion.other_traits(
                'opt', opacity_traits, prefixes,
                coefficient_amplitude(light), places)
            self._pdescs = self._pdescs | self._opacity_traits.pdescs()

    def opacity_traits(self) -> NodalTraits | None:
        return self._opacity_traits

    def opacity_lines(self) -> tuple[int, ...]:
        return self._opacity_lines

    def _motion_options(self) -> dict[str, Any]:
        if self._kinematics is None:
            return {}
        info = self._kinematics.dump()
        if self._rstep is not None:
            info.update(rstep=self._rstep)
        return info

    def param_owners(self) -> dict[str, tuple[str | int, ...]]:
        # Those of its traits, as those of a disk
        owners = super().param_owners()
        if self._traits_motion is not None:
            owners.update(self._traits_motion.trait_owners())
        if self._opacity_traits is not None:
            owners.update(self._opacity_traits.owners())
        return owners

    def profile_families(self) -> dict[str, tuple[float, float]]:
        return spheroid_families(self, self._moving_traits() is not None)

    def profiles(self, driver: Driver) -> SpheroidProfiles:
        if (motion := self._moving_traits()) is None:
            return super().profiles(driver)
        return TraitSpheroidProfiles(
            self, motion, TraitSpheroidPlan(self, motion, driver, np.float64))

    def _moving_traits(self) -> TraitsMotion | None:
        """
        Return the motion of its traits, if they move it (it has
        velocity or dispersion traits).
        """
        motion = self._traits_motion
        moves = motion is not None \
            and bool(motion.traits('vpt') or motion.traits('dpt'))
        return motion if moves else None


# The alignments of the velocity ellipsoid of a JeansSpheroid
JEANS_ALIGNMENTS = ('spherical', 'cylindrical')
JeansAlignment: TypeAlias = Annotated[
    Literal[JEANS_ALIGNMENTS],
    Choices(spherical='Spheres', cylindrical='Cylinders')]


class JeansSpheroid(Spheroid, abc.ABC):
    """
    A spheroid whose stars are in a steady state in the gravity of its
    galaxy (the base of the Jeans spheroids of lines, LineJeansSpheroid,
    e.g. planetary nebulae, and of a continuum, ContinuumJeansSpheroid),
    by the Jeans equations, of their velocity ellipsoid aligned with
    spheres (see SphericalJeans: JAM 9, Cappellari 2026; of its
    anisotropy, any beta(r, theta), and the parameters gamma and kappa
    of its rotation) or with cylinders (see CylindricalJeans: JAM_cyl,
    Cappellari 2008; of the parameters beta_z, its anisotropy, and
    kappa). See Spheroid for the other options.

    Parameters
    ----------
    profile, rmax, shape, rnodes, interp, name :
        As those of Spheroid.
    alignment : str, optional
        What its velocity ellipsoid is aligned with: 'spherical' (the
        default) or 'cylindrical'.
    anisotropy : JeansAnisotropy, optional
        Its anisotropy beta(r, theta) = 1 - sigma_theta^2 / sigma_r^2,
        of a velocity ellipsoid aligned with spheres
        (see AnisotropyFormula): isotropic (0) by default.

    Raises
    ------
    ValueError
        As Spheroid, or if an anisotropy is given with cylinders, or its
        parameters have the names of others of the spheroid.
    """

    shape_name = 'jeans_spheroid'
    shape_title = 'Jeans spheroid'

    config_titles = dict(alignment='Alignment', anisotropy='Anisotropy')

    shape_parts = Spheroid.shape_parts + (ComponentPart('anisotropy'),)

    def __init__(
            self,
            *,
            profile: LightProfile,
            rmax: RMax,
            light: Light,
            shape: SpheroidShape | None,
            alignment: JeansAlignment,
            anisotropy: JeansAnisotropy | None,
            rnodes: Nodes | RNodes | None,
            interp: Interp,
            name: str | None
    ):
        # The options are checked by the constructor of the subclass
        if alignment == 'spherical':
            motion = SphericalJeans(float(rmax), anisotropy)
        elif anisotropy is not None:
            raise InputError(
                "this is the anisotropy of a velocity ellipsoid aligned "
                "with spheres; on cylinders, it is the parameter beta_z",
                ['anisotropy'])
        else:
            motion = CylindricalJeans(float(rmax))
        super().__init__(
            profile=profile, rmax=rmax, light=light, shape=shape,
            motion=motion, name=name,
            rnodes=None if rnodes is None else as_nodes(rnodes),
            interp=interp)
        self._alignment = alignment
        self._anisotropy = anisotropy

    def _motion_options(self) -> dict[str, Any]:
        info: dict[str, Any] = dict(alignment=self._alignment)
        if self._anisotropy is not None:
            info.update(
                anisotropy=jeans_anisotropy_parser.dump(self._anisotropy))
        return info

    def param_owners(self) -> dict[str, tuple[str | int, ...]]:
        owners = super().param_owners()
        if self._anisotropy is not None:
            owners.update(dict.fromkeys(
                self._anisotropy.pdescs(), ('anisotropy',)))
        return owners

    def profile_families(self) -> dict[str, tuple[float, float]]:
        return spheroid_families(self, True)

    def profiles(self, driver: Driver) -> SpheroidProfiles:
        return JeansSpheroidProfiles(self)


# The number of the orbits of an OrbitSpheroid, how long each is
# integrated (in periods of the circular orbit of its energy), and the
# tolerance of the steps of the integration
Norbits: TypeAlias = PositiveInt
Turns: TypeAlias = FinitePositive
Tolerance: TypeAlias = Annotated[float, Gt(0), Lt(1)]


class OrbitSpheroid(Spheroid, abc.ABC):
    """
    A spheroid whose stars are in a steady state in the gravity of its
    galaxy (the base of ContinuumOrbitSpheroid), as a superposition of
    orbits (Schwarzschild 1979; see SchwarzschildMotion), whose weights
    (the parameter 'weights') an objective solves. See Spheroid for the
    options it shares.

    Parameters
    ----------
    profile, rmax, shape, rnodes, interp, name :
        As those of Spheroid.
    norbits : int, optional
        The number of the orbits (each with its twin).
    turns : float, optional
        How long each orbit is integrated, in periods of the circular
        orbit of its energy.
    seed : int, optional
        The seed of the random numbers of the starts.
    tolerance : float, optional
        The tolerance of the error of each step of the integration of
        the orbits (relative to the length of the position and of the
        velocity). The orbits of a smaller one are more exact, and the
        fit smoother in the parameters of the gravity (the records of
        nearly radial orbits through the centre change with the errors
        of their integration), but slower: 1e-12 takes about twice the
        time of 1e-10.

    Raises
    ------
    ValueError
        As Spheroid, or if norbits is not a positive integer, turns not
        a positive number, seed not a non-negative integer, or tolerance
        not within (0, 1).
    """

    shape_name = 'orbit_spheroid'
    shape_title = 'Orbit spheroid'

    config_titles = dict(
        norbits='Orbits', turns='Turns', seed='Seed', tolerance='Tolerance')

    def __init__(
            self,
            *,
            profile: LightProfile,
            rmax: RMax,
            light: Light,
            shape: SpheroidShape | None,
            norbits: Norbits,
            turns: Turns,
            seed: Seed,
            tolerance: Tolerance,
            rnodes: Nodes | RNodes | None,
            interp: Interp,
            name: str | None
    ):
        # The options are checked by the constructor of the subclass
        motion = SchwarzschildMotion(
            norbits, float(turns), seed, float(tolerance), float(rmax))
        super().__init__(
            profile=profile, rmax=rmax, light=light, shape=shape,
            motion=motion, name=name,
            rnodes=None if rnodes is None else as_nodes(rnodes),
            interp=interp)
        self._orbits = motion

    def _motion_options(self) -> dict[str, Any]:
        orbits = self._orbits
        return dict(
            norbits=orbits.norbits(), turns=orbits.turns(),
            seed=orbits.seed(), tolerance=orbits.tolerance())


class LineSpheroid(SelfAbsorbingRole, TraitSpheroid):
    """
    A spheroid that emits lines, and can absorb them (e.g. a halo of
    gas, of HI; the coefficients of its self-absorption are traits of
    the spherical radius and the azimuth on its nodes, as its dispersion
    traits). It moves as its velocity and dispersion traits give, as a
    spectral axis and its self-absorption need; still, images see it.

    See TraitSpheroid and SelfAbsorbingRole.
    """

    @staticmethod
    def type() -> str:
        return 'line_spheroid'

    @staticmethod
    def type_title() -> str:
        return 'Spheroid of lines'

    def __init__(
            self,
            profile: LightProfile,
            rmax: RMax,
            shape: SpheroidShape | None = None,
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
        check_options(LineSpheroid.__init__, locals())
        self.check_absorption(
            self_absorption is not None, vptraits is not None)
        super().__init__(
            profile=profile, rmax=rmax, light=self.make_light(lines, unit),
            shape=shape, vptraits=vptraits, dptraits=dptraits,
            vhtraits=vhtraits, rnodes=rnodes, rstep=rstep, interp=interp,
            opacity=self_absorption, name=name)


class ContinuumSpheroid(ContinuumRole, TraitSpheroid):
    """
    A spheroid that emits a continuum (e.g. a bulge of stars, seen in a
    band). Still, or moving as its velocity and dispersion traits give.

    See TraitSpheroid and ContinuumRole.
    """

    @staticmethod
    def type() -> str:
        return 'continuum_spheroid'

    @staticmethod
    def type_title() -> str:
        return 'Spheroid of continuum'

    def __init__(
            self,
            profile: LightProfile,
            rmax: RMax,
            shape: SpheroidShape | None = None,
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
        check_options(ContinuumSpheroid.__init__, locals())
        super().__init__(
            profile=profile, rmax=rmax, light=self.make_light(bands, unit),
            shape=shape, vptraits=vptraits, dptraits=dptraits,
            vhtraits=vhtraits, rnodes=rnodes, rstep=rstep, interp=interp,
            name=name)


class DustSpheroid(DustRole, TraitSpheroid):
    """
    A spheroid of dust (e.g. a dusty halo): its profile is that of the
    optical depth at V, which dims the light behind it and within it.

    See TraitSpheroid and DustRole.
    """

    @staticmethod
    def type() -> str:
        return 'dust_spheroid'

    @staticmethod
    def type_title() -> str:
        return 'Spheroid of dust'

    def __init__(
            self,
            profile: LightProfile,
            rmax: RMax,
            shape: SpheroidShape | None = None,
            law: ExtinctionLaw | None = None,
            rnodes: Nodes | RNodes | None = None,
            interp: Interp = 'linear',
            name: str | None = None
    ):
        check_options(DustSpheroid.__init__, locals())
        super().__init__(
            profile=profile, rmax=rmax, shape=shape, rnodes=rnodes,
            interp=interp, opacity=self.make_opacity(law), name=name)


class LineJeansSpheroid(LineRole, JeansSpheroid):
    """
    A spheroid that emits lines and moves in the gravity of its galaxy
    by the Jeans equations (e.g. the planetary nebulae of its stars).

    See JeansSpheroid and LineRole.
    """

    @staticmethod
    def type() -> str:
        return 'line_jeans_spheroid'

    @staticmethod
    def type_title() -> str:
        return 'Jeans spheroid of lines'

    def __init__(
            self,
            profile: LightProfile,
            rmax: RMax,
            shape: SpheroidShape | None = None,
            alignment: JeansAlignment = 'spherical',
            anisotropy: JeansAnisotropy | None = None,
            lines: str | Line | Sequence[str | Line] | None = None,
            unit: str | astropy.units.UnitBase | None = None,
            rnodes: Nodes | RNodes | None = None,
            interp: Interp = 'linear',
            name: str | None = None
    ):
        check_options(LineJeansSpheroid.__init__, locals())
        super().__init__(
            profile=profile, rmax=rmax, light=self.make_light(lines, unit),
            shape=shape, alignment=alignment, anisotropy=anisotropy,
            rnodes=rnodes, interp=interp, name=name)


class ContinuumJeansSpheroid(ContinuumRole, JeansSpheroid):
    """
    A spheroid of stars, seen in a continuum, that move in the gravity
    of its galaxy by the Jeans equations.

    See JeansSpheroid and ContinuumRole.
    """

    @staticmethod
    def type() -> str:
        return 'continuum_jeans_spheroid'

    @staticmethod
    def type_title() -> str:
        return 'Jeans spheroid of continuum'

    def __init__(
            self,
            profile: LightProfile,
            rmax: RMax,
            shape: SpheroidShape | None = None,
            alignment: JeansAlignment = 'spherical',
            anisotropy: JeansAnisotropy | None = None,
            bands: str | Band | Sequence[str | Band] | None = None,
            unit: str | astropy.units.UnitBase | None = None,
            rnodes: Nodes | RNodes | None = None,
            interp: Interp = 'linear',
            name: str | None = None
    ):
        check_options(ContinuumJeansSpheroid.__init__, locals())
        super().__init__(
            profile=profile, rmax=rmax, light=self.make_light(bands, unit),
            shape=shape, alignment=alignment, anisotropy=anisotropy,
            rnodes=rnodes, interp=interp, name=name)


class ContinuumOrbitSpheroid(ContinuumRole, OrbitSpheroid):
    """
    A spheroid of stars, seen in a continuum, on orbits in the gravity
    of its galaxy (Schwarzschild), whose weights a fit solves; its
    orbits are recorded with the velocities of its continuum (the tracer
    losvd).

    See OrbitSpheroid and ContinuumRole.
    """

    @staticmethod
    def type() -> str:
        return 'continuum_orbit_spheroid'

    @staticmethod
    def type_title() -> str:
        return 'Orbit spheroid of continuum'

    def __init__(
            self,
            profile: LightProfile,
            rmax: RMax,
            shape: SpheroidShape | None = None,
            norbits: Norbits = 3000,
            turns: Turns = 100,
            seed: Seed = 0,
            tolerance: Tolerance = 1e-12,
            bands: str | Band | Sequence[str | Band] | None = None,
            unit: str | astropy.units.UnitBase | None = None,
            rnodes: Nodes | RNodes | None = None,
            interp: Interp = 'linear',
            name: str | None = None
    ):
        check_options(ContinuumOrbitSpheroid.__init__, locals())
        super().__init__(
            profile=profile, rmax=rmax, light=self.make_light(bands, unit),
            shape=shape, norbits=norbits, turns=turns, seed=seed,
            tolerance=tolerance, rnodes=rnodes, interp=interp, name=name)


class SpheroidPlan(BufferedPlan):
    """
    The evaluation of a Spheroid on a driver and dtype: its native
    description, and the values of its geometric parameters, of the
    terms of its profile and their function (and table or pieces, if
    any), and of the motion of its stars, if it evaluates it
    (see SpheroidMotion), in one buffer (see BufferedPlan), written at
    each evaluation: those of its density on a grid with a depth axis,
    and those of its projection on a grid without one.
    """

    def __init__(
            self, spheroid: Spheroid, driver: Driver, nlines: int,
            dtype: np.dtype, motion: SpheroidMotion | None = None,
            opacity_rows: Sequence[int] | None = None,
            turn: Turn | None = None
    ):
        """
        nlines is the number of the lines it adds to spectral cubes (0
        without them; see the native GridArgs::lines), which need the
        motion of its stars. opacity_rows is the row of the line of each
        trait of its line opacity, if any, among them (-1 for a line it
        does not evaluate; see LightSetup). turn is the turn of its
        galaxy, if that is seen from another side; a sphere without an
        axis looks the same from there.
        """
        # The groups of the buffer: those of the density, those of the
        # motion, if any, and those of its line opacity, if any
        profile = spheroid.profile()
        opacity = spheroid.opacity_traits()
        density = dict.fromkeys(GEOMETRY_PDESCS, 1) \
            | dict(terms=3 * profile.nterms(), function=2)
        turn = turn if spheroid.frame_params().posa is not None else None
        if turn is not None:
            density |= dict(theta0=1)
        if ntable := profile.ntable():
            density |= dict(table=ntable, table_range=3)
        if npieces := profile.npieces():
            density |= dict(pieces=6 * npieces)
        super().__init__(
            driver, dtype,
            density | (motion.sizes() if motion is not None else {})
            | (opacity.sizes() if opacity is not None else {}),
            nlines, opacity is not None)
        buffer = self._buffer
        self._native_spheroid = driver.native_class('Spheroid', dtype)(
            **{name: buffer.device(name) for name in density},
            rmax=spheroid.rmax(),
            projected_table=profile.tabulates_projection(),
            **(motion.native(driver, dtype, buffer)
               if motion is not None else {}),
            **(native_traits(driver, dtype, opacity, buffer, opacity_rows)
               if opacity is not None else {}))
        self._spheroid = spheroid
        self._motion = motion
        self._turn = turn

    def evaluate(
            self,
            params: ParamValues,
            grid: NativeGrid,
            outputs: dict[str, DeviceArray | None],
            out_extra: dict[str, Any] | None,
            density_key: str,
            lines: np.ndarray | None = None,
            rdata_scale: float = 1.0,
            image_scale: float = 1.0,
            state: ComponentState | None = None,
            point: PixelPoint = PIXEL_CENTRE
    ) -> None:
        # Without a depth axis, the z axis of the grid has size 1 and
        # step 0, see NativeGrid
        projected = grid['spat_step'][2] == 0
        self._write_params(params, projected, lines, state)
        moves = self._motion is not None
        self._evaluate_native(
            lambda *native: self._backend.spheroid_evaluate(
                self._native_spheroid, *native, projected=projected),
            grid, point, self.peaks(params, grid), outputs, out_extra,
            density_key, rdata_scale, image_scale,
            velocity=moves, dispersion=moves)

    def peaks(self, params: ParamValues, grid: NativeGrid) -> Sequence[Peak]:
        # Its centre
        spheroid = self._spheroid
        if self._turn is not None:
            params = self._turn.axis(params)
        width = spheroid.profile().core(
            params, spheroid.axis_ratio(params),
            None if grid['spat_step'][2] else params.get('incl', 0.0))
        return [Peak(
            params['xpos'], params['ypos'], 0.0, width, compact=True)]

    def _write_params(
            self,
            params: ParamValues,
            projected: bool,
            lines: np.ndarray | None,
            state: ComponentState | None
    ) -> None:
        """
        Write the parameter values into the host memory: the geometry (a
        sphere without kinematics has posa and incl 0), the terms of the
        profile, or of its projection, their function and table (or its
        pieces), the values of the lines, if given, and those of the
        motion of its stars, if it evaluates it (with its state), and
        copy them to the device at once.
        """
        buffer = self._buffer
        spheroid = self._spheroid
        if self._turn is not None:
            params = self._turn.axis(params)
            buffer.host('theta0')[:] = params['theta0']
        for name in GEOMETRY_PDESCS:
            buffer.host(name)[:] = params.get(name, 0.0)
        q = spheroid.axis_ratio(params)
        profile = spheroid.profile()
        terms = profile.projected_terms(params, q, params.get('incl', 0.0)) \
            if projected else profile.terms(params, q)
        buffer.host('terms')[:] = terms.ravel()
        buffer.host('function')[:] = profile.function(params)
        if profile.ntable() \
                and (not projected or profile.tabulates_projection()):
            table, table_range = profile.table(params, projected)
            buffer.host('table')[:] = table
            buffer.host('table_range')[:] = table_range
        if profile.npieces():
            buffer.host('pieces')[:] = profile.pieces(params)
        self._write_lines(lines)
        if self._motion is not None:
            self._motion.write(buffer, params, state)
        if (opacity := spheroid.opacity_traits()) is not None:
            opacity.fill(buffer, dict(params))
        buffer.copy_to_device()


class TraitSpheroidPlan(SpheroidPlan):
    """
    The evaluation of a TraitSpheroid whose stars move as its traits
    give (see TraitsMotion), on a driver and dtype, which also evaluates
    its traits at points, as it is evaluated (see _profiles.TraitsPlan),
    but adds no lines to spectral cubes.
    """

    def __init__(
            self, spheroid: TraitSpheroid, motion: TraitsMotion,
            driver: Driver, dtype: np.dtype
    ):
        super().__init__(spheroid, driver, 0, dtype, motion)

    def evaluate_polar_traits(
            self,
            params: ParamValues,
            kind: str,
            r: npt.ArrayLike,
            theta: npt.ArrayLike
    ) -> np.ndarray:
        """
        Evaluate each polar trait of one kind ('vpt' or 'dpt') of the
        spheroid at points of its midplane, as it is evaluated: r the
        distance (arcsec) from its axis, and theta the azimuth
        (degrees); the velocity traits give their speeds, each along its
        direction. A row for each trait, of the shape of the points
        (see _profiles.TraitsPlan).
        """
        r, theta = np.broadcast_arrays(r, theta)
        return self._evaluate_traits(
            self._backend.spheroid_ptraits_evaluate, params, kind,
            dict(r=r, theta=theta))

    def evaluate_height_traits(
            self,
            params: ParamValues,
            kind: str,
            r: npt.ArrayLike,
            z: npt.ArrayLike
    ) -> np.ndarray:
        """
        Evaluate each height trait of one kind ('vht' or 'dht') of the
        spheroid at its points of the distance r from its axis and the
        height z along it (arcsec), as it is evaluated. A row for each
        trait, of the shape of the points.
        """
        r, z = np.broadcast_arrays(r, z)
        return self._evaluate_traits(
            self._backend.spheroid_htraits_evaluate, params, kind,
            dict(r=r, z=z))

    def _evaluate_traits(
            self,
            function: Callable[..., None],
            params: ParamValues,
            kind: str,
            points: dict[str, np.ndarray]
    ) -> np.ndarray:
        """
        Evaluate the traits of one kind with a native function of traits
        at points (see _nodal.evaluate_native_traits), of the values of
        the parameters of the spheroid.
        """
        self._write_params(params, False, None, None)
        return evaluate_native_traits(
            self._driver, self._dtype, function, self._native_spheroid,
            self._motion.nodal_traits(), kind, points)
