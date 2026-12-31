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
from collections.abc import Sequence
from typing import Annotated, Any, Literal, TypeAlias

from annotated_types import Ge, Gt, Lt
from pydantic import PositiveInt

import astropy.units
import numpy as np

from gbkfit.config import (
    Choices, FinitePositive, InputError, Seed, check_options)
from gbkfit.driver import Driver
from gbkfit.grid import Length
from gbkfit.math.interpolation import Interp
from gbkfit.params import ParamValues
from ...geometries import Turn, geometry_pdesc
from ...mass.base import SpheroidDensity
from ...mass.shapes import ShapeSphere, SpheroidShape, spheroid_shape_parser
from .. import traits
from .._line_opacity import LineOpacity
from .._motion import ComponentMotion, traits_motion
from .._nodal import OFF_DISK_MOTION, TraitTable
from .._profile_light import SpheroidLight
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
    ContinuumRole, DustRole, Light, LineRole, Opacity, SelfAbsorbingRole)
from ..stage import ComponentState
from ._anisotropy import (
    AnisotropyFormula, JeansAnisotropy, jeans_anisotropy_parser)
from ._jeans_cyl import CylindricalJeans
from ._jeans_sph import SphericalJeans
from ._profiles import (
    JeansSpheroidProfiles, SpheroidProfiles, TraitSpheroidProfiles,
    spheroid_families)
from ._schwarzschild import SchwarzschildMotion
from ._stage import SpheroidStage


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


# The geometric parameters of a spheroid: its centre, the orientation of
# its axis unless it is a sphere without kinematics, and with
# kinematics, its systemic velocity
GEOMETRY_PDESCS = {
    name: geometry_pdesc(name)
    for name in ('xpos', 'ypos', 'posa', 'incl', 'vsys')}

# The traits that the stars of a spheroid take (see TraitSpheroid): the
# traits of motion off a disk (see OFF_DISK_MOTION; the rotation in the
# gravity of the galaxy is JeansMotion), around the axis only ('tan':
# stars do not flow out); dispersion traits isotropic or along a
# direction of the sphere (the velocity ellipsoid), of the factor one in
# height
SPHEROID_TRAITS = TraitTable('spheroid', dict(
    **OFF_DISK_MOTION,
    dht=(traits.DHTraitOne,)),
    ('tan',), traits.DPT_DISK_DIRECTIONS)


class Spheroid(ProfiledComponent[SpheroidShape], abc.ABC):
    """
    A spheroid of stars (e.g. a bulge, or an elliptical galaxy): a light
    profile laid out in a shape (see ProfiledComponent), whose stars
    move as its type says (see TraitSpheroid, JeansSpheroid and
    OrbitSpheroid). It is the density of its light profile, laid out in
    its shape (unless the profile has its own axis ratios,
    see LightMGE), and the motion of its stars, if they move (its
    kinematics, see ComponentMotion; with a systemic velocity vsys). Its
    axis is the spin axis of a disk of its posa and incl; a sphere
    without kinematics has none (no posa or incl). Its light is a
    continuum (its stars: seen in images, and with kinematics, by the
    tracer losvd, the velocities of the stars), or with kinematics,
    emission lines (e.g. a halo of gas, or planetary nebulae of the
    stars of the Jeans equations; not of stars on orbits, which are
    recorded for the tracer losvd only).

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

    Each term of its profile (see LightProfile) is drawn up to its
    spheroidal radius m = rmax / max(1, q), the largest spheroid of its
    axis ratio q in the sphere of radius rmax around its centre.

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

    noun = 'spheroid'

    def _shape_options(self) -> dict[str, Any]:
        if self._shape is None:
            return {}
        return dict(shape=spheroid_shape_parser.dump(self._shape))

    def __init__(
            self,
            *,
            profile: LightProfile,
            rmax: RMax,
            light: Light | None,
            shape: SpheroidShape | None,
            motion: ComponentMotion | None,
            name: str | None,
            opacity: Opacity | None = None,
            rnodes: Nodes | None = None,
            interp: Interp = 'linear'
    ):
        """See ProfiledComponent for the motion and the opacity."""
        if not profile.takes_shape() and shape is not None:
            raise InputError(
                f"the light profile '{profile.type()}' has the axis ratios "
                f"of its terms: it takes no shape", ['shape'])
        if shape is None and profile.takes_shape():
            shape = ShapeSphere()
        axis = motion is not None \
            or not (shape is not None and shape.spherical())
        super().__init__(
            profile=profile, rmax=rmax, shape=shape, geometry={
                name: pdesc for name, pdesc in GEOMETRY_PDESCS.items()
                if name in ('xpos', 'ypos')
                or (name in ('posa', 'incl') and axis)
                or (name == 'vsys' and motion is not None)},
            motion=motion, light=light, opacity=opacity, rnodes=rnodes,
            interp=interp, name=name)

    def axis_ratio(self, params: ParamValues) -> float:
        """
        Return the axis ratio of its shape at the values of its
        parameters (1 for a sphere, or a profile with its own axis
        ratios).
        """
        shape = self._shape
        return params['q'] if shape is not None and not shape.spherical() \
            else 1.0

    def reach(self, params: ParamValues) -> float:
        return max(1.0, self.axis_ratio(params))

    def _depth_at(self, params: ParamValues, r: float) -> float:
        # On its major axis on the sky, whose points are in its midplane
        R, z = np.array([r]), np.zeros(1)
        return float(self._profile.projected_density(
            params, self.axis_ratio(params), params.get('incl', 0.0),
            R, z)[0] / self.light_density(params)(R, z)[0][0])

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

    def flux(self, params: ParamValues, state: ComponentState | None) -> float:
        # Of its profile to any radius, as its images have it
        return self._profile.flux(params)

    def mass_density(
            self,
            params: ParamValues,
            kpc_per_arcsec: float,
            mass_per_unit_: float | None
    ) -> SpheroidDensity:
        return SpheroidDensity(self._profile.mass_terms(
            params, self._shape, kpc_per_arcsec), mass_per_unit_)

    def profile_families(self) -> dict[str, tuple[float, float]]:
        return spheroid_families(self, False)

    def profiles(self, driver: Driver) -> SpheroidProfiles:
        return SpheroidProfiles(self)

    def _stage(self, mass_per_unit_: float | None) -> SpheroidStage:
        return SpheroidStage(self, mass_per_unit_)

    def _plan(
            self,
            driver: Driver,
            dtype: np.dtype,
            nlines: int,
            motion: ComponentMotion | None,
            opacity_rows: Sequence[int] | None,
            turn: Turn | None
    ) -> SpheroidPlan:
        return SpheroidPlan(
            self, driver, nlines, dtype, motion, opacity_rows, turn)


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
        # of other spheroids, e.g. the kinematics of one that emits.
        # The nodes are in the form they were given in, for its
        # configuration
        nodes = None if rnodes is None else as_nodes(rnodes)
        motion = traits_motion(
            SPHEROID_TRAITS, float(rmax), vptraits, dptraits, vhtraits,
            nodes, rstep, interp)
        super().__init__(
            profile=profile, rmax=rmax, light=light, shape=shape,
            motion=motion, name=name, opacity=opacity, rnodes=nodes,
            interp=interp)
        self._traits_motion = motion

    def profile_families(self) -> dict[str, tuple[float, float]]:
        return spheroid_families(self, self._traits_motion is not None)

    def profiles(self, driver: Driver) -> SpheroidProfiles:
        if (motion := self._traits_motion) is None:
            return super().profiles(driver)
        return TraitSpheroidProfiles(
            self, motion,
            SpheroidPlan(self, driver, 0, np.float64, motion))


# The alignments of the velocity ellipsoid of a JeansSpheroid
JEANS_ALIGNMENTS = ('spherical', 'cylindrical')
JeansAlignment: TypeAlias = Annotated[
    Literal[JEANS_ALIGNMENTS],
    Choices(spherical='Spheres', cylindrical='Cylinders')]

# The largest share of the light of a line of sight through a
# JeansSpheroid whose stars may have no solution, and its default: a
# model of one anisotropy can fail far out and hold where the data are
# (1 and 6% of the light seen there, at the best fits of two of twelve
# nearby galaxies)
UnsolvedLight: TypeAlias = Annotated[float, Ge(0), Lt(1)]
_UNSOLVED_LIGHT = 0.1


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
    unsolved_light : float, optional
        The largest share of the light of a line of sight, up to
        solved_radius from its centre, whose stars may have no solution
        of the Jeans equations, at 0 or above and below 1 (0.1 by
        default): where <v_phi^2> is negative, e.g. far out, where one
        anisotropy for the whole spheroid does not hold. These stars
        then have no azimuthal motion, and a warning gives their share;
        above it, there is no model, which a fitter keeps clear of.
    solved_radius : float, optional
        The radius on the sky (arcsec) up to which its lines of sight
        are held to unsolved_light, at most rmax: how far from its
        centre the data reach. By default rmax: all of it.

    Raises
    ------
    ValueError
        As Spheroid, or if an anisotropy is given with cylinders, or its
        parameters have the names of others of the spheroid, or
        solved_radius is above rmax.
    """

    shape_name = 'jeans_spheroid'
    shape_title = 'Jeans spheroid'

    config_titles = dict(
        alignment='Alignment', anisotropy='Anisotropy',
        unsolved_light='Light without a solution',
        solved_radius='Solved up to')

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
            unsolved_light: UnsolvedLight,
            solved_radius: Length | None,
            rnodes: Nodes | RNodes | None,
            interp: Interp,
            name: str | None
    ):
        # The options are checked by the constructor of the subclass
        if solved_radius is not None and solved_radius > rmax:
            raise InputError(
                f"the spheroid ends at rmax ({rmax:g} arcsec): give at most "
                f"that", ['solved_radius'])
        limits = (
            float(rmax), float(unsolved_light),
            None if solved_radius is None else float(solved_radius))
        if alignment == 'spherical':
            motion = SphericalJeans(*limits, anisotropy)
        elif anisotropy is not None:
            raise InputError(
                "this is the anisotropy of a velocity ellipsoid aligned "
                "with spheres; on cylinders, it is the parameter beta_z",
                ['anisotropy'])
        else:
            motion = CylindricalJeans(*limits)
        super().__init__(
            profile=profile, rmax=rmax, light=light, shape=shape,
            motion=motion, name=name,
            rnodes=None if rnodes is None else as_nodes(rnodes),
            interp=interp)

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
            unsolved_light: UnsolvedLight = _UNSOLVED_LIGHT,
            solved_radius: Length | None = None,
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
            unsolved_light=unsolved_light, solved_radius=solved_radius,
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
            unsolved_light: UnsolvedLight = _UNSOLVED_LIGHT,
            solved_radius: Length | None = None,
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
            unsolved_light=unsolved_light, solved_radius=solved_radius,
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


class SpheroidPlan(ProfiledPlan):
    """
    The evaluation of a Spheroid on a driver and dtype
    (see ProfiledPlan). turn is the turn of its galaxy, if that is seen
    from another side; a sphere without an axis looks the same from
    there.
    """

    NATIVE = 'Spheroid'

    def __init__(
            self, spheroid: Spheroid, driver: Driver, nlines: int,
            dtype: np.dtype, motion: ComponentMotion | None = None,
            opacity_rows: Sequence[int] | None = None,
            turn: Turn | None = None
    ):
        if spheroid.frame_params().posa is None:
            turn = None
        placement = dict.fromkeys(GEOMETRY_PDESCS, 1)
        if turn is not None:
            placement |= dict(theta0=1)
        super().__init__(
            spheroid, driver, dtype, placement, nlines, motion, opacity_rows)
        self._spheroid = spheroid
        self._turn = turn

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

    def _write_placement(self, params: ParamValues) -> ParamValues:
        # A sphere without kinematics has posa and incl 0
        if self._turn is not None:
            params = self._turn.axis(params)
            self._buffer.host('theta0')[:] = params['theta0']
        for name in GEOMETRY_PDESCS:
            self._buffer.host(name)[:] = params.get(name, 0.0)
        return params

    def _terms(self, params: ParamValues, projected: bool) -> np.ndarray:
        profile, q = self._spheroid.profile(), self._spheroid.axis_ratio(params)
        if projected:
            return profile.projected_terms(params, q, params.get('incl', 0.0))
        return profile.terms(params, q)
