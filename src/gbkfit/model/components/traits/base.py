"""
The base of the traits (Trait), the bases of their kinds (e.g. RPTrait,
the density polar traits), and what several kinds share.
"""

import abc
import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np

from gbkfit.config import (
    TypedSerializable, check_name, check_options, describe_typed_class)
from gbkfit.params.pdescs import (
    ParamDesc, ParamScalarDesc, ParamUnit, ParamVectorDesc)
from .options import (
    Blobs, Direction, DispersionDirection, Nodewise, SAMPLING_DEFAULT, Sampling,
    TraitOption, VPT_DIRECTIONS, VPT_DIRECTION_PLANE, Zmax, splits_around)


__all__ = [
    'Amplitude',
    'Cores',
    'DHTrait',
    'DPTrait',
    'GalaxyInput',
    'HTrait',
    'HeightInput',
    'ImageInput',
    'PTrait',
    'RHTrait',
    'RPTrait',
    'RotationFactorsInput',
    'RotationInput',
    'SPTrait',
    'Trait',
    'VHTrait',
    'VPTrait',
    'VPTraitPlanar',
    'WaveInput',
    'ZPTrait',
    'trait_desc'
]


@dataclasses.dataclass(frozen=True)
class GalaxyInput:
    """
    What a trait takes from its galaxy at each evaluation
    (see Trait.from_galaxy): the values of its parameters params (by
    their names in the trait), which its galaxy computes rather than its
    configuration gives (they are not parameters of its component).
    """
    params: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class RotationInput(GalaxyInput):
    """
    The circular velocity of the mass of the galaxy at the radii where
    the parameters are sampled, corrected for the pressure of their
    disk, if it has a pressure support (see VPTraitMass).
    """


@dataclasses.dataclass(frozen=True)
class RotationFactorsInput(GalaxyInput):
    """
    The factors of the rotation in the gravity of the galaxy at heights,
    v(R, z) / v(R, 0), at the subnodes: of each parameter, its height
    (arcsec; see VHTraitMass).
    """
    heights: tuple[float, ...]


@dataclasses.dataclass(frozen=True)
class HeightInput(GalaxyInput):
    """
    The scale heights of a vertical equilibrium at the subnodes (arcsec;
    see RHTraitEquilibrium).
    """


@dataclasses.dataclass(frozen=True)
class WaveInput(GalaxyInput):
    """
    The tables of a density wave in the rotation of the disk, at the
    subnodes (see VPTraitSpiral).
    """


@dataclasses.dataclass(frozen=True)
class ImageInput(GalaxyInput):
    """
    The face-on light of an image in the plane of the disk, which the
    galaxy makes (see RPTraitImage).
    """


@dataclasses.dataclass(frozen=True)
class Amplitude:
    """
    What the amplitude a of the shapes of a family is: its quantity (a
    noun, e.g. 'density', in the descriptions of the other parameters),
    its title and description as a level (of a uniform shape, e.g.
    'Density' and "the surface density") and as the value at the centre
    (e.g. 'Central density'), its unit (None if not known: that of a
    density is of its component), its least value, if any, and its
    default.
    """
    quantity: str
    title: str
    desc: str
    central_title: str
    central_desc: str
    unit: str | ParamUnit | None
    min: float | None
    default: float

    @property
    def break_title(self) -> str:
        """Its title as the value at a break radius."""
        return f'{self.title} at the break'

    @property
    def break_desc(self) -> str:
        """Its description as the value at a break radius."""
        return f"{self.desc} at the break radius"

    def level(self) -> ParamScalarDesc:
        """Return its description as a level (a uniform shape)."""
        return self._scalar(self.title, self.desc)

    def central(self) -> ParamScalarDesc:
        """Return its description as the value at the centre."""
        return self._scalar(self.central_title, self.central_desc)

    def at_break(self) -> ParamScalarDesc:
        """Return its description as the value at a break radius."""
        return self._scalar(self.break_title, self.break_desc)

    def rings(self, nnodes: int) -> ParamVectorDesc:
        """Return its description at each of nnodes rings."""
        return ParamVectorDesc(
            nnodes, title=self.title, desc=f"{self.desc} at each ring",
            **self._valid())

    def as_other(self, pdesc: ParamDesc, other: Amplitude) -> ParamDesc:
        """
        Return the description of a parameter in the unit of the
        amplitude in that of other, and of one that it made (see level,
        central, at_break and rings), of the title and description of
        other too (e.g. of a density trait whose amplitude is the
        coefficient of line opacity).
        """
        pdesc = pdesc.with_unit(other.unit)
        if pdesc.title() == self.central_title:
            return pdesc.with_title(other.central_title, other.central_desc)
        if pdesc.title() == self.break_title:
            return pdesc.with_title(other.break_title, other.break_desc)
        if pdesc.title() != self.title:
            return pdesc
        return pdesc.with_title(
            other.title,
            other.desc if pdesc.is_scalar() else f"{other.desc} at each ring")

    def _scalar(self, title: str, desc: str) -> ParamScalarDesc:
        return ParamScalarDesc(title=title, desc=desc, **self._valid())

    def _valid(self) -> dict:
        valid = dict(unit=self.unit, default=self.default)
        if self.min is not None:
            valid['min'] = self.min
        return valid


class Trait(TypedSerializable, abc.ABC):
    """
    A trait of a component made of nodes: a profile of one of its
    properties (see the package docstring). A trait declares its type
    (its name in configurations), its uid (its identifier in the native
    kernels), its parameters (params_sm, params_rnw) and its constants
    (consts), and holds its options (see TraitOption).

    A trait can have a name, which prefixes its parameters in its
    component after its kind, in place of its position
    (e.g. 'vpt_rot_vt' in place of 'vpt2_vt'); unnamed traits are
    numbered from the second (e.g. 'vpt_vt', 'vpt2_vt'), so that a trait
    added at the end renames none. The traits of one list of a component
    have names all or none, and two of them cannot share one; traits of
    other lists can.

    Parameters
    ----------
    *options : TraitOption
        Its options (given by its class).
    name : str, optional
        The name: letters, digits and underscores, not starting with a
        digit.

    Raises
    ------
    ValueError
        If the name is invalid.
    """

    config_titles = dict(name='Name', sampling='Sampling')

    @staticmethod
    @abc.abstractmethod
    def uid() -> int:
        """Return the identifier of its type in the native kernels."""

    def kernel_uid(self) -> int:
        """
        Return the identifier of the routine of the native kernels that
        draws it: that of its type (see uid), here.
        """
        return self.uid()

    def dump(self) -> dict[str, Any]:
        info: dict[str, Any] = dict(type=self.type())
        if self._name is not None:
            info['name'] = self._name
        for option in self._options:
            info |= option.dump()
        return info

    def __init__(self, *options: TraitOption, name: str | None = None):
        check_options(Trait.__init__, locals())
        check_name(name)
        self._options = options
        self._name = name

    def name(self) -> str | None:
        """Return its name, if any."""
        return self._name

    def _option[Option: TraitOption](
            self, kind: type[Option]
    ) -> Option | None:
        """Return its option of a kind, if it holds one."""
        return next(
            (option for option in self._options if isinstance(option, kind)),
            None)

    def consts(self) -> tuple[float, ...]:
        """
        Return the constants of the trait, in the order the kernels read
        them: those of its options (e.g. the order of a harmonic), here.
        """
        return tuple(c for option in self._options for c in option.consts())

    def params_sm(self) -> dict[str, ParamDesc]:
        """Return its parameters that are not node-wise; none here."""
        return {}

    def params_rnw(self, nnodes: int) -> dict[str, ParamDesc]:
        """
        Return its node-wise parameters, of nnodes values each; none
        here.
        """
        return {}

    def sampling(self) -> str:
        """
        Return where the values of the node-wise parameters are given
        (its option sampling, see Sampling).
        """
        sampling = self._option(Sampling)
        return SAMPLING_DEFAULT if sampling is None else sampling.name

    def from_galaxy(self) -> GalaxyInput | None:
        """
        Return what it takes from its galaxy at each evaluation, if
        anything (see GalaxyInput); nothing here.
        """
        return None


class Cores(NamedTuple):
    """
    The peaks of a polar trait (see PTrait.cores).

    Attributes
    ----------
    r, theta : numpy.ndarray
        The radius (arcsec) and the azimuth (degrees) of each.
    width : numpy.ndarray
        The distance from each over which the trait changes by a factor
        exp(PEAK_CHANGE) (arcsec, see peaks.Peak; the smaller one of an
        ellipse).
    """
    r: np.ndarray
    theta: np.ndarray
    width: np.ndarray


class PTrait(Trait, abc.ABC):
    """
    A polar trait: a function of the radius and the azimuth on the
    surface of its component.
    """

    config_titles = dict(direction='Direction', order='Order')

    def azimuthal_edges(
            self,
            r: np.ndarray,
            params: dict[str, np.ndarray],
            subrnodes: Sequence[float]
    ) -> np.ndarray | None:
        """
        Return the azimuths (degrees) that split the circles of the
        radii r (arcsec, an array) into arcs on which the trait is
        smooth: where it jumps, and around its narrow structure (e.g.
        blobs). An array of shape (len(r), n), NaN where a circle has
        fewer than n; None if the trait is smooth on every circle.
        params has the values of its parameters, the node-wise ones at
        the subnodes subrnodes, between which the disk interpolates them
        linearly. Here: around its blobs, if any (see Blobs).
        """
        blobs = self._option(Blobs)
        return None if blobs is None else blobs.azimuthal_edges(r, params)

    def cores(self, params: dict[str, np.ndarray]) -> Cores | None:
        """
        Return where the trait peaks, at the values of its parameters
        (the node-wise ones at the subnodes): of a component whose
        density it is, the pixels there can be too large to sample it at
        their centres (see NativePlan.peaks). None if it has no peak of
        its own, as here (e.g. it is node-wise).
        """
        return None


class HTrait(Trait, abc.ABC):
    """
    A height trait: a function of the height above the surface of its
    component, whose parameters can have a value for each node (its
    option nodewise, see Nodewise).

    Raises
    ------
    ValueError
        If the name is invalid, or it has a sampling without nodewise.
    """

    config_titles = dict(nodewise='Per ring', zmax='Largest height')
    config_start = dict(zmax=6)

    def __init__(self, *options: TraitOption, name: str | None = None):
        check_options(HTrait.__init__, locals())
        super().__init__(*options, name=name)
        if not self.nodewise() and self.sampling() != SAMPLING_DEFAULT:
            raise ValueError(
                f"sampling is '{self.sampling()}', but nodewise is False: "
                f"the trait has no node-wise parameters")

    def nodewise(self) -> bool:
        """Return whether its parameters are node-wise."""
        option = self._option(Nodewise)
        return option is not None and option.nodewise


class RPTrait(PTrait, abc.ABC):
    """
    A density polar trait: the density per unit area of the surface of
    its component (of a disk, seen face-on): light, or the optical depth
    of dust. Its component does not end at its last node: beyond it, the
    trait goes on as its tail (see tail_scale), but for those whole as
    they are (see has_tail). The Monte Carlo disks draw their
    clouds from it (see has_analytical_integral and cloud_flux).
    """
    AMPLITUDE = Amplitude(
        quantity='density', title='Density', desc="the surface density",
        central_title='Central density',
        central_desc="the surface density at the centre", unit=None,
        min=None, default=1)

    @abc.abstractmethod
    def has_analytical_integral(self) -> bool:
        """
        Check whether the Monte Carlo disk makes the clouds of the trait
        for the whole disk at once (True), or for each ring.
        """

    @abc.abstractmethod
    def cloud_flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> np.ndarray:
        """
        Return the flux the Monte Carlo disk shares among the clouds of
        the trait: for the whole disk within its last subnode (one
        value, with an analytical integral) or for each of its rings
        (around its subnodes subrnodes but the first and the last, its
        edges; params has the values of the node-wise parameters at all
        of them), and last, for its tail beyond its last subnode, if it
        has one (see has_tail; of the edge of its component, see
        tail_scale). It is the integral of |B| (B is the trait) over
        each, of the sign of its amplitude where that is one number;
        else the kernel gives each cloud the sign of B where it draws it
        (e.g. a harmonic).
        """

    def flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> float:
        """
        Return its integral over the whole surface of its component,
        with its tail, if any (see cloud_flux for the arguments). Here,
        the flux of all its clouds, which is its integral if it has one
        sign everywhere.
        """
        return float(np.sum(self.cloud_flux(params, subrnodes, edge)))

    def has_tail(self) -> bool:
        """
        Check whether it has a tail beyond the last node of its
        component (see tail_scale): all do but those whole as they are,
        as the kernels take them (see the native rp_trait_has_tail; e.g.
        the mixtures of blobs and the maps). Here, True.
        """
        return True

    def tail_scale(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> float:
        """
        Return the scale h (arcsec) of its tail: beyond the last subnode
        rl of its component, it is its value at rl (of its radial
        profile; or at the radius, of its node-wise parameters at rl)
        times exp(-(r - rl) / h), so that its light has no edge to jump
        at. The scale follows the log-slope g = d ln|a| / dr of its
        amplitude a at rl (see _log_slope): -1 / g where it falls
        (exact for an exponential profile), at most a longest scale, and
        that scale where it does not. The longest scale is rl for a
        profile that falls by its formula (see _falls_by_formula), and
        else the given edge of its component, half its last ring
        (see _nodal.tail_edge): the last node of a node-wise or flat
        trait says where it ends. As the kernels take it (see the native
        rp_trait_tail). params has the values of its node-wise
        parameters at the subnodes subrnodes.
        """
        g = self._log_slope(params, subrnodes)
        longest = self.longest_tail(float(subrnodes[-1]), edge)
        return min(-1 / g, longest) if g < 0 else longest

    def longest_tail(self, last: float, edge: float) -> float:
        """
        Return the longest scale of its tail (see tail_scale) in a
        component of the given last node and edge (arcsec).
        """
        return last if self._falls_by_formula() else edge

    def _falls_by_formula(self) -> bool:
        """
        Check whether it is a radial profile that falls by its formula,
        which then says how it goes on beyond the last node
        (see tail_scale). Here, False.
        """
        return False

    def _log_slope(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray
    ) -> float:
        """
        Return the log-slope of its amplitude at the last subnode
        (see tail_scale); 0 here (flat).
        """
        return 0.0

    @abc.abstractmethod
    def axisymmetric(self) -> bool:
        """
        Check whether its value is the same at every azimuth (at each
        radius): then its azimuthal mean is its value at any azimuth.
        """

    def amplitudes(self) -> tuple[str, ...]:
        """
        Return the names of its parameters in the unit of its density
        (e.g. its amplitude): their descriptions have no unit, which its
        component sets (e.g. the unit of its light).
        Here, a.
        """
        return ('a',)

    def amplitude_nonlinear(self) -> str | None:
        """
        Return why it is not linear in its amplitude a (in each of its
        values, if it has several), if it is not. Here, of a node-wise
        one: its tail falls as its values at the last nodes do
        (see tail_scale).
        """
        if 'a' in self.params_rnw(2) and self.has_tail():
            return (
                f"the light of its trait {self.type()!r} beyond the last "
                f"radius falls as its values at the radii do")
        return None


class RHTrait(HTrait, abc.ABC):
    """
    A density height trait: the probability density of the height of
    the density above the surface (the midplane of a disk), which
    integrates to 1.

    The density lies within zmax of the surface (its option zmax,
    see Zmax), which vertical distortion traits displace: the profile is
    truncated there and renormalised, so that each column keeps its
    density (none where less than 0.001 of the profile is within zmax).
    With the zmax of the vertical distortion traits, it bounds a disk
    along z.
    """

    def zmax(self) -> float:
        """Return its zmax (arcsec): a bound along z."""
        return self._option(Zmax).value

    def consts(self) -> tuple[float, ...]:
        return (self.zmax(), self.nodewise())

    @abc.abstractmethod
    def cdf(
            self, z: np.ndarray, params: Mapping[str, np.ndarray]
    ) -> np.ndarray:
        """
        Return the cumulative distribution of the profile, not
        truncated, at the heights z above the midplane, for the values
        of its parameters by name (e.g. s, or s and b), broadcast
        together.
        """


class VPTrait(PTrait, abc.ABC):
    """
    A velocity polar trait: a speed along a direction (its option
    direction, see Direction), projected on the line of sight (see the
    package docstring).
    """

    config_start = dict(direction='tan')

    def direction(self) -> str:
        """Return the direction of its speed (see VPT_DIRECTIONS)."""
        return self._option(Direction).name

    def direction_uid(self) -> int:
        """
        Return the identifier of its direction in the native kernels.
        """
        return VPT_DIRECTIONS[self.direction()].uid

    def speed(self) -> str:
        """Return the name of its speed parameter, by its direction."""
        return VPT_DIRECTIONS[self.direction()].speed

    def speed_title(self) -> str:
        """Return the title of its speed parameter, by its direction."""
        return VPT_DIRECTIONS[self.direction()].speed_title

    def axisymmetric(self) -> bool:
        """
        Check whether its speed is the same at every azimuth (at each
        radius): then the azimuthal means of it that the vertical
        equilibrium of its disk takes are its value at one azimuth
        (see DispersionEquilibrium); here, a speed of the radius only.
        """
        return True


class VPTraitPlanar(VPTrait, abc.ABC):
    """
    A planar velocity polar trait: a velocity in the plane of a disk,
    with a radial and a tangential part (see the package docstring). Its
    kernel gives v_y, its part along the azimuth 90 degrees, which is
    projected on the line of sight as v_y sin(incl).
    """

    def direction(self) -> str:
        return 'plane'

    def direction_uid(self) -> int:
        return VPT_DIRECTION_PLANE

    def axisymmetric(self) -> bool:
        return False


class VHTrait(HTrait, abc.ABC):
    """
    A velocity height trait: a factor of the height, which multiplies
    its velocity polar trait.
    """

    def consts(self) -> tuple[float, ...]:
        return (self.nodewise(),)


class DPTrait(PTrait, abc.ABC):
    """
    A velocity dispersion polar trait: isotropic, or along one direction
    of a disk (its option direction, see DispersionDirection and the
    package docstring).
    """
    AMPLITUDE = Amplitude(
        quantity='dispersion', title='Velocity dispersion',
        desc="the velocity dispersion", central_title='Central dispersion',
        central_desc="the velocity dispersion at the centre", unit='km/s',
        min=0, default=20)

    def direction(self) -> str:
        """
        Return the direction of its dispersion (see DPT_DIRECTIONS).
        """
        return self._option(DispersionDirection).name

    def direction_uid(self) -> int:
        """
        Return the identifier of its direction in the native kernels.
        """
        return self._option(DispersionDirection).uid()

    @abc.abstractmethod
    def axisymmetric(self) -> bool:
        """
        Check whether its value is the same at every azimuth (at each
        radius): then its azimuthal mean is its value at any azimuth.
        """


class DHTrait(HTrait, abc.ABC):
    """
    A velocity dispersion height trait: a factor of the height, which
    multiplies its dispersion polar trait.
    """

    def consts(self) -> tuple[float, ...]:
        return (self.nodewise(),)


class ZPTrait(PTrait, abc.ABC):
    """
    A vertical distortion polar trait: a displacement of the plane of
    the disk (its midplane) along z, within zmax of the plane of the
    galaxy (its option zmax, see Zmax), the valid range of its amplitude
    a. A larger one (e.g. of an interpolation of a between the rings
    that overshoots) is limited to zmax; with extra outputs, a warning
    says where. With the zmax of the density height traits, it bounds
    the disk along z.

    It moves the light of the disk but not its velocities, on purpose:
    they stay those of the flat disk, as in TiRiFiC (WM0A to WM4A) and
    GalactUS (warp_z). For the vertical motions of a warp, use a tilted
    disk, or add a velocity trait of the direction 'ver'.
    """

    config_titles = dict(zmax='Largest displacement')
    config_start = dict(zmax=6)

    def zmax(self) -> float:
        """Return its zmax (arcsec): a bound along z."""
        return self._option(Zmax).value

    @abc.abstractmethod
    def order(self) -> int:
        """
        Return the azimuthal order m of its displacement, of the form
        a(r) cos(m (theta - p(r))): 0 for one that does not change with
        the azimuth, 1 for a warp (the rings stay ellipses on the sky up
        to order 1).
        """

    def _amplitude_desc(self, nnodes: int) -> ParamVectorDesc:
        """Return the description of its node-wise amplitude, a."""
        return ParamVectorDesc(
            nnodes, title='Amplitude',
            desc="the amplitude of the displacement", min=-self.zmax(),
            max=self.zmax(), unit='arcsec', default=0)


class SPTrait(PTrait, abc.ABC):
    """
    A selection polar trait: 1 where it selects its component, 0
    elsewhere.

    What it selects has sharp edges, which its parameters place: the
    model, which samples its component at points, does not change while
    an edge moves between two of them, so that fits by the slopes of the
    chi-square (least squares) do not move its parameters, and give them
    errors of 0. Fit them with a fitter that takes no slopes
    (e.g. CMA-ES, or a sampler).
    """

    @abc.abstractmethod
    def axisymmetric(self) -> bool:
        """
        Check whether its value is the same at every azimuth (at each
        radius): then it selects whole rings.
        """


def trait_desc(cls: type[Trait]) -> str:
    """Describe a class of traits, for messages (with its kind)."""
    descs = {
        RPTrait: 'density polar trait',
        RHTrait: 'density height trait',
        VPTrait: 'velocity polar trait',
        VHTrait: 'velocity height trait',
        DPTrait: 'velocity dispersion polar trait',
        DHTrait: 'velocity dispersion height trait',
        ZPTrait: 'vertical distortion polar trait',
        SPTrait: 'selection polar trait'}
    label = next(v for k, v in descs.items() if issubclass(cls, k))
    return describe_typed_class(cls, label)


def params_nw_distortion(
        nnodes: int, unit: str | None) -> dict[str, ParamDesc]:
    """
    Return the node-wise parameters of a distortion
    (see RPTraitNWDistortion): its amplitude a, of the given unit (None
    for a density, whose component knows it), azimuth p and width s.
    """
    return dict(
        a=ParamVectorDesc(
            nnodes, title='Amplitude', desc='the value at the peak',
            unit=unit, default=0),
        p=ParamVectorDesc(
            nnodes, title='Azimuth', desc='the azimuth of the peak',
            unit='deg', default=0, period=360),
        s=ParamVectorDesc(
            nnodes, title='Width',
            desc='the width along the ring (a standard deviation)', min=0,
            unit='arcsec', default=1))


def splits_nw_distortion(
        r: np.ndarray,
        params: dict[str, np.ndarray],
        subrnodes: Sequence[float]
) -> np.ndarray:
    """
    Return the azimuths (degrees) at which the azimuthal means split the
    circles of the radii r around a distortion
    (see RPTraitNWDistortion): around its azimuth p, by its width s, and
    opposite (where its distance to p turns).
    """
    p = np.interp(r, subrnodes, params['p'])[:, None]
    s = np.interp(r, subrnodes, params['s'])[:, None]
    return np.concatenate(
        (splits_around(r, p, s, np.zeros_like(s)), p + 180), axis=1)
