"""
The options of the traits: small values that check themselves and give
their configuration (see TraitOption), which the traits hold
(see Trait). A configuration gives them as flat options of its trait
(e.g. direction: tan, order: 1, sampling: subrings).
"""

import abc
import dataclasses
from typing import Annotated, Any, Literal, TypeAlias

import numpy as np

from gbkfit.config import Choices
from gbkfit.params.pdescs import (
    ParamColumn, ParamDesc, ParamTable, ParamVectorDesc)


__all__ = [
    'DPT_BAR_DIRECTIONS',
    'DPT_DIRECTIONS',
    'DPT_DIRECTION_DEFAULT',
    'DPT_DISK_DIRECTIONS',
    'SAMPLINGS',
    'SAMPLING_DEFAULT',
    'SAMPLING_TAIL',
    'VPT_DIRECTIONS',
    'Blobs',
    'DPTDirectionChoice',
    'Direction',
    'DispersionDirection',
    'Harmonic',
    'Nodewise',
    'Sampling',
    'SamplingChoice',
    'TraitOption',
    'VPTDirection',
    'VPTDirectionChoice',
    'Zmax'
]


# The directions of the velocity polar traits: their uids in the native
# kernels
VPT_DIRECTION_TAN = 1
VPT_DIRECTION_RAD = 2
VPT_DIRECTION_VER = 3
VPT_DIRECTION_LOS = 4
VPT_DIRECTION_OUT = 5
VPT_DIRECTION_PLANE = 6
VPT_DIRECTION_AWAY = 7

# The directions of the velocity dispersion polar traits: their uids in
# the native kernels
DPT_DIRECTION_ISO = 0
DPT_DIRECTION_RAD = 1
DPT_DIRECTION_TAN = 2
DPT_DIRECTION_VER = 3
DPT_DIRECTION_ALONG = 4
DPT_DIRECTION_ACROSS = 5

# Where the values of the node-wise parameters of a trait are given: at
# the radial nodes of its disk, which interpolates them to the subnodes,
# or at the subnodes themselves
SAMPLINGS = ('rings', 'subrings')
SAMPLING_DEFAULT = 'rings'

SamplingChoice: TypeAlias = Annotated[Literal[SAMPLINGS], Choices(
    rings='At the rings', subrings='At the subrings')]
# Where the values that the galaxy of a disk gives beyond its last ring
# too are given (e.g. the rotation of its mass, see VPTraitMass; not an
# option of the traits): at the subnodes, and beyond the last, at the
# radii of its tail
SAMPLING_TAIL = 'subrings_tail'


@dataclasses.dataclass(frozen=True)
class VPTDirection:
    """
    A direction of the speeds of the velocity polar traits: its uid in
    the native kernels, its title, and the name and the title of the
    speed parameter of the traits along it.
    """
    uid: int
    title: str
    speed: str
    speed_title: str


# The directions of the speeds of the velocity polar traits, by name
# (see the module docstring of the traits)
VPT_DIRECTIONS = dict(
    tan=VPTDirection(VPT_DIRECTION_TAN, 'Tangential', 'vt', 'Rotation speed'),
    rad=VPTDirection(VPT_DIRECTION_RAD, 'Radial', 'vr', 'Radial speed'),
    ver=VPTDirection(VPT_DIRECTION_VER, 'Vertical', 'vv', 'Vertical speed'),
    los=VPTDirection(
        VPT_DIRECTION_LOS, 'Along the line of sight', 'vl',
        'Line-of-sight speed'),
    out=VPTDirection(
        VPT_DIRECTION_OUT, 'Outward, from the centre', 'vo',
        'Outward speed'),
    away=VPTDirection(
        VPT_DIRECTION_AWAY, 'Away from the plane', 'va',
        'Speed away from the plane'))

# The option of the direction of a velocity polar trait
VPTDirectionChoice: TypeAlias = Annotated[
    Literal[tuple(VPT_DIRECTIONS)],
    Choices({name: d.title for name, d in VPT_DIRECTIONS.items()})]

# The directions of the dispersions of the velocity dispersion polar
# traits, by name: their uids in the native kernels (see the module
# docstring of the traits)
DPT_DIRECTIONS = dict(
    iso=DPT_DIRECTION_ISO,
    rad=DPT_DIRECTION_RAD,
    tan=DPT_DIRECTION_TAN,
    ver=DPT_DIRECTION_VER,
    along=DPT_DIRECTION_ALONG,
    across=DPT_DIRECTION_ACROSS)
DPT_DIRECTION_DEFAULT = 'iso'
# Those of a component whose velocity ellipsoid follows its axis (a
# disk, a spheroid), and of one whose follows the axes of a bar
DPT_DISK_DIRECTIONS = ('iso', 'rad', 'tan', 'ver')
DPT_BAR_DIRECTIONS = ('iso', 'along', 'across', 'ver')

# The option of the direction of a velocity dispersion polar trait
DPTDirectionChoice: TypeAlias = Annotated[
    Literal[tuple(DPT_DIRECTIONS)], Choices(
        iso='Isotropic', rad='Radial', tan='Tangential', ver='Vertical',
        along='Along the bar', across='Across the bar')]

# The azimuthal means split the circles around narrow structure at
# distances along them of at least this fraction of its size, and up to
# this multiple of the larger of its size and its distance
# (see splits_around)
_SPLIT_FINEST = 2.0 ** -8
_SPLIT_WIDEST = 8


def splits_around(
        r: np.ndarray, t: np.ndarray, size: np.ndarray, distance: np.ndarray
) -> np.ndarray:
    """
    Return the azimuths (degrees) at which the azimuthal means split the
    circles of the radii r around structures at the azimuths t
    (degrees), of the sizes size (arcsec, along the circles), whose
    centres are at the distances distance (arcsec) from the circles: at
    t (where a cusp can be), and on both sides at the distances along
    the circle (up to half a turn) that double from the larger of the
    distance and _SPLIT_FINEST times the size up to _SPLIT_WIDEST times
    the larger of the size and the distance (on a circle, a structure
    varies on the larger of its size and its distance). Between two, the
    structure is smooth. t, size and distance are arrays of shape
    (len(r), n); the result is of shape (len(r), m), NaN where a circle
    has fewer splits.
    """
    size = np.abs(size)
    finest = np.maximum(distance, _SPLIT_FINEST * size)
    widest = _SPLIT_WIDEST * np.maximum(size, distance)
    levels = int(np.ceil(np.log2(_SPLIT_WIDEST / _SPLIT_FINEST))) + 1
    lengths = finest[..., None] * 2.0 ** np.arange(levels)
    r = np.asarray(r, dtype=float)[:, None, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        w = np.rad2deg(lengths / r)
    w = np.where((lengths <= 2 * widest[..., None]) & (w < 180), w, np.nan)
    t = np.asarray(t, dtype=float)[..., None]
    return np.concatenate((t, t - w, t + w), axis=-1).reshape(len(r), -1)


class TraitOption(abc.ABC):
    """An option of a trait, which the trait holds (see Trait)."""

    @abc.abstractmethod
    def dump(self) -> dict[str, Any]:
        """
        Return its options in the configuration of its trait (none at
        its default).
        """

    def consts(self) -> tuple[float, ...]:
        """
        Return its constants that the kernels read, after those of the
        options before it (see Trait.consts); none here.
        """
        return ()


@dataclasses.dataclass(frozen=True)
class Zmax(TraitOption):
    """
    The option zmax of a density height trait, a vertical distortion
    trait, or a velocity height trait 'mass': a bound along z (arcsec,
    positive; see RHTrait and ZPTrait).
    """
    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, 'value', float(self.value))

    def dump(self) -> dict[str, Any]:
        return dict(zmax=self.value)


@dataclasses.dataclass(frozen=True)
class Direction(TraitOption):
    """
    The option direction of a velocity polar trait: the direction of its
    speed (see VPT_DIRECTIONS).
    """
    name: str

    def dump(self) -> dict[str, Any]:
        return dict(direction=self.name)


@dataclasses.dataclass(frozen=True)
class DispersionDirection(TraitOption):
    """
    The option direction of a velocity dispersion polar trait: the
    direction of its dispersion (see DPT_DIRECTIONS; by default 'iso').
    """
    name: str = DPT_DIRECTION_DEFAULT

    def uid(self) -> int:
        """
        Return the identifier of the direction in the native kernels.
        """
        return DPT_DIRECTIONS[self.name]

    def dump(self) -> dict[str, Any]:
        return {} if self.name == DPT_DIRECTION_DEFAULT \
            else dict(direction=self.name)


@dataclasses.dataclass(frozen=True)
class Sampling(TraitOption):
    """
    The option sampling of a trait with node-wise parameters: where
    their values are given (see SAMPLINGS; by default 'rings').
    """
    name: str = SAMPLING_DEFAULT

    def dump(self) -> dict[str, Any]:
        return {} if self.name == SAMPLING_DEFAULT \
            else dict(sampling=self.name)


@dataclasses.dataclass(frozen=True)
class Nodewise(TraitOption):
    """
    The option nodewise of a height trait: whether its parameters are
    node-wise (by default not).
    """
    nodewise: bool = False

    def dump(self) -> dict[str, Any]:
        return dict(nodewise=True) if self.nodewise else {}


@dataclasses.dataclass(frozen=True)
class Blobs(TraitOption):
    """
    The option nblobs of a mixture trait: the number of its blobs, which
    are the rows of a table of its parameters (see ParamTable), whose
    empty row is a blob of amplitude 0: a fitter that varies the number
    of rows can drop blobs.
    """
    nblobs: int
    table: ParamTable = dataclasses.field(
        init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, 'table', ParamTable('blob', dict(a=0)))

    def dump(self) -> dict[str, Any]:
        return dict(nblobs=self.nblobs)

    def consts(self) -> tuple[float, ...]:
        return (self.nblobs,)

    def params(
            self, shape: dict[str, Any] | None, unit: str | None
    ) -> dict[str, ParamDesc]:
        """
        Return the parameters of the blobs: the columns of their table
        (with the shape b of the 7-parameter mixtures, of the given
        valid range, e.g. dict(min=0); None for none), of the amplitudes
        a of the given unit (None for a density, whose component knows
        it).
        """
        titles = dict(
            r='Centre radius',
            t='Centre azimuth',
            a='Amplitude',
            s='Scale length',
            b='Shape',
            q='Axis ratio',
            p='Orientation')
        descs = dict(
            r='the radius of the centre of each blob',
            t='the azimuth of the centre of each blob',
            a='the amplitude of each blob',
            s='the scale of each blob along its major axis',
            b='the shape of the profile of each blob',
            q='the axis ratio of each blob (minor over major)',
            p='the angle of the major axis of each blob from the '
              'tangential direction')
        units = dict(
            r='arcsec',
            t='deg',
            a=unit,
            s='arcsec',
            b='',
            q='',
            p='deg')
        # Amplitudes 0: those of the empty row, see Blobs
        defaults = dict(r=1, t=0, a=0, s=0.2, b=2, q=1, p=0)
        # Their valid ranges and periods: an elliptical blob is the
        # same turned by 180 degrees
        valid = dict(
            r=dict(min=0),
            t=dict(period=360),
            s=dict(min=0),
            b=shape,
            q=dict(min=0),
            p=dict(period=180))
        names = ('r', 't', 'a', 's', 'b', 'q', 'p') if shape is not None \
            else ('r', 't', 'a', 's', 'q', 'p')
        return {
            name: ParamVectorDesc(
                self.nblobs, title=titles[name], desc=descs[name],
                unit=units[name], default=defaults[name],
                **valid.get(name, {})
            ).with_column(ParamColumn(self.table, name))
            for name in names}

    def azimuthal_edges(
            self, r: np.ndarray, params: dict[str, np.ndarray]
    ) -> np.ndarray:
        """
        Return the azimuths at which the azimuthal means split the
        circles of the radii r around the blobs
        (see PTrait.azimuthal_edges): by the smaller scale of each, at
        the distance of its centre from each circle.
        """
        size = np.abs(params['s']) * np.minimum(1, np.abs(params['q']))
        shape = (len(r), self.nblobs)
        distance = np.abs(np.asarray(r, dtype=float)[:, None] - params['r'])
        return splits_around(
            r, np.broadcast_to(params['t'], shape),
            np.broadcast_to(size, shape), distance)


@dataclasses.dataclass(frozen=True)
class Harmonic(TraitOption):
    """
    The option order of a harmonic trait: the order m of its harmonic, a
    cos(m (theta - p)), whose pattern repeats every 360 / m degrees
    (order 0: axisymmetric).
    """
    order: int

    def dump(self) -> dict[str, Any]:
        return dict(order=self.order)

    def consts(self) -> tuple[float, ...]:
        return (self.order,)

    def params(self, nnodes: int, unit: str | None) -> dict[str, ParamDesc]:
        """
        Return the node-wise parameters of the harmonic: a, the
        amplitude, of the given unit (None for a density, whose
        component knows it), and p (but for order 0), the azimuth of a
        maximum.
        """
        params = dict(a=ParamVectorDesc(
            nnodes, title='Amplitude', desc='the amplitude of the harmonic',
            unit=unit, default=0))
        if self.order > 0:
            # The pattern repeats every 360 / m degrees: of a
            # bisymmetric flow (m = 2), p and p + 180 are the same
            params.update(p=ParamVectorDesc(
                nnodes, title='Phase', desc='the azimuth of a maximum',
                unit='deg', default=0, period=360 / self.order))
        return params
