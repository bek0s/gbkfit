"""
What views answer (see cut): what is said of each, whose arrays follow
(see gbkfit_server.arrays).
"""

from typing import Annotated, Literal

from pydantic import Field

from gbkfit_server.arrays import Arrays
from gbkfit_server.model import Model, Quantity, Series, Unit
from gbkfit_server.scene.axes import SpectralAxis

from .cubes import ArrayKind
from .requests import LightKind, MomentName


__all__ = [
    'PV',
    'MaskKind',
    'MomentMap',
    'MomentsView',
    'PVView',
    'Plane',
    'PlanesView',
    'ProfilesView',
    'RefusedView',
    'SpectraView',
    'Spectrum',
    'ViewAnswer',
    'Views'
]


type MaskKind = Literal['signal', 'data', 'none']


class Plane(Model):
    """A channel of a cube, or a map."""
    kind: ArrayKind
    array: str
    """Its name among the arrays; (ny, nx)."""
    unit: Unit
    display_range: tuple[float, float] | None
    """For the colours of the whole cube; null: none for its kind."""
    data_range: tuple[float, float] | None
    """The least and the greatest of the cube; null: it has no value."""


class PlanesView(Model):
    """The same channel of the cubes of an item, or its maps."""
    view: Literal['planes'] = 'planes'
    channel: int
    """From 0."""
    nchannels: int
    position: Quantity | None
    """Of the channel, along the spectral axis; null: not known."""
    planes: tuple[Plane, ...]


class Spectrum(Model):
    """Values along the spectral axis."""
    kind: ArrayKind
    unit: Unit
    values: Series


class SpectraView(Model):
    """The spectra of a pixel, or summed over a region."""
    view: Literal['spectra'] = 'spectra'
    spectral_axis: SpectralAxis | None
    """null: not known."""
    reduction: Literal['pixel', 'sum']
    npixels: int
    """That a sum is over; its unit is that of a pixel."""
    spectra: tuple[Spectrum, ...]


class ProfilesView(Model):
    """The spectra summed over the pixels where the data have signal."""
    view: Literal['profiles'] = 'profiles'
    spectral_axis: SpectralAxis | None
    """null: not known."""
    npixels: int
    """That the sums are over; their unit is that of a pixel."""
    spectra: tuple[Spectrum, ...]


class MomentMap(Model):
    """A map of a moment of the lines of a cube."""
    kind: LightKind
    name: MomentName
    array: str
    """
    The name of the array, whose shape is (ny, nx); (1, regions) for the
    spectra of regions.
    """
    unit: Unit


class MomentsView(Model):
    """Moment maps, and all that made them so."""
    view: Literal['moments'] = 'moments'
    maps: tuple[MomentMap, ...]
    mask: MaskKind
    """
    The voxels they are of: grown from seeds of signal; all those with a
    value in the data, which are their signal alone; or all, e.g. of a
    model without data.
    """
    seed_snr: float
    grown_to_snr: float
    """
    The signal-to-noise ratio to which the mask grew from its seeds;
    `seed_snr` for regions, whose mask does not grow.
    """
    noise: Literal['given', 'measured'] | None
    """How that of the data is known; null: it was not needed."""
    line: str | None
    channels: tuple[int, int]
    """The first and the last, from 0."""


class PV(Model):
    """A position-velocity diagram of a cube."""
    kind: ArrayKind
    array: str
    """Its name among the arrays; (channels, positions)."""
    unit: Unit


class PVView(Model):
    """Position-velocity diagrams along one slit."""
    view: Literal['pv'] = 'pv'
    positions: tuple[float, ...]
    """Pixels from the centre, positive towards the angle."""
    pixel_scale: float | None
    """arcsec; null: not known."""
    spectral_axis: SpectralAxis | None
    """null: not known."""
    diagrams: tuple[PV, ...]


class RefusedView(Model):
    """A view that cannot be made: the others of its call are."""
    view: Literal['refused'] = 'refused'
    problem: str


type ViewAnswer = Annotated[
    PlanesView | SpectraView | ProfilesView | MomentsView | PVView
    | RefusedView, Field(discriminator='view')]


class Views(Arrays):
    """
    The views asked for, in their order; the names of the arrays of the
    first begin with `0/`.
    """
    revision: str
    """
    Of what was asked for and the files read: another one than before,
    and a file has changed.
    """
    views: tuple[ViewAnswer, ...]
