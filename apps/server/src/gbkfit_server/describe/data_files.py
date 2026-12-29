"""
The files of data of a workspace: what their headers say of their
arrays, what a dataset of them needs given, and how they were prepared.
"""

import datetime
import functools
import os
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel

import gbkfit.grid
import gbkfit.io
import gbkfit.tasks.prep
import gbkfit.units
from gbkfit_server.errors import Invalid
from gbkfit_server.model import (
    Model,
    Options,
    Point,
    Problem,
    Problems,
    Quantity,
    Time,
    Unit,
)
from gbkfit_server.scene.axes import (
    KMS,
    Beam,
    Channels,
    SkyFrame,
    SpectralCoordinates,
)
from gbkfit_server.workspace.data import data_file
from gbkfit_server.workspace.reading import Reading
from gbkfit_server.workspace.workspace import Workspace

from .catalogue import readable_rest, rest_text


__all__ = [
    'ArrayInfo',
    'ArrayProblem',
    'ChannelVelocities',
    'DataArray',
    'DataFile',
    'DataFileRequest',
    'FileAxis',
    'PreparationRecord',
    'PreparedFiles',
    'describe_data',
    'describe_data_file',
    'prepared_files'
]


# How many descriptions of files of data are kept: the latest used
_DESCRIPTIONS = 64


class ArrayProblem(Problem):
    """
    A problem of an array of a file (see gbkfit's describe_fits): an
    error (a dataset of it refuses it) or a warning (it is read as FITS
    says, but may not be meant), the option of a dataset of it that
    fixes it (e.g. ['spectral', 'unit']; [] if none) and its message
    (e.g. "CUNIT3 'KMS' invalid").
    """


class ChannelVelocities(BaseModel):
    """
    The velocities of the first and last channels of a spectral axis
    (km/s), and their convention.
    """
    convention: Literal['radio', 'optical', 'relativistic', 'log']
    first: float
    last: float


class ArrayInfo(BaseModel):
    """
    An array of a file of data (e.g. an HDU of a FITS file), from its
    header: its index and name in the file, its shape and the types and
    units of its axes as written (CTYPE and CUNIT; '' none), in the
    order of the model (x, y, then the spectral axis), the unit of its
    values, the size of its pixels in that order (arcsec, and km/s along
    a velocity axis; the spatial ones alone while its spectral axis
    cannot be read, e.g. velocities of no convention or wavelengths
    without a rest; none if its header has no coordinates on the sky),
    the pixel (x, y; 0-based) that the model measures positions on the
    sky from (its reference pixel; none without coordinates), its beam
    (bmaj and bmin in arcsec, bpa in degrees; lists for a beam of each
    channel), the noise of its values that its header states (keyword
    RMS or NOISE), whether its header leaves it open whether its
    velocities are radio or optical, its problems, each at the option of
    a dataset of it that fixes it (see ArrayProblem), what its values
    are as errors, if its header states it ('sigma', 'variance' or
    'inverse_variance'; see gbkfit's HDUDescription.error_kind), or what
    those other than 0 mark as a mask ('valid' or 'invalid' values;
    see its mask_kind), and the rest of its spectral axis
    (e.g. '6562.8 Angstrom': its header's, RESTWAV or RESTFRQ, or that
    given; none if none, or while the axis cannot be read), and what the
    values of its spectral axis are, as GBKFIT reads them, the medium of
    its wavelengths (see gbkfit's spectral_quantity; none without one),
    the velocities of its channels (none while the axis cannot be read),
    the first and the last value of its spectral axis as its header
    writes them (see gbkfit's HDUDescription.spectral_values), and the
    names of its images, of an array of several of which a
    dataset takes one ('' for one without; none of an array of one, or
    of a cube; see gbkfit's HDUDescription.planes).
    """
    index: int
    name: str
    shape: list[int]
    axes: list[str]
    axis_units: list[str]
    unit: str | None
    step: list[float] | None
    rpix: list[float] | None = None
    beam: dict[str, float | list[float]] | None
    rms: float | None
    ambiguous_velocity: bool
    problems: list[ArrayProblem]
    holds: Literal['sigma', 'variance', 'inverse_variance'] | None = None
    marks: Literal['valid', 'invalid'] | None = None
    rest: str | None = None
    spectral_quantity: Literal['wavelength', 'frequency', 'velocity'] \
        | None = None
    spectral_medium: Literal['vacuum', 'air'] | None = None
    spectral_values: list[float] | None = None
    velocities: ChannelVelocities | None = None
    planes: list[str] = []


class PreparedFiles(Model):
    """The files that prep wrote of a file of data (see gbkfit)."""
    data: str
    error: str | None
    """null: not made."""
    mask: str | None
    footprint: str | None


class PreparationRecord(Model):
    """How files of data were prepared, by the server or elsewhere."""
    task: str
    options: Options
    """
    Those of the task, but where it wrote; their files are in the
    workspace.
    """
    files: tuple[PreparedFiles, ...]
    """One for each map."""
    time: Time


class DataFileRequest(Model):
    """A file of data to describe, as a dataset is to read it."""
    file: str
    reading: Reading = Reading()
    stated: tuple[str, ...] = ()
    """
    The options of the grid that the dataset states (e.g. 'step' or
    'spectral.rval'), which the headers need not have.
    """


class FileAxis(Model):
    """An axis, as a header writes it."""
    ctype: str
    """'': it does not say."""
    cunit: str
    """'': it does not say."""


class DataArray(Problems):
    """
    An array of a file of data (e.g. an HDU of FITS), from its header.
    Its problems are what a dataset of it refuses (errors) or reads
    though it may not be meant (warnings), each at the option of the
    dataset that mends it.
    """
    index: int
    """In the file."""
    name: str
    """In the file; '': it has none."""
    shape: tuple[int, ...]
    """
    In the order of numpy: channels, y, x, whatever that of the file;
    also of its axes of 1 pixel, which reading leaves out.
    """
    axes: tuple[FileAxis, ...]
    """In the order of the shape."""
    unit: Unit
    """That given, or that of the header, as it writes one not valid."""
    pixel_scale: Point | None
    """
    The size of its pixels on the sky (arcsec), also while `sky` cannot
    be known; null: the header does not say.
    """
    sky: SkyFrame | None
    """
    null: the header does not say, or its spectral axis needs something
    given first.
    """
    beam: Beam | None
    """null: the header has none, or one of each channel."""
    channel_beams: tuple[Beam, ...]
    """Those of the channels, if each has its own."""
    rms: float | None
    """The noise that the header states; null: none."""
    error_kind: gbkfit.io.ErrorKind | None
    """What its values are, as errors; null: the header does not say."""
    mask_kind: gbkfit.io.MaskKind | None
    """
    What its values but 0 mark, as a mask; null: the header does not
    say.
    """
    is_velocity_ambiguous: bool
    """Whether the header leaves open if they are radio or optical."""
    spectral: SpectralCoordinates | None
    """
    What the spectral axis is, in the unit given or as the header writes
    it ('': none); of an array without one, what velocities are in it.
    null: it is not known.
    """
    velocities: Channels | None
    """
    Those of its channels; null: it has none, or the spectral axis needs
    something given first.
    """
    header_range: tuple[float, float] | None
    """
    The first and the last value of the spectral axis, as the header
    writes them; null: it has none that can be read.
    """
    planes: tuple[str, ...]
    """
    The names of its images, of which a dataset takes one ('': without
    a name); none of one image, or of a cube.
    """


class DataFile(Model):
    """A file of data: its arrays, and how it was prepared."""
    file: str
    arrays: tuple[DataArray, ...]
    preparation: PreparationRecord | None
    """null: it has no record of one that this GBKFIT reads."""


def prepared_files(
        files: gbkfit.tasks.prep.PreparedFiles,
        name: Callable[[str], str] = str
) -> tuple[PreparedFiles, ...]:
    """
    Return the files that a task of prep wrote, as it returned them, by
    what names their paths: those of each map, or of the one array.
    """
    maps = files['file_d']
    nmaps = len(maps) if isinstance(maps, list) else 1

    def of(option: str, index: int) -> str | None:
        file = files.get(option)
        if isinstance(file, list):
            file = file[index]
        return None if file is None else name(file)

    return tuple(
        PreparedFiles(
            data=data, error=of('file_e', i), mask=of('file_m', i),
            footprint=of('file_f', i))
        for i in range(nmaps) if (data := of('file_d', i)) is not None)


def describe_data_file(
        workspace: Workspace, request: DataFileRequest) -> DataFile:
    """
    Describe a file of data from its headers: its arrays are not read.

    Raises
    ------
    NotFound
        If the file does not exist.
    Invalid
        If it is not a file of data that GBKFIT reads, or has no array
        (e.g. only tables).
    """
    file, reading = request.file, request.reading
    path = data_file(workspace, file)
    try:
        hdus = _description(
            path, os.stat(path).st_mtime_ns, reading.spectral.for_library(),
            reading.unit, request.stated, reading.plane)
    except OSError as e:
        raise Invalid(f"{file}: {str(e).removeprefix(f'{path}: ')}") from e
    if not hdus:
        raise Invalid("no image or cube in it")
    return DataFile(
        file=file,
        arrays=tuple(_array(hdu, reading, path, file) for hdu in hdus),
        preparation=_preparation_of(workspace, path))


def _array(
        hdu: gbkfit.io.HDUDescription, reading: Reading, path: str, file: str
) -> DataArray:
    """
    Return an array of a file, by its path and as the workspace names it
    (see DataArray).
    """
    coords, pixel_scale = hdu.coords, _pixel_scale(hdu)
    beams = _beams(hdu.beam)
    return DataArray(
        index=hdu.index, name=hdu.name, shape=hdu.shape[::-1],
        axes=tuple(
            FileAxis(ctype=ctype, cunit=cunit)
            for ctype, cunit in zip(
                hdu.axes[::-1], hdu.axis_units[::-1], strict=True)),
        unit=_readable_unit(hdu.unit),
        pixel_scale=pixel_scale,
        sky=None if coords is None or pixel_scale is None else SkyFrame(
            reference_pixel=(coords.rpix[0], coords.rpix[1]),
            pixel_scale=pixel_scale, rotation=coords.rota),
        beam=beams[0] if len(beams) == 1 else None,
        channel_beams=beams if len(beams) > 1 else (),
        rms=hdu.rms, error_kind=hdu.error_kind, mask_kind=hdu.mask_kind,
        is_velocity_ambiguous=hdu.ambiguous_velocity,
        spectral=_spectral(hdu, reading), velocities=_channels(hdu),
        header_range=hdu.spectral_values, planes=hdu.planes,
        problems=tuple(
            Problem(
                severity=problem.severity, path=tuple(problem.path),
                message=problem.message.replace(path, file))
            for problem in hdu.problems))


def _pixel_scale(hdu: gbkfit.io.HDUDescription) -> Point | None:
    """
    Return the size of the pixels of an array on the sky, if its header
    gives it and it has the two axes.
    """
    naxes = len(hdu.shape) - (hdu.spectral_quantity is not None)
    if hdu.sky_step is None or naxes < 2:
        return None
    return hdu.sky_step


def _beams(beam: gbkfit.io.Beam | None) -> tuple[Beam, ...]:
    """Return the beam of an array, or those of its channels."""
    if beam is None:
        return ()
    return tuple(
        Beam(bmaj=float(bmaj), bmin=float(bmin), bpa=float(bpa))
        for bmaj, bmin, bpa in zip(
            np.ravel(beam.bmaj), np.ravel(beam.bmin), np.ravel(beam.bpa),
            strict=True))


def _spectral(
        hdu: gbkfit.io.HDUDescription, reading: Reading
) -> SpectralCoordinates | None:
    """
    Return what the spectral axis of an array is, or what velocities are
    in one without (see DataArray).
    """
    known = None if hdu.coords is None else hdu.coords.spectral
    if hdu.spectral_quantity in ('wavelength', 'frequency'):
        return SpectralCoordinates(
            quantity=hdu.spectral_quantity, convention=None,
            unit=reading.spectral.unit or hdu.axis_units[-1],
            medium=hdu.spectral_medium,
            frame=None if known is None else known.frame,
            rest=None if known is None else _rest(known))
    if hdu.spectral_quantity == 'velocity':
        return _velocities(
            known, reading.spectral.unit or hdu.axis_units[-1])
    return None if known is None else _velocities(known, KMS)


def _channels(hdu: gbkfit.io.HDUDescription) -> Channels | None:
    """Return the velocities of the channels of an array, as read."""
    if hdu.coords is None or hdu.spectral_quantity is None:
        return None
    step, rpix, rval = (
        float(each[-1])
        for each in (hdu.coords.step, hdu.coords.rpix, hdu.coords.rval))
    nchannels = hdu.shape[-1]
    return Channels(
        **dict(_velocities(hdu.coords.spectral, KMS)),
        first=rval - rpix * step, last=rval + (nchannels - 1 - rpix) * step,
        width=step, nchannels=nchannels)


def _preparation_of(
        workspace: Workspace, path: str) -> PreparationRecord | None:
    """
    Return how a file (absolute) was prepared, from the record beside it
    (see gbkfit.tasks.prep.read_preparation), if it has one.
    """
    try:
        found = gbkfit.tasks.prep.read_preparation(path)
    except ValueError:
        # Of a newer version
        return None
    if found is None:
        return None
    found = found.with_paths(workspace.relative)
    return PreparationRecord(
        task=found.task, options=found.options,
        files=prepared_files(found.files),
        time=datetime.datetime.fromisoformat(found.created))


def describe_data(
        workspace: Workspace, relative: str,
        spectral: gbkfit.io.SpectralReading = gbkfit.io.SpectralReading(),
        unit: str | None = None, stated: Sequence[str] = (),
        plane: int | None = None
) -> list[dict[str, Any]]:
    """
    Describe a file of data from its headers
    (see gbkfit.io.describe_fits), with its spectral axis read as
    given where its headers do not say (see SpectralReading), the
    unit of its values, which replaces BUNIT, the options of the
    grid that a dataset of it states (stated, e.g. 'rpix'), and the
    image to describe of its arrays of several (plane), if given:
    each of its arrays (its index, name, shape and axes, in the
    order of the model, unit, the names of its images, of an array
    of several, see gbkfit.io.HDUDescription.planes, the size of its
    pixels in that order (only the spatial ones while its spectral
    axis cannot be read: velocities of no convention, or wavelengths
    without a rest), beam, the noise its header states, whether its
    velocities are ambiguous, problems, the rest of its spectral
    axis as text, if any, the velocities of its channels, and what
    the values of that axis are, see gbkfit.io.spectral_quantity).

    Raises
    ------
    NotFound
        If the file does not exist.
    Invalid
        If it is not a file of data that GBKFIT reads, or has no
        arrays (e.g. only tables).
    """
    path = data_file(workspace, relative)
    try:
        hdus = _description(
            path, os.stat(path).st_mtime_ns, spectral, unit,
            tuple(stated), plane)
    except OSError as e:
        raise Invalid(
            f"{relative}: {str(e).removeprefix(f'{path}: ')}") from e
    if not hdus:
        raise Invalid("no image or cube in it")
    return [
        dict(index=hdu.index, name=hdu.name, shape=list(hdu.shape),
             axes=list(hdu.axes), axis_units=list(hdu.axis_units),
             unit=_readable_unit(hdu.unit), planes=list(hdu.planes),
             # Of all axes, or of those on the sky alone while
             # the spectral one cannot be read
             step=None if hdu.sky_step is None
             else [float(step) for step in (
                 hdu.sky_step if hdu.coords is None
                 else hdu.coords.step)],
             # The pixel the model measures x and y from: 0-based
             rpix=None if hdu.coords is None
             else [float(r) for r in hdu.coords.rpix[:2]],
             beam=None if hdu.beam is None else dict(
                 bmaj=np.asarray(hdu.beam.bmaj).tolist(),
                 bmin=np.asarray(hdu.beam.bmin).tolist(),
                 bpa=np.asarray(hdu.beam.bpa).tolist()),
             rms=hdu.rms, ambiguous_velocity=hdu.ambiguous_velocity,
             # The paths of files in the problems: in the
             # workspace
             problems=[
                 dict(severity=p.severity, path=p.path,
                      message=p.message.replace(path, relative))
                 for p in hdu.problems],
             holds=hdu.error_kind, marks=hdu.mask_kind,
             rest=_rest_text(hdu.coords),
             velocities=_velocities_of(hdu),
             spectral_quantity=hdu.spectral_quantity,
             spectral_values=hdu.spectral_values,
             spectral_medium=None if hdu.spectral_medium is None
             else hdu.spectral_medium.value)
        for hdu in hdus]


@functools.lru_cache(_DESCRIPTIONS)
def _description(
        path: str,
        changed: int,  # noqa: ARG001
        spectral: gbkfit.io.SpectralReading,
        unit: str | None, stated: tuple[str, ...], plane: int | None
) -> list[gbkfit.io.HDUDescription]:
    """
    Return the description of a file of data (see
    gbkfit.io.describe_fits), kept while the file does not change
    (changed: when it last did, st_mtime_ns): that of one of tens of
    arrays takes seconds, and each screen that shows it asks for it.
    """
    return gbkfit.io.describe_fits(
        path, spectral=spectral, unit=unit, stated=stated, plane=plane)


def _velocities(
        known: gbkfit.grid.SpectralCoords | None, unit: str
) -> SpectralCoordinates:
    """
    Return what velocities in a unit are, as far as it is known (None:
    nothing).
    """
    if known is None:
        return SpectralCoordinates(
            quantity='velocity', unit=unit, convention=None, medium=None,
            frame=None, rest=None)
    convention = gbkfit.grid.VelocityConvention.of(known).name()
    return SpectralCoordinates(
        quantity='velocity', unit=unit,
        convention=convention or gbkfit.grid.DopplerConvention.RELATIVISTIC,
        medium=known.medium, frame=known.frame, rest=_rest(known))


def _rest(known: gbkfit.grid.SpectralCoords) -> Quantity | None:
    """Return the rest of velocities, if it is known."""
    return None if known.rest is None else readable_rest(known.rest)


def _velocities_of(hdu: gbkfit.io.HDUDescription) -> dict[str, Any] | None:
    """
    Return the velocities of the first and last channels of an array
    (km/s), as read, and their convention; None if it has no spectral
    axis that can be read.
    """
    if hdu.coords is None or hdu.spectral_quantity is None:
        return None
    step, rpix, rval = (
        float(each[-1])
        for each in (hdu.coords.step, hdu.coords.rpix, hdu.coords.rval))
    convention = gbkfit.grid.VelocityConvention.of(hdu.coords.spectral)
    return dict(
        convention=(convention.name() or
                    gbkfit.grid.DopplerConvention.RELATIVISTIC).value,
        first=rval - rpix * step,
        last=rval + (hdu.shape[-1] - 1 - rpix) * step)


def _rest_text(coords: gbkfit.grid.Coords | None) -> str | None:
    """Return the text of the rest of world coordinates, if any."""
    if coords is None or coords.spectral is None \
            or coords.spectral.rest is None:
        return None
    return rest_text(coords.spectral.rest)


def _readable_unit(text: str | None) -> str | None:
    """
    Return the unit of the values of an array (BUNIT, as its header
    writes it, e.g. Jy/beam.km/s) as gbkfit writes it (e.g. Jy km
    beam-1 s-1), or as written if it is not a unit.
    """
    if text is None:
        return None
    try:
        return gbkfit.units.format_unit(gbkfit.units.parse_unit(text))
    except ValueError:
        return text
