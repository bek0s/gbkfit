"""
The files of data of a workspace: what their headers say of their
arrays, what a dataset of them needs given, and how they were prepared.
"""

import datetime
import functools
import os
from collections.abc import Callable

import numpy as np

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

from .catalogue import readable_rest


__all__ = [
    'DataArray',
    'DataFile',
    'DataFileRequest',
    'FileAxis',
    'PreparationRecord',
    'PreparedFiles',
    'describe_data_file',
    'prepared_files'
]


# How many descriptions of files of data are kept: the latest used
_DESCRIPTIONS = 64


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
