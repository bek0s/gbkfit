"""
The descriptions of files of data: what the headers say about the
arrays, what a dataset still has to give, and how the files were
prepared.
"""

import datetime
import functools
import os
from collections.abc import Callable

import numpy as np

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
    Time,
    Unit,
)
from gbkfit_server.scene.axes import (
    Beam,
    Channels,
    SkyFrame,
    SpectralCoordinates,
    readable_rest,
    velocities_of,
)
from gbkfit_server.workspace.data import data_file
from gbkfit_server.workspace.reading import Reading
from gbkfit_server.workspace.workspace import Workspace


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


# The number of descriptions of files that are kept, the last used first
_DESCRIPTIONS = 64


class PreparedFiles(Model):
    """
    The files that a prep task wrote from one map or cube (see
    gbkfit.tasks.prep).
    """
    data: str
    error: str | None
    """null if the task wrote no file of errors."""
    mask: str | None
    footprint: str | None

    def with_paths(self, change: Callable[[str], str]) -> PreparedFiles:
        """Return the files with each path changed by a function."""
        return PreparedFiles.model_validate({
            role: None if path is None else change(path)
            for role, path in self})


class PreparationRecord(Model):
    """How files of data were prepared, by this server or elsewhere."""
    task: str
    options: Options
    """
    The options of the task, without the options for the output. The
    paths of the files are relative to the workspace.
    """
    files: tuple[PreparedFiles, ...]
    """The files that the task wrote, for each map."""
    time: Time


class DataFileRequest(Model):
    """A file of data to describe, and how a dataset reads it."""
    file: str
    reading: Reading = Reading()
    stated: tuple[str, ...] = ()
    """
    The options of the grid that the dataset itself gives, e.g. 'step'
    or 'spectral.rval'. It is no problem if the header lacks these.
    """


class FileAxis(Model):
    """An axis, as the header of the file writes it."""
    ctype: str
    """Empty if the header does not have it."""
    cunit: str
    """Empty if the header does not have it."""


class DataArray(Problems):
    """
    An array of a file of data, e.g. an HDU of a FITS file, as its
    header describes it.

    An error in `problems` stops a dataset from reading the array. With
    a warning, the dataset reads the array, but perhaps not as intended.
    The path of a problem is the option of the dataset that solves it.
    """
    index: int
    """The position of the array in the file, from 0."""
    name: str
    """The name of the array in the file; empty if it has none."""
    shape: tuple[int, ...]
    """
    The number of pixels along each axis, in the order channels, y, x.
    It includes axes of 1 pixel, which a dataset leaves out.
    """
    axes: tuple[FileAxis, ...]
    """The axes, in the order of `shape`."""
    unit: Unit
    """
    The unit of the request, or else the unit in the header. A unit that
    GBKFIT does not know is given as the header writes it.
    """
    pixel_scale: Point | None
    """
    The size of a pixel on the sky (arcsec); null if the header does not
    give it. It can be known when `sky` is not.
    """
    sky: SkyFrame | None
    """
    null if the header does not describe the sky, or if the dataset
    first has to give an option for the spectral axis.
    """
    beam: Beam | None
    """
    null if the header has no beam, or has a beam for each channel (see
    `channel_beams`).
    """
    channel_beams: tuple[Beam, ...]
    """
    The beam of each channel; empty if all channels have the same beam.
    """
    rms: float | None
    """The noise that the header states; null if it states none."""
    error_kind: gbkfit.io.ErrorKind | None
    """
    What the values are if the array holds errors, e.g. variances; null
    if the header does not say.
    """
    mask_kind: gbkfit.io.MaskKind | None
    """
    What the values other than 0 mark if the array is a mask; null if
    the header does not say.
    """
    is_velocity_ambiguous: bool
    """
    Whether the header leaves open if the velocities are in the radio or
    in the optical convention.
    """
    spectral: SpectralCoordinates | None
    """
    The coordinates of the spectral axis, in the unit of the request or
    else of the header (empty if there is none). An array without a
    spectral axis has the coordinates of the velocities in its values.
    null if they are not known.
    """
    velocities: Channels | None
    """
    The velocities of the channels; null if the array has no spectral
    axis, or if the dataset first has to give an option for this axis.
    """
    header_range: tuple[float, float] | None
    """
    The first and the last value of the spectral axis, as the header
    gives them; null if the header has no spectral axis that can be
    read.
    """
    planes: tuple[str, ...]
    """
    The names of the images in the array, if a dataset has to choose one
    of them. The name is empty for an image without a name. The list is
    empty for a single image and for a cube.
    """


class DataFile(Model):
    """A file of data: its arrays, and how it was prepared."""
    file: str
    arrays: tuple[DataArray, ...]
    preparation: PreparationRecord | None
    """
    null if the file has no record of a preparation, or if a newer
    GBKFIT wrote the record.
    """


def prepared_files(
        files: gbkfit.tasks.prep.PreparedFiles,
        name: Callable[[str], str] = str
) -> tuple[PreparedFiles, ...]:
    """
    Return the files that a prep task wrote, for each map.

    Parameters
    ----------
    files : gbkfit.tasks.prep.PreparedFiles
        The files, as the task returns them.
    name : callable, optional
        The function that makes the path in the result from the path of
        a file. The default keeps the path.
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
    Describe a file of data from its headers, without reading the
    arrays.

    Raises
    ------
    NotFound
        If the file does not exist.
    Invalid
        If GBKFIT cannot read the file, or the file has no array (e.g.
        only tables).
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
    Return the description of an array.

    Parameters
    ----------
    hdu : HDUDescription
        The description of the array by the library.
    reading : Reading
        How the dataset reads the file.
    path : str
        The absolute path of the file.
    file : str
        The path of the file in the workspace, for the messages.
    """
    coords, pixel_scale = hdu.coords, _pixel_scale(hdu)
    beams = _beams(hdu.beam)
    return DataArray(
        index=hdu.index, name=hdu.name, shape=hdu.shape[::-1],
        axes=tuple(
            FileAxis(ctype=ctype, cunit=cunit)
            for ctype, cunit in zip(
                hdu.axes[::-1], hdu.axis_units[::-1], strict=True)),
        unit=None if hdu.unit is None else _readable_unit(hdu.unit),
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
    Return the size of a pixel of an array on the sky; None if the
    header does not give it, or if the array has no two axes on the sky.
    """
    naxes = len(hdu.shape) - (hdu.spectral_quantity is not None)
    if hdu.sky_step is None or naxes < 2:
        return None
    return hdu.sky_step


def _beams(beam: gbkfit.io.Beam | None) -> tuple[Beam, ...]:
    """Return the beam of an array, or the beam of each channel."""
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
    Return the coordinates of the spectral axis of an array, or of the
    velocities in its values (see DataArray).
    """
    def unit() -> str:
        return _readable_unit(reading.spectral.unit or hdu.axis_units[-1])
    known = None if hdu.coords is None else hdu.coords.spectral
    if hdu.spectral_quantity in ('wavelength', 'frequency'):
        return SpectralCoordinates(
            quantity=hdu.spectral_quantity, convention=None, unit=unit(),
            medium=hdu.spectral_medium,
            frame=None if known is None else known.frame,
            rest=None if known is None or known.rest is None
            else readable_rest(known.rest))
    if hdu.spectral_quantity == 'velocity':
        return velocities_of(known, unit())
    return None if known is None else velocities_of(known)


def _channels(hdu: gbkfit.io.HDUDescription) -> Channels | None:
    """Return the velocities of the channels of an array."""
    if hdu.coords is None or hdu.spectral_quantity is None:
        return None
    step, rpix, rval = (
        float(each[-1])
        for each in (hdu.coords.step, hdu.coords.rpix, hdu.coords.rval))
    nchannels = hdu.shape[-1]
    return Channels(
        **dict(velocities_of(hdu.coords.spectral)),
        first=rval - rpix * step, last=rval + (nchannels - 1 - rpix) * step,
        width=step, nchannels=nchannels)


def _preparation_of(
        workspace: Workspace, path: str) -> PreparationRecord | None:
    """
    Return how a file was prepared, from the record beside the file;
    None if there is no record that this version reads (see
    gbkfit.tasks.prep.read_preparation).

    Parameters
    ----------
    workspace : Workspace
        The workspace. The paths in the result are relative to it.
    path : str
        The absolute path of the file.
    """
    try:
        found = gbkfit.tasks.prep.read_preparation(path)
    except ValueError:
        # A newer GBKFIT wrote the record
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
    Return the descriptions of the arrays of a file (see
    gbkfit.io.describe_fits).

    A file with tens of arrays takes seconds, and several screens ask
    for it. The descriptions are therefore kept until the file changes.

    Parameters
    ----------
    path : str
        The absolute path of the file.
    changed : int
        When the file last changed (st_mtime_ns). It is only a part of
        the key of the cache.
    spectral, unit, stated, plane
        See gbkfit.io.describe_fits.
    """
    return gbkfit.io.describe_fits(
        path, spectral=spectral, unit=unit, stated=stated, plane=plane)


def _readable_unit(text: str) -> str:
    """
    Return a unit of a header in the form that GBKFIT writes, e.g. 'Jy
    km beam-1 s-1' for 'Jy/beam.km/s'. Return a text that is no unit
    unchanged.
    """
    try:
        return gbkfit.units.format_unit(gbkfit.units.parse_unit(text))
    except ValueError:
        return text
