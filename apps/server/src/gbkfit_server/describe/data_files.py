"""
The files of data of a workspace: what their headers say of their
arrays, and what a dataset of them needs given.
"""

import functools
import os
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Literal, cast

import numpy as np
from pydantic import BaseModel

import gbkfit.grid
import gbkfit.io
import gbkfit.tasks.prep
import gbkfit.units
from gbkfit_server.errors import Invalid, NotFound
from gbkfit_server.model import Model, Problem
from gbkfit_server.workspace.workspace import DATA_FILES, Workspace

from .catalogue import rest_text


__all__ = [
    'ArrayInfo',
    'ArrayProblem',
    'ChannelVelocities',
    'HeaderInfo',
    'PreparedFiles',
    'describe_data',
    'prepared_files',
    'read_header'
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


class HeaderInfo(BaseModel):
    """
    The header of an array (an HDU) of a file of data, as it is in the
    file: its cards, as lines of text.
    """
    cards: list[str]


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
    path = workspace.file(relative)
    if not path.lower().endswith(DATA_FILES):
        raise Invalid(
            f"'{relative}' is not a file of data that GBKFIT reads: "
            f"FITS ({', '.join(DATA_FILES)})")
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
             velocities=_velocities(hdu),
             spectral_quantity=hdu.spectral_quantity,
             spectral_values=hdu.spectral_values,
             spectral_medium=None if hdu.spectral_medium is None
             else hdu.spectral_medium.value)
        for hdu in hdus]


def read_header(
        workspace: Workspace, relative: str, hdu: int | str | None = None
) -> list[str]:
    """
    Return the header of an HDU of a file of data as it is in the
    file: its cards, as lines of text (their spaces at the end left
    out; the END card too). The HDU is that given, by its index
    (also as text, e.g. '1') or its name (EXTNAME), or by default
    the first with data (else the first).

    Raises
    ------
    NotFound
        If the file, or its HDU, does not exist.
    Invalid
        If it is not a file of data that GBKFIT reads.
    """
    path = workspace.file(relative)
    if not path.lower().endswith(DATA_FILES):
        raise Invalid(
            f"'{relative}' is not a file of data that GBKFIT reads: "
            f"FITS ({', '.join(DATA_FILES)})")
    if isinstance(hdu, str) and hdu.isdigit():
        hdu = int(hdu)
    try:
        with gbkfit.io.open_fits(path) as hdus:
            found: Any
            if hdu is None:
                found = next((
                    each for each in cast(Iterable[Any], hdus)
                    if each.is_image and each.header.get('NAXIS', 0)),
                    hdus[0])
            else:
                try:
                    found = hdus[hdu]
                except (IndexError, KeyError):
                    raise NotFound(
                        f"{relative}: HDU {hdu!r} missing") from None
            return [str(card).rstrip() for card in found.header.cards]
    except OSError as e:
        raise Invalid(
            f"{relative}: {str(e).removeprefix(f'{path}: ')}") from e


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


def _velocities(hdu: gbkfit.io.HDUDescription) -> dict[str, Any] | None:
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
