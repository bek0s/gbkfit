"""
The sources of cubes that are not models: an array of a data file, and a
dataset of a project.
"""

import contextlib
import time
from typing import Literal

import astropy.wcs
import astropy.wcs.utils
import numpy as np
from pydantic import Field

from gbkfit import prep
from gbkfit.config import ConfigError, user_problems
from gbkfit.dataset import Dataset, DatasetGrid
from gbkfit.io import (
    Beam,
    ErrorKind,
    coords_from_header,
    data_unit,
    header_beam,
    log_velocity_axis,
    read_header,
    read_oriented,
    spectral_points,
)
from gbkfit.units import AnyUnit, format_unit
from gbkfit_server.errors import Invalid, refusal
from gbkfit_server.files.states import FileStates
from gbkfit_server.model import Model, Unit
from gbkfit_server.scene.axes import KMS, SpectralAxis, velocity_axis
from gbkfit_server.workspace.data import data_file
from gbkfit_server.workspace.drafts import PieceOrOptions
from gbkfit_server.workspace.named_pieces import read_dataset
from gbkfit_server.workspace.reading import Reading
from gbkfit_server.workspace.workspace import Workspace

from .cubes import ArrayKind, Cube, Cubes
from .measures import correlation_of


__all__ = [
    'DataFileSource',
    'DatasetSource'
]


# The quantity of a spectral axis, and the unit in which the axis is
# shown, by the first four letters of its type in the header
_VELOCITY = 'velocity', KMS
_WAVELENGTH = 'wavelength', 'um'
_AXES = dict(
    VELO=_VELOCITY, VRAD=_VELOCITY, VOPT=_VELOCITY, FELO=_VELOCITY,
    FREQ=('frequency', 'GHz'), WAVE=_WAVELENGTH, AWAV=_WAVELENGTH)


class DataFileSource(Model):
    """An array of a data file."""
    kind: Literal['data-file'] = 'data-file'
    file: str
    """The path of the file in the workspace."""
    array: int = Field(0, ge=0)
    """The index of the array in the file, which is that of its HDU."""
    reading: Reading = Reading()
    error_kind: ErrorKind | None = None
    """
    The kind of the errors, if the array has errors. A sum of pixels is
    then the error of the sum. null if the array has no errors.
    """

    def read(self, workspace: Workspace) -> Cubes:
        """
        Read the array, in the orientation of the arrays of a model.

        The spectral axis is read as in a dataset. A dataset needs a
        rest for wavelengths and frequencies. If none is given here, the
        axis keeps its wavelengths or frequencies.

        Raises
        ------
        NotFound
            If the file does not exist.
        Invalid
            If the array cannot be read in this way, or if it is neither
            a cube nor a map.
        """
        path = data_file(workspace, self.file)
        since, reading = time.time_ns(), self.reading
        at = (path, self.array) if reading.plane is None \
            else (path, self.array, reading.plane)
        try:
            values, wcs = read_oriented(
                at, spectral=reading.spectral.for_library(),
                unit=reading.unit)
            unit = _unit_of(path, at, reading.unit)
        except ValueError as e:
            # The library can find several problems in the header and in
            # the reading. All of them are reported.
            problems = user_problems(e) or []
            raise Invalid('; '.join(
                p.message.removeprefix(f"{path}: ") for p in problems)
                or str(e)) from e
        except (OSError, IndexError, ConfigError) as e:
            raise refusal(
                e, f"cannot read the array {self.array} of {self.file}: "
                f"{e}") from e
        if values.ndim not in (2, 3):
            raise Invalid(
                f"the array {self.array} of {self.file} is neither a cube "
                f"nor a map: its shape is {values.shape}")
        cube = Cube(
            np.asarray(values, dtype=np.float32), unit,
            _axis_of_array(path, wcs, values.shape[0])
            if values.ndim == 3 else None, self.error_kind,
            None if self.error_kind is None
            else _correlation_of_array(path, at, wcs))
        return Cubes(
            self.model_dump_json(), {'array': {'data': cube}},
            FileStates.of([path], since), _scale_of_array(wcs))


class DatasetSource(Model):
    """
    A dataset. Its values are those that a fit uses, with the mask and
    the units of the dataset.
    """
    kind: Literal['dataset'] = 'dataset'
    project: str
    dataset: PieceOrOptions

    def read(self, workspace: Workspace) -> Cubes:
        """
        Read the values and the errors of each item of the dataset. They
        are NaN where a fit ignores the value, because the value is
        missing or masked, or because its error is not valid.

        Raises
        ------
        NotFound
            If the project does not exist.
        Invalid
            If the dataset cannot be read.
        """
        read = read_dataset(
            workspace.open_project(self.project), self.dataset)
        items = {}
        for name, data in read.dataset.items():
            values, errors = data.data(), data.error()
            if np.iscomplexobj(values):
                # Visibilities have no pixels
                continue
            unit = _unit_text(data.unit())
            axis = _axis_of_dataset(read.dataset) if values.ndim == 3 \
                else None
            kinds: dict[ArrayKind, Cube] = {
                'data': Cube(values, unit, axis)}
            if errors is not None:
                kinds['error'] = Cube(
                    errors, unit, axis, 'sigma',
                    correlation_of(read.dataset, name))
            items[name] = kinds
        return Cubes(
            self.model_dump_json(), items, read.files,
            _scale_of_dataset(read.dataset))


def _unit_of(
        path: str, at: tuple[str, int] | tuple[str, int, int],
        stated: str | None
) -> Unit:
    """
    Return the unit of the values of an array in a file. It is the unit
    `stated` by the user, or else the unit in the header. A unit that
    the library cannot read is returned as it is written in the header.
    """
    header = read_header(at)
    try:
        return _unit_text(data_unit(path, header, stated))
    except ValueError:
        return str(header['BUNIT']).strip()


def _unit_text(unit: AnyUnit | None) -> Unit:
    """Return a unit of the library as text; None if it is None."""
    return None if unit is None else format_unit(unit)


def _axis_of_array(
        path: str, wcs: astropy.wcs.WCS | None, nchannels: int
) -> SpectralAxis | None:
    """
    Return the spectral axis of a cube in a file. An axis of logarithmic
    wavelengths with a rest becomes an axis of velocities, as in a
    dataset. Return None if the world coordinates give no such axis.
    """
    if wcs is None or wcs.wcs.spec < 0:
        return None
    with contextlib.suppress(ValueError):
        # Without a rest, the axis keeps its wavelengths
        wcs = log_velocity_axis(path, wcs)[0]
    known = _AXES.get(str(wcs.wcs.ctype[wcs.wcs.spec])[:4])
    points = spectral_points(wcs, nchannels)
    if known is None or points is None:
        return None
    quantity, unit = known
    try:
        values = points.to(unit).value
    except ValueError:
        # The unit in the header does not fit the quantity of the axis
        return None
    return SpectralAxis(
        quantity=quantity, unit=unit, values=tuple(values.tolist()))


def _scale_of_array(wcs: astropy.wcs.WCS | None) -> float | None:
    """
    Return the size of the pixels of an array, in arcsec. Return None if
    the array has no coordinates on the sky.
    """
    if wcs is None or not wcs.has_celestial:
        return None
    # The celestial axes of astropy are in degrees
    return 3600 * float(
        astropy.wcs.utils.proj_plane_pixel_scales(wcs.celestial)[0])


def _correlation_of_array(
        path: str, at: tuple[str, int] | tuple[str, int, int],
        wcs: astropy.wcs.WCS | None
) -> np.ndarray | None:
    """
    Return the correlation of the noise of the pixels of an array in a
    file (see Cube). Return None if the header has no beam or no pixels
    on the sky, or if a model cannot have them.
    """
    if wcs is None or not wcs.has_celestial:
        return None
    try:
        beam = header_beam(read_header(at), path)
        if beam is not None and beam.spectral is not None:
            # The widest beam of the channels, as a fit counts its
            # pixels (see gbkfit.dataset.Dataset.beam_pixels)
            widest = np.argmax(beam.area())
            beam = Beam(*(np.asarray(axis)[widest] for axis in beam[:3]))
        coords = coords_from_header(path, wcs.celestial.to_header())
        return prep.sky_correlation(coords, beam)
    except ValueError:
        return None


def _axis_of_dataset(dataset: Dataset) -> SpectralAxis | None:
    """
    Return the spectral axis of a dataset. Return None if the dataset
    has no grid, or a grid without a spectral axis.
    """
    if not isinstance(dataset, DatasetGrid):
        return None
    grid = dataset.grid()
    return None if grid.spectral_axis is None \
        else velocity_axis(grid.centres(grid.spectral_axis))


def _scale_of_dataset(dataset: Dataset) -> float | None:
    """
    Return the size of the pixels of a dataset, in arcsec. Return None
    if the dataset has no pixels on the sky.
    """
    if not isinstance(dataset, DatasetGrid):
        return None
    grid = dataset.grid()
    return None if grid.spectral_axis == 0 else float(grid.coords.step[0])
