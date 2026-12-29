"""
What can be looked at that is no model: an array of a file of data, and
a dataset of a project (see DataSource).
"""

import contextlib
import time
from typing import Annotated, Literal

import astropy.wcs
import astropy.wcs.utils
import numpy as np
from pydantic import Field

from gbkfit.config import ConfigError, user_problems
from gbkfit.dataset import Dataset, DatasetGrid
from gbkfit.io import (
    ErrorKind,
    data_unit,
    log_velocity_axis,
    read_header,
    read_oriented,
    spectral_points,
)
from gbkfit.units import AnyUnit, format_unit
from gbkfit_server.errors import Invalid, refusal
from gbkfit_server.model import Model, Unit
from gbkfit_server.scene.axes import KMS, SpectralAxis, velocity_axis
from gbkfit_server.workspace.drafts import PieceOrOptions
from gbkfit_server.workspace.file_states import FileStates
from gbkfit_server.workspace.reader import read_dataset
from gbkfit_server.workspace.reading import Reading
from gbkfit_server.workspace.workspace import Workspace

from .cubes import ArrayKind, Cube, Cubes


__all__ = [
    'DataFileSource',
    'DataSource',
    'DatasetSource'
]


# What the spectral axes of files are of, and the unit they are seen in,
# by the first four letters of their types
_VELOCITY = 'velocity', KMS
_WAVELENGTH = 'wavelength', 'um'
_AXES = dict(
    VELO=_VELOCITY, VRAD=_VELOCITY, VOPT=_VELOCITY, FELO=_VELOCITY,
    FREQ=('frequency', 'GHz'), WAVE=_WAVELENGTH, AWAV=_WAVELENGTH)


class DataFileSource(Model):
    """An array of a file of data."""
    kind: Literal['data-file'] = 'data-file'
    file: str
    """In the workspace."""
    array: int = Field(0, ge=0)
    """Its index in the file (that of its HDU)."""
    reading: Reading = Reading()
    error_kind: ErrorKind | None = None
    """
    Of errors, what they are; the sum of its pixels is then the error of
    their sum.
    """

    def read(self, workspace: Workspace) -> Cubes:
        """
        Return the cube of the array: in the orientation of the model,
        its spectral axis as a dataset of it reads it, but one of
        wavelengths or frequencies as it is if no rest is given.

        Raises
        ------
        NotFound
            If the file does not exist.
        Invalid
            If the array cannot be read so, or is neither a cube nor a
            map.
        """
        path = workspace.file(self.file)
        since, reading = time.time_ns(), self.reading
        at = (path, self.array) if reading.plane is None \
            else (path, self.array, reading.plane)
        try:
            values, wcs = read_oriented(
                at, spectral=reading.spectral.for_library(),
                unit=reading.unit)
            unit = _unit_of(path, at, reading.unit)
        except ValueError as e:
            # What the library says of the header or of the reading,
            # each problem of several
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
            _spectral_axis(path, wcs, values.shape[0])
            if values.ndim == 3 else None, self.error_kind)
        return Cubes(
            self.model_dump_json(), {'array': {'data': cube}},
            FileStates.of([path], since), _pixel_scale_of(wcs))


class DatasetSource(Model):
    """A dataset as a fit has it: masked, in its units."""
    kind: Literal['dataset'] = 'dataset'
    project: str
    dataset: PieceOrOptions

    def read(self, workspace: Workspace) -> Cubes:
        """
        Return the cubes of the items of the dataset: their values and
        their errors, NaN where a value is left out (missing, masked, or
        of an error that is not one).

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
                # Visibilities are in no pixels
                continue
            unit = _unit_text(data.unit())
            axis = _axis_of_dataset(read.dataset) if values.ndim == 3 \
                else None
            kinds: dict[ArrayKind, Cube] = {
                'data': Cube(values, unit, axis)}
            if errors is not None:
                kinds['error'] = Cube(errors, unit, axis, 'sigma')
            items[name] = kinds
        return Cubes(
            self.model_dump_json(), items, read.files,
            _pixel_scale(read.dataset))


type DataSource = Annotated[
    DataFileSource | DatasetSource, Field(discriminator='kind')]


def _unit_of(
        path: str, at: tuple[str, int] | tuple[str, int, int],
        stated: str | None
) -> Unit:
    """
    Return the unit of the values of an array of a file: that stated, or
    that of its header, as it writes it if it is not one.
    """
    header = read_header(at)
    try:
        return _unit_text(data_unit(path, header, stated))
    except ValueError:
        return str(header['BUNIT']).strip()


def _unit_text(unit: AnyUnit | None) -> Unit:
    """Return a unit of the library as text, if it is known."""
    return None if unit is None else format_unit(unit)


def _spectral_axis(
        path: str, wcs: astropy.wcs.WCS | None, nchannels: int
) -> SpectralAxis | None:
    """
    Return the spectral axis of the cube of a file, if its world
    coordinates give one: of velocities, of one of logarithmic
    wavelengths with a rest, as a dataset takes it.
    """
    if wcs is None or wcs.wcs.spec < 0:
        return None
    with contextlib.suppress(ValueError):
        # Without a rest, it stays one of wavelengths
        wcs = log_velocity_axis(path, wcs)[0]
    known = _AXES.get(str(wcs.wcs.ctype[wcs.wcs.spec])[:4])
    points = spectral_points(wcs, nchannels)
    if known is None or points is None:
        return None
    quantity, unit = known
    try:
        values = points.to(unit).value
    except ValueError:
        # Of a unit that is not one of what it is of
        return None
    return SpectralAxis(
        quantity=quantity, unit=unit, values=tuple(values.tolist()))


def _pixel_scale_of(wcs: astropy.wcs.WCS | None) -> float | None:
    """Return the size of the pixels of an array (arcsec), if known."""
    if wcs is None or not wcs.has_celestial:
        return None
    # In degrees, the unit of the celestial axes of astropy
    return 3600 * float(
        astropy.wcs.utils.proj_plane_pixel_scales(wcs.celestial)[0])


def _axis_of_dataset(dataset: Dataset) -> SpectralAxis | None:
    """Return the spectral axis of a dataset, if its grid has one."""
    if not isinstance(dataset, DatasetGrid):
        return None
    grid = dataset.grid()
    return None if grid.spectral_axis is None \
        else velocity_axis(grid.centres(grid.spectral_axis))


def _pixel_scale(dataset: Dataset) -> float | None:
    """Return the size of the pixels of a dataset (arcsec), if any."""
    if not isinstance(dataset, DatasetGrid):
        return None
    grid = dataset.grid()
    return None if grid.spectral_axis == 0 else float(grid.coords.step[0])
