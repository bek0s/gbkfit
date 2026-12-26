"""
The prep task: prepare data files for the datasets of gbkfit
(see gbkfit.prep), and write the tables of the PSFs and LSFs of
instruments. The prepared files of data are named by their role, after
the input of the data: prep_<name>.fits, prep_<name>_error.fits and
prep_<name>_mask.fits, in the output directory (output_dir; if it
exists, if_exists says what to do: fail, write into it with
'overwrite', the default, or into a new one with a numeric suffix with
'unique', e.g. output_2). The input of a FITS file and an HDU is named
with its HDU (e.g. prep_cube_SCI.fits). Two inputs of one name (e.g. in
two directories) are an error. Each task returns the files it wrote:
those of data by the options of their inputs (see PreparedFiles), and a
table its path.

The tasks of prep of data record how they prepared their files: beside
each prepared file of data, a record of its task, its options and the
files it wrote (prep_<name>.json, see Preparation), and the task and
its options in the HISTORY of each file written, as the pipelines of
CASA and ESO write theirs.
"""

import collections.abc
import dataclasses
import datetime
import json
import logging
import os
import typing
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, TypeAlias

import astropy.table
import astropy.units
import numpy as np
import numpy.typing as npt
from astropy.io import fits

import gbkfit.units
from gbkfit import __version__
from gbkfit.config import (
    ConfigError, DataFile, FilePath, InputError, config_form, config_path,
    config_text, dump_data_file, option_types, parse_options,
    split_data_file, union_members, with_files)
from gbkfit.instrument import psf_parser
from gbkfit.io import (
    ErrorKind, MaskKind, SpectralReading, casa_beam_table, read_column,
    read_header, read_table, spectra_header, write_image)
import gbkfit.moments
import gbkfit.outputs
from gbkfit import prep
from gbkfit.prep import FitsArrays
from gbkfit.tasks._runner import task_function
from gbkfit.utils import pathutils


__all__ = [
    'PREPARATION_FORMAT',
    'PREPARATION_VERSION',
    'DataType',
    'Preparation',
    'PreparedFiles',
    'prep_gauss_hermite_moments',
    'prep_lsf_kmos3d',
    'prep_lsf_muse',
    'prep_lsf_resolving_power',
    'prep_pixel_brightness',
    'prep_pixel_moments',
    'prep_pixel_spectra',
    'prep_psf_casa_beams',
    'prep_psf_kmos3d',
    'prep_psf_muse',
    'prep_region_moments',
    'prep_region_spectra',
    'prep_slit_spectra',
    'preparation_path',
    'read_preparation',
    'write_preparation'
]


_log = logging.getLogger(__name__)

# The files that a task of prep of data wrote, by the options of the
# inputs they were prepared from (e.g. file_e, the errors; also when the
# task made them); of moment maps, a list, one for each map (None for a
# map without); and the map of the valid pixels of the bins of
# prep_region_spectra by the option of the bins that takes it, valid
PreparedFiles: TypeAlias = dict[str, FilePath | list[FilePath | None]]

# A region of interest: of each axis, its first pixel and its last + 1
_Range: TypeAlias = Sequence[int]

# The options of the tasks that fix the errors of reading files, by the
# options of a dataset that gbkfit.io puts them at; the others are
# named alike (e.g. unit, and those of spectral)
_TASK_OPTIONS = {('footprint',): 'file_f'}

# The options of how the spectral axis of data is read (see spectral of
# the tasks): those of SpectralReading
_SPECTRAL_OPTIONS = tuple(
    field.name for field in dataclasses.fields(SpectralReading))

# The types of the values of the prepared files of data
DataType: TypeAlias = Literal['float32', 'float64']

# The name and the version of the format of the records of preparations
# (see Preparation)
PREPARATION_FORMAT = 'gbkfit-prep'
PREPARATION_VERSION = 1

# The options of the tasks of where they write, which the place of the
# record of a preparation says
_WHERE = ('output_dir', 'if_exists')


@dataclasses.dataclass(frozen=True)
class Preparation:
    """
    How files of data were prepared: the task of prep, its options but
    where it wrote (output_dir and if_exists), the files it wrote, when
    and by which version of gbkfit. Each task of prep of data records
    it beside each file of data it writes (see write_preparation).

    Attributes
    ----------
    task : str
        The task (e.g. 'prep_pixel_spectra').
    options : dict
        Its options, as a configuration gives them (its files of data as
        filenames or {file, hdu}, see dump_data_file).
    files : PreparedFiles
        The files it wrote.
    created : str
        When (UTC, ISO 8601).
    gbkfit_version : str
        The version of gbkfit.
    """
    task: str
    options: dict[str, Any]
    files: PreparedFiles
    created: str
    gbkfit_version: str

    def with_paths(self, change: Callable[[str], str]) -> 'Preparation':
        """
        Return it with the paths of the files of its options and of the
        files it wrote changed (e.g. made absolute, or of files moved).
        """
        # (a record of an older gbkfit may have options that the task
        # no longer takes: they are kept as they are)
        types = option_types(task_function(self.task))
        return dataclasses.replace(
            self,
            options={
                key: with_files(value, types.get(key), change)
                for key, value in self.options.items()},
            files=with_files(self.files, PreparedFiles, change))


def preparation_path(file: str) -> str:
    """
    Return the file of the record of how a file of data was prepared
    (see Preparation): beside it, of its name with the extension .json
    (e.g. prep_cube.json of prep_cube.fits).

    Parameters
    ----------
    file : str
        The file of data.

    Returns
    -------
    str
        The file of its record.
    """
    return os.path.splitext(file)[0] + '.json'


def read_preparation(file: str) -> Preparation | None:
    """
    Return how a file of data was prepared, from its record
    (see preparation_path), with absolute paths.

    Parameters
    ----------
    file : str
        The file of data.

    Returns
    -------
    Preparation or None
        How it was prepared; None if it has no record (or the file of
        one is not a record of gbkfit).

    Raises
    ------
    ValueError
        If the record is of a newer version of the format.
    """
    path = preparation_path(os.path.abspath(file))
    try:
        record = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) \
            or record.get('format') != PREPARATION_FORMAT:
        return None
    if record['version'] > PREPARATION_VERSION:
        raise ValueError(
            f"{path} is of version {record['version']} of the format of the "
            f"records of preparations, newer than this gbkfit reads "
            f"({PREPARATION_VERSION})")
    folder = os.path.dirname(path)
    preparation = Preparation(
        record['task'], record['options'], record['files'],
        record['created'], record['gbkfit_version'])
    return preparation.with_paths(
        lambda name: os.path.normpath(os.path.join(folder, name)))


def write_preparation(preparation: Preparation) -> None:
    """
    Write the record of a preparation beside each file of data it wrote
    (see preparation_path), atomically, with its paths relative to that
    file, so that it follows the files as they move.

    Parameters
    ----------
    preparation : Preparation
        The preparation, with absolute paths.
    """
    data = preparation.files['file_d']
    for file in [data] if isinstance(data, str) else data:
        folder = os.path.dirname(file)
        relative = preparation.with_paths(
            lambda name: Path(os.path.relpath(name, folder)).as_posix())
        record = dict(
            format=PREPARATION_FORMAT, version=PREPARATION_VERSION,
            **dataclasses.asdict(relative))
        # (values of no form in JSON, e.g. a rest as a Quantity, as
        # their text, which their options read)
        text = json.dumps(record, indent=1, ensure_ascii=False, default=str)
        pathutils.write_atomic(
            preparation_path(file),
            lambda f: Path(f).write_text(text + '\n', encoding='utf-8'))


def prep_pixel_brightness(
        file_d: DataFile,
        file_e: DataFile | None,
        file_m: DataFile | None,
        *,
        roi_spat: _Range | None,
        clip_min: float | None,
        clip_max: float | None,
        ccl_lcount: int | None,
        ccl_pcount: int | None,
        ccl_lratio: float | None,
        sclip_sigma: float | None,
        sclip_iters: int | None = 5,
        minify: bool,
        nanpad: int | None,
        dtype: DataType,
        output_dir: str = '.',
        if_exists: gbkfit.outputs.IfExists = 'overwrite',
        error_kind: ErrorKind = 'sigma',
        mask_kind: MaskKind = 'valid',
        add_noise: float | None = None,
        seed: int | None = None,
        unit: str | None = None,
        file_f: DataFile | None = None
) -> PreparedFiles:
    """
    Prepare an image (pixel_brightness): crop it to a region (roi_spat:
    x from, x to, y from, y to), add noise to it (add_noise: the
    dispersion of Gaussian noise, e.g. of a simulation without noise,
    which is then its errors; of a seed, the same from run to run), clip
    it, crop it to its valid pixels (minify), and pad it with invalid
    pixels (nanpad). error_kind is what the file of the errors holds,
    mask_kind what the mask marks (see read_arrays), unit the unit of
    the data, which replaces their BUNIT (written in the prepared
    files), and file_f the file of where the instrument looked
    (see read_footprint; cropped and padded as the data); the prepared
    errors are standard deviations.

    Parameters
    ----------
    file_d, file_e, file_m : DataFile
        The data, and their errors and mask, if any.
    roi_spat : sequence of int, optional
        The pixels on the sky to crop to: from and to, on each axis.
    clip_min, clip_max : float, optional
        The values below and above which the data are invalid.
    ccl_lcount, ccl_pcount, ccl_lratio : optional
        Connected component labelling: the most labels, the fewest
        pixels of one, and the smallest area of one over that of the
        largest.
    sclip_sigma, sclip_iters : optional
        Sigma clipping: the standard deviations at which it rejects
        values, and the most iterations (5 by default, as astropy's;
        None: until it rejects none).
    minify : bool
        Whether to crop to the valid pixels.
    nanpad : int, optional
        The invalid pixels to pad with, along every axis.
    dtype : {'float32', 'float64'}
        The type of the values of the files written.
    output_dir, if_exists : str, optional
        The folder of the files written, and what to do if it exists:
        'fail', 'overwrite' or 'unique'.
    error_kind, mask_kind : str, optional
        What the errors hold and what the mask marks (see read_arrays).
    add_noise, seed : optional
        The dispersion of Gaussian noise to add, and its seed.
    unit : str, optional
        The unit of the data, which replaces BUNIT.
    file_f : DataFile, optional
        Where the instrument looked (see read_footprint).

    Returns
    -------
    PreparedFiles
        The files written, by the options of their inputs.

    Raises
    ------
    ConfigError
        If both add_noise and an errors file are given, or add_noise is
        not above 0.
    """
    provenance = _Provenance(prep_pixel_brightness, locals())
    _errors_once(file_e, False, add_noise)
    arrays = _read_arrays(
        file_d, file_e, file_m, error_kind=error_kind, mask_kind=mask_kind,
        unit=unit, file_f=file_f)
    if roi_spat is not None:
        xs, ys = _roi_slices(roi_spat, 2, 'roi_spat')
        arrays = arrays.crop((ys, xs))
    if add_noise is not None:
        arrays = _with_noise(arrays, add_noise, seed)
    arrays = _clip(
        arrays, clip_min, clip_max, sclip_sigma, sclip_iters, ccl_lcount,
        ccl_pcount, ccl_lratio)
    output_dir = _output_dir(output_dir, if_exists)
    files = _output_files(
        output_dir, file_d, file_e, file_m, add_noise is not None, file_f)
    _write(arrays, minify, nanpad, files, dtype, provenance.history)
    return provenance.recorded(files)


def prep_slit_spectra(
        file_d: DataFile,
        file_e: DataFile | None,
        file_m: DataFile | None,
        *,
        roi_spat: _Range | None,
        roi_spec: _Range | None,
        clip_min: float | None,
        clip_max: float | None,
        ccl_lcount: int | None,
        ccl_pcount: int | None,
        ccl_lratio: float | None,
        sclip_sigma: float | None,
        sclip_iters: int | None = 5,
        minify: bool,
        nanpad: int | None,
        dtype: DataType,
        spectral: Mapping[str, Any] | None = None,
        output_dir: str = '.',
        if_exists: gbkfit.outputs.IfExists = 'overwrite',
        error_kind: ErrorKind = 'sigma',
        mask_kind: MaskKind = 'valid',
        unit: str | None = None,
        file_f: DataFile | None = None
) -> PreparedFiles:
    """
    Prepare the spectra along a slit (slit_spectra: positions along x,
    channels along y), with their spectral axis read as spectral says
    where its header does not (e.g. in velocities of a rest, written in
    the prepared files): crop them to positions (roi_spat) and channels
    (roi_spec, of the axis in velocities, increasing), clip them, crop
    them to their valid pixels (minify), and pad them (nanpad).
    error_kind is what the file of the errors holds, mask_kind what the
    mask marks, unit the unit of the data, which replaces their BUNIT,
    and file_f the file of where the instrument looked
    (see FitsArrays.read); the prepared errors are standard
    deviations.

    Parameters
    ----------
    file_d, file_e, file_m : DataFile
        The data, and their errors and mask, if any.
    roi_spat : sequence of int, optional
        The pixels on the sky to crop to: from and to, on each axis.
    roi_spec : sequence of int, optional
        The channels to crop to: from and to.
    clip_min, clip_max : float, optional
        The values below and above which the data are invalid.
    ccl_lcount, ccl_pcount, ccl_lratio : optional
        Connected component labelling: the most labels, the fewest
        pixels of one, and the smallest area of one over that of the
        largest.
    sclip_sigma, sclip_iters : optional
        Sigma clipping: the standard deviations at which it rejects
        values, and the most iterations (5 by default, as astropy's;
        None: until it rejects none).
    minify : bool
        Whether to crop to the valid pixels.
    nanpad : int, optional
        The invalid pixels to pad with, along every axis.
    dtype : {'float32', 'float64'}
        The type of the values of the files written.
    spectral : Mapping, optional
        How the spectral axis is read where its header does not say, as
        the option spectral of a dataset: its rest (to convert it to
        velocities), the convention of its velocities, its kind, its
        unit and the medium of its wavelengths (see SpectralReading).
    output_dir, if_exists : str, optional
        The folder of the files written, and what to do if it exists:
        'fail', 'overwrite' or 'unique'.
    error_kind, mask_kind : str, optional
        What the errors hold and what the mask marks (see read_arrays).
    unit : str, optional
        The unit of the data, which replaces BUNIT.
    file_f : DataFile, optional
        Where the instrument looked (see read_footprint).

    Returns
    -------
    PreparedFiles
        The files written, by the options of their inputs.
    """
    provenance = _Provenance(prep_slit_spectra, locals())
    arrays = _read_arrays(
        file_d, file_e, file_m, error_kind=error_kind, mask_kind=mask_kind,
        unit=unit, spectral=spectral, file_f=file_f)
    (rows,) = _roi_slices(roi_spec, 1, 'roi_spec')
    (columns,) = _roi_slices(roi_spat, 1, 'roi_spat')
    arrays = _clip(
        arrays.crop((rows, columns)), clip_min, clip_max, sclip_sigma,
        sclip_iters, ccl_lcount, ccl_pcount, ccl_lratio)
    output_dir = _output_dir(output_dir, if_exists)
    files = _output_files(output_dir, file_d, file_e, file_m, file_f=file_f)
    _write(arrays, minify, nanpad, files, dtype, provenance.history)
    return provenance.recorded(files)


def prep_pixel_spectra(
        file_d: DataFile,
        file_e: DataFile | None,
        file_m: DataFile | None,
        *,
        roi_spat: _Range | None,
        roi_spec: _Range | None,
        clip_min: float | None,
        clip_max: float | None,
        ccl_lcount: int | None,
        ccl_pcount: int | None,
        ccl_lratio: float | None,
        sclip_sigma: float | None,
        sclip_iters: int | None = 5,
        minify: bool,
        nanpad: int | None,
        dtype: DataType,
        spectral: Mapping[str, Any] | None = None,
        output_dir: str = '.',
        if_exists: gbkfit.outputs.IfExists = 'overwrite',
        noise_error: bool = False,
        error_kind: ErrorKind = 'sigma',
        mask_kind: MaskKind = 'valid',
        add_noise: float | None = None,
        seed: int | None = None,
        unit: str | None = None,
        file_f: DataFile | None = None
) -> PreparedFiles:
    """
    Prepare a cube (pixel_spectra), with its spectral axis read as
    spectral says where its header does not (e.g. in velocities of a
    rest, written in the prepared files): crop it to a region (roi_spat:
    x from, x to, y from, y to) and channels (roi_spec, of the axis in
    velocities, increasing), clip it, crop it to its valid pixels
    (minify), and pad it (nanpad). error_kind is what the file of the
    errors holds, mask_kind what the mask marks, unit the unit of the
    data, which replaces their BUNIT, and file_f the file of where the
    instrument looked, of the shape of the cube or of its sky
    (see FitsArrays.read); the prepared errors are standard deviations.
    With noise_error, the errors are the noise of each channel of the
    whole cube, whatever is cropped or masked, from its negative values
    (see prep.noise_errors); with add_noise, Gaussian noise of that
    dispersion is added to it (e.g. to a simulation without noise),
    which is then its errors (of a seed, the same from run to run).

    Parameters
    ----------
    file_d, file_e, file_m : DataFile
        The data, and their errors and mask, if any.
    roi_spat : sequence of int, optional
        The pixels on the sky to crop to: from and to, on each axis.
    roi_spec : sequence of int, optional
        The channels to crop to: from and to.
    clip_min, clip_max : float, optional
        The values below and above which the data are invalid.
    ccl_lcount, ccl_pcount, ccl_lratio : optional
        Connected component labelling: the most labels, the fewest
        pixels of one, and the smallest area of one over that of the
        largest.
    sclip_sigma, sclip_iters : optional
        Sigma clipping: the standard deviations at which it rejects
        values, and the most iterations (5 by default, as astropy's;
        None: until it rejects none).
    minify : bool
        Whether to crop to the valid pixels.
    nanpad : int, optional
        The invalid pixels to pad with, along every axis.
    dtype : {'float32', 'float64'}
        The type of the values of the files written.
    spectral : Mapping, optional
        How the spectral axis is read where its header does not say, as
        the option spectral of a dataset: its rest (to convert it to
        velocities), the convention of its velocities, its kind, its
        unit and the medium of its wavelengths (see SpectralReading).
    output_dir, if_exists : str, optional
        The folder of the files written, and what to do if it exists:
        'fail', 'overwrite' or 'unique'.
    noise_error : bool, optional
        Whether the errors are the noise of each channel
        (see prep.noise_errors).
    error_kind, mask_kind : str, optional
        What the errors hold and what the mask marks (see read_arrays).
    add_noise, seed : optional
        The dispersion of Gaussian noise to add, and its seed.
    unit : str, optional
        The unit of the data, which replaces BUNIT.
    file_f : DataFile, optional
        Where the instrument looked (see read_footprint).

    Returns
    -------
    PreparedFiles
        The files written, by the options of their inputs.

    Raises
    ------
    ConfigError
        If more than one of an errors file, noise_error and add_noise
        are given, or add_noise is not above 0.
    """
    provenance = _Provenance(prep_pixel_spectra, locals())
    _errors_once(file_e, noise_error, add_noise)
    arrays = _read_arrays(
        file_d, file_e, file_m, error_kind=error_kind, mask_kind=mask_kind,
        unit=unit, spectral=spectral, file_f=file_f)
    xs, ys = _roi_slices(roi_spat, 2, 'roi_spat')
    (channels,) = _roi_slices(roi_spec, 1, 'roi_spec')
    if noise_error:
        # Of the whole cube: what is cropped or masked may be all but
        # the galaxy, whose light hides the noise. Only the values
        # marked as invalid (e.g. by flags) do not count
        flags = file_m if mask_kind == 'invalid' else None
        whole = _read_arrays(
            file_d, None, flags, error_kind=error_kind, mask_kind=mask_kind,
            unit=unit, spectral=spectral)
        arrays = dataclasses.replace(
            arrays, error=prep.noise_errors(whole.data))
    arrays = arrays.crop((channels, ys, xs))
    if add_noise is not None:
        arrays = _with_noise(arrays, add_noise, seed)
    arrays = _clip(
        arrays, clip_min, clip_max, sclip_sigma, sclip_iters, ccl_lcount,
        ccl_pcount, ccl_lratio)
    output_dir = _output_dir(output_dir, if_exists)
    files = _output_files(
        output_dir, file_d, file_e, file_m,
        noise_error or add_noise is not None, file_f)
    _write(arrays, minify, nanpad, files, dtype, provenance.history)
    return provenance.recorded(files)


def prep_pixel_moments(
        file_d: Sequence[DataFile],
        file_e: Sequence[DataFile | None] | None,
        file_m: Sequence[DataFile | None] | None,
        *,
        roi_spat: _Range | None,
        clip_min: Sequence[float | None] | None,
        clip_max: Sequence[float | None] | None,
        ccl_lcount: int | None,
        ccl_pcount: int | None,
        ccl_lratio: float | None,
        sclip_sigma: Sequence[float | None] | None,
        sclip_iters: int | Sequence[int] | None = 5,
        minify: bool,
        nanpad: int | None,
        dtype: DataType,
        output_dir: str = '.',
        if_exists: gbkfit.outputs.IfExists = 'overwrite',
        error_kind: ErrorKind = 'sigma',
        mask_kind: MaskKind = 'valid',
        unit: Sequence[str | None] | None = None,
        file_f: DataFile | None = None
) -> PreparedFiles:
    """
    Prepare moment maps (pixel_moments), as image
    (see prep_pixel_brightness), but with one mask for all: a pixel
    invalid in one map is invalid in all. The options of the clipping
    (clip_min, clip_max, sclip_sigma and sclip_iters) have one value for
    each map (None: none for that map); sclip_iters can also be one
    value for all maps. error_kind is what the files of the errors hold,
    mask_kind what the masks mark (see read_arrays), unit the unit of
    each map, which replaces its BUNIT (None: none for that map), and
    file_f the file of where the instrument looked, one for all the maps
    (read on the pixels of the first, and written after it).

    Parameters
    ----------
    file_d, file_e, file_m : DataFile
        The data, and their errors and mask, if any.
    roi_spat : sequence of int, optional
        The pixels on the sky to crop to: from and to, on each axis.
    clip_min, clip_max : float, optional
        The values below and above which the data are invalid.
    ccl_lcount, ccl_pcount, ccl_lratio : optional
        Connected component labelling: the most labels, the fewest
        pixels of one, and the smallest area of one over that of the
        largest.
    sclip_sigma, sclip_iters : optional
        Sigma clipping: the standard deviations at which it rejects
        values, and the most iterations (5 by default, as astropy's;
        None: until it rejects none).
    minify : bool
        Whether to crop to the valid pixels.
    nanpad : int, optional
        The invalid pixels to pad with, along every axis.
    dtype : {'float32', 'float64'}
        The type of the values of the files written.
    output_dir, if_exists : str, optional
        The folder of the files written, and what to do if it exists:
        'fail', 'overwrite' or 'unique'.
    error_kind, mask_kind : str, optional
        What the errors hold and what the mask marks (see read_arrays).
    unit : str, optional
        The unit of the data, which replaces BUNIT.
    file_f : DataFile, optional
        Where the instrument looked (see read_footprint).

    Returns
    -------
    PreparedFiles
        The files written, by the options of their inputs.
    """
    provenance = _Provenance(prep_pixel_moments, locals())
    nmaps = len(file_d)
    file_e = file_e or [None] * nmaps
    file_m = file_m or [None] * nmaps
    units = unit or [None] * nmaps
    if np.ndim(sclip_iters) == 0:
        sclip_iters = [sclip_iters] * nmaps
    # The footprint, one for all, with the first map
    footprints = [file_f] + [None] * (nmaps - 1)
    _check_distinct([_output(output_dir, file) for file in file_d])
    maps = []
    for i in range(nmaps):
        arrays = _read_arrays(
            file_d[i], file_e[i], file_m[i], error_kind=error_kind,
            mask_kind=mask_kind, unit=units[i], file_f=footprints[i])
        if roi_spat is not None:
            xs, ys = _roi_slices(roi_spat, 2, 'roi_spat')
            arrays = arrays.crop((ys, xs))
        maps.append(arrays)
    # One mask for all the maps (the sigma clipping of each sees the
    # pixels the maps before it left)
    mask = np.ones(maps[0].data.shape, bool)
    for i, arrays in enumerate(maps):
        mask &= (arrays.mask != 0) & prep.range_mask(
            arrays.data, clip_min[i] if clip_min is not None else None,
            clip_max[i] if clip_max is not None else None)
        if sclip_sigma is not None and sclip_sigma[i] is not None:
            mask &= prep.sigma_clip_mask(
                arrays.data, mask, sclip_sigma[i], sclip_iters[i])
    if ccl_lcount is not None or ccl_pcount is not None or ccl_lratio:
        mask &= prep.largest_regions_mask(
            mask, ccl_lcount, ccl_pcount, ccl_lratio)
    box = _minify_box(mask) if minify else None
    output_dir = _output_dir(output_dir, if_exists)
    outputs = []
    for i, arrays in enumerate(maps):
        outputs.append(_output_files(
            output_dir, file_d[i], file_e[i], file_m[i],
            file_f=footprints[i]))
        arrays = arrays.masked(mask)
        if box is not None:
            arrays = arrays.crop(box)
        _write(
            arrays, False, nanpad, outputs[-1], dtype, provenance.history)
    # Of each map, a list; the footprint, one for all, that of the first
    files: PreparedFiles = {
        key: [output.get(key) for output in outputs]
        for key in ('file_d', 'file_e', 'file_m')
        if any(key in output for output in outputs)}
    if file_f is not None:
        files['file_f'] = outputs[0]['file_f']
    return provenance.recorded(files)


def prep_region_moments(
        file_bins: DataFile,
        file_d: Sequence[DataFile],
        file_e: Sequence[DataFile | None] | None,
        file_m: Sequence[DataFile | None] | None,
        dtype: DataType,
        output_dir: str = '.',
        if_exists: gbkfit.outputs.IfExists = 'overwrite',
        error_kind: ErrorKind = 'sigma',
        mask_kind: MaskKind = 'valid',
        bins_plane: int | None = None,
        unit: Sequence[str | None] | None = None
) -> PreparedFiles:
    """
    Prepare binned moment maps (e.g. of MaNGA DAP or GIST) for
    region_moments: a map of the bin of each pixel (file_bins; negative
    or NaN for no bin, on the pixels of the maps as their errors and
    masks are, see FitsArrays.read_sky_map; of the plane bins_plane of a
    file of them, if given: e.g. 1, of the stellar continuum, of the
    BINID of the MAPS of MaNGA's DAP), and moment maps (file_d, with
    optional errors file_e, of the kind error_kind, and masks file_m, of
    the kind mask_kind, see read_arrays; of the unit of each, which
    replaces its BUNIT, if given) whose pixels hold the value of their
    bin. Write the bins, numbered from 0 in the order of their numbers
    in the map (prep_<bins>.fits), and for each map a vector of the
    value of each bin (prep_<map>.fits), whose masked or empty bins are
    NaN, and of their errors, standard deviations
    (prep_<map>_error.fits), in the unit of the map (BUNIT), if it has
    one.

    Parameters
    ----------
    file_bins : DataFile
        The map of the bin of each pixel.
    file_d, file_e, file_m : DataFile
        The data, and their errors and mask, if any.
    dtype : {'float32', 'float64'}
        The type of the values of the files written.
    output_dir, if_exists : str, optional
        The folder of the files written, and what to do if it exists:
        'fail', 'overwrite' or 'unique'.
    error_kind, mask_kind : str, optional
        What the errors hold and what the mask marks (see read_arrays).
    bins_plane : int, optional
        The plane of the map of the bins, of a file of several.
    unit : str, optional
        The unit of the data, which replaces BUNIT.

    Returns
    -------
    PreparedFiles
        The files written, by the options of their inputs.
    """
    provenance = _Provenance(prep_region_moments, locals())
    nmaps = len(file_d)
    file_e = file_e or [None] * nmaps
    file_m = file_m or [None] * nmaps
    units = unit or [None] * nmaps
    _check_distinct(
        [_output(output_dir, file_bins)]
        + [_output(output_dir, file) for file in file_d])
    maps = [
        _read_arrays(
            file_d[i], file_e[i], file_m[i], error_kind=error_kind,
            mask_kind=mask_kind, unit=units[i])
        for i in range(nmaps)]
    bins_header, index, nbins = _read_bins(file_bins, bins_plane, maps[0])
    _log.info(f"{nbins} bins")
    for file, arrays in zip(file_d[1:], maps[1:]):
        if not np.array_equal(
                _read_bins(file_bins, bins_plane, arrays)[1], index):
            raise InputError(
                f"{file}: the bins on its pixels are not those on the "
                f"pixels of {file_d[0]}")
    output_dir = _output_dir(output_dir, if_exists)
    files: PreparedFiles = dict(
        file_bins=_write_bins(
            bins_header, index, file_bins, output_dir, provenance.history),
        file_d=[], file_e=[])
    for i, arrays in enumerate(maps):
        # The errors are in the unit of the map, see read_arrays
        for key, filename, data, role in (
                ('file_d', file_d[i], arrays.data, ''),
                ('file_e', file_e[i], arrays.error, 'error')):
            output = None
            if filename is not None:
                try:
                    values = prep.bin_values(index, nbins, data)
                except ValueError as e:
                    raise InputError(f"{filename}: {e}") from e
                output = _output(output_dir, file_d[i], role)
                write_image(
                    output, values.astype(dtype), provenance.header(),
                    unit=arrays.unit, overwrite=True)
            files[key].append(output)
    if not any(files['file_e']):
        del files['file_e']
    return provenance.recorded(files)


def prep_region_spectra(
        file_bins: DataFile,
        file_d: DataFile,
        file_e: DataFile | None,
        file_m: DataFile | None,
        roi_spec: _Range | None,
        dtype: DataType,
        spectral: Mapping[str, Any] | None = None,
        output_dir: str = '.',
        if_exists: gbkfit.outputs.IfExists = 'overwrite',
        error_kind: ErrorKind = 'sigma',
        mask_kind: MaskKind = 'valid',
        bins_plane: int | None = None,
        unit: str | None = None
) -> PreparedFiles:
    """
    Prepare the spectra of the bins of a cube for region_spectra: a map
    of the bin of each pixel (file_bins; negative or NaN for no bin, on
    the pixels of the cube as its errors and mask are,
    see FitsArrays.read_sky_map; of the plane bins_plane of a file of
    them, if given), and a cube (file_d, with optional errors file_e and
    mask file_m), with its spectral axis read as spectral says where its
    header does not (e.g. in velocities of a rest, written in the
    prepared files), and optionally cropped to channels (roi_spec, of
    the axis in velocities, increasing). error_kind is what the file of
    the errors holds, mask_kind what the mask marks and unit the unit of
    the cube, which replaces its BUNIT (see FitsArrays.read). Write the
    bins, numbered from 0 in the order of their numbers in the map
    (prep_<bins>.fits), the sum of the valid spectra of the pixels of
    each bin (prep_<cube>.fits: the bins along x, the channels along y),
    with its errors added in quadrature (prep_<cube>_error.fits), and
    which pixels are valid in each channel (prep_<cube>_valid.fits: 1 or
    0, on the pixels of the cube), with which the model sums the same
    pixels (the option valid of the bins, see dataset.RegionsBins). With
    a unit (BUNIT), the sums are fluxes, in their unit: the values of
    pixels per solid angle or per beam become the fluxes of the pixels
    (see prep.pixel_fluxes).

    Parameters
    ----------
    file_bins : DataFile
        The map of the bin of each pixel.
    file_d, file_e, file_m : DataFile
        The data, and their errors and mask, if any.
    roi_spec : sequence of int, optional
        The channels to crop to: from and to.
    dtype : {'float32', 'float64'}
        The type of the values of the files written.
    spectral : Mapping, optional
        How the spectral axis is read where its header does not say, as
        the option spectral of a dataset: its rest (to convert it to
        velocities), the convention of its velocities, its kind, its
        unit and the medium of its wavelengths (see SpectralReading).
    output_dir, if_exists : str, optional
        The folder of the files written, and what to do if it exists:
        'fail', 'overwrite' or 'unique'.
    error_kind, mask_kind : str, optional
        What the errors hold and what the mask marks (see read_arrays).
    bins_plane : int, optional
        The plane of the map of the bins, of a file of several.
    unit : str, optional
        The unit of the data, which replaces BUNIT.

    Returns
    -------
    PreparedFiles
        The files written, by the options of their inputs.
    """
    provenance = _Provenance(prep_region_spectra, locals())
    _check_distinct(
        [_output(output_dir, file_bins), _output(output_dir, file_d)])
    cube = _read_arrays(
        file_d, file_e, file_m, error_kind=error_kind, mask_kind=mask_kind,
        unit=unit, spectral=spectral)
    bins_header, index, nbins = _read_bins(file_bins, bins_plane, cube)
    _log.info(f"{nbins} bins")
    fluxes = prep.pixel_fluxes(cube.header, cube.unit, cube.beam, file_d)
    if roi_spec is not None:
        (channels,) = _roi_slices(roi_spec, 1, 'roi_spec')
        cube = cube.crop((channels, slice(None), slice(None)))
        if fluxes is not None and np.ndim(fluxes[0]):
            fluxes = (fluxes[0][channels], fluxes[1])
    spectra, errors = prep.bin_spectra(index, nbins, cube)
    header = spectra_header(split_data_file(file_d)[0], cube.header, nbins)
    # The sums of the fluxes of the pixels: the values of the pixels
    # per solid angle or per beam become theirs, see prep.pixel_fluxes
    unit = None
    if fluxes is not None:
        factor = np.reshape(fluxes[0], (-1, 1))
        spectra = spectra * factor
        errors = None if errors is None else errors * factor
        unit = fluxes[1]
    output_dir = _output_dir(output_dir, if_exists)
    files: PreparedFiles = dict(
        file_bins=_write_bins(
            bins_header, index, file_bins, output_dir, provenance.history),
        **_output_files(output_dir, file_d, file_e, None),
        valid=_output(output_dir, file_d, 'valid'))
    FitsArrays(
        spectra, errors, np.isfinite(spectra).astype(float), header,
        unit).write(
            files['file_d'], files.get('file_e'), dtype=dtype,
            history=provenance.history)
    valid = cube.header.copy()
    valid.remove('EXTNAME', ignore_missing=True)
    write_image(
        files['valid'], (cube.mask != 0).astype(np.uint8),
        provenance.header(valid), overwrite=True)
    return provenance.recorded(files)


def prep_gauss_hermite_moments(
        file: str,
        columns: Sequence[str],
        errors: Sequence[str] | None = None,
        format: str | None = None,
        output_dir: str = '.',
        if_exists: gbkfit.outputs.IfExists = 'overwrite'
) -> FilePath:
    """
    Write the mean and the dispersion of the Gauss-Hermite series of a
    table of stellar kinematics (e.g. the V, sigma, h3 and h4 of the
    bins of pPXF, one row per bin), for models that predict those and
    not the shape of the distribution of velocities
    (see gbkfit.moments.gauss_hermite_moments): a table
    (prep_<name>.ecsv) of the columns mean and dispersion, in the unit
    of the velocities, with mean_error and dispersion_error if the
    errors are given.

    Parameters
    ----------
    file : str
        The table (any that astropy reads, see Table.read).
    columns : Sequence of str
        The columns of V, sigma, h3 and h4.
    errors : Sequence of str, optional
        The columns of their errors.
    format : str, optional
        The format of the table, if astropy cannot tell it.
    output_dir, if_exists : optional
        The output directory (see the module).

    Returns
    -------
    FilePath
        The file written.
    """
    if len(columns) != 4 or (errors is not None and len(errors) != 4):
        raise ConfigError(
            "give the columns of V, sigma, h3 and h4, and of their errors "
            "if any, four each")
    table = read_table(file, format)
    velocity = read_column(table, columns[0], None)
    unit = velocity.unit

    def values(name: str, of_velocity: bool) -> np.ndarray:
        value = read_column(table, name, None)
        if of_velocity and value.unit != astropy.units.dimensionless_unscaled:
            value = value.to(unit)
        return value.value

    kinds = (True, True, False, False)
    moments = gbkfit.moments.gauss_hermite_moments(
        *(values(name, kind) for name, kind in zip(columns, kinds)),
        *(values(name, kind) for name, kind in zip(errors or (), kinds)))
    output = astropy.table.QTable(dict(
        mean=moments.mean * unit, dispersion=moments.dispersion * unit))
    if moments.mean_error is not None:
        output['mean_error'] = moments.mean_error * unit
        output['dispersion_error'] = moments.dispersion_error * unit
    output_dir = _output_dir(output_dir, if_exists)
    name = os.path.splitext(os.path.basename(file))[0]
    filename = _write_table(output, output_dir, name)
    moment1 = 'mean, error: mean_error' if errors else 'mean'
    moment2 = 'dispersion, error: dispersion_error' if errors else 'dispersion'
    _log.info(
        f"the mean and the dispersion are in {filename}; use them as the "
        f"data of region_moments (file: {filename}, moment1: {{column: "
        f"{moment1}}}, moment2: {{column: {moment2}}}), of an observation "
        f"of the method moments")
    return filename


def prep_psf_muse(
        file: str,
        output_dir: str = '.',
        if_exists: gbkfit.outputs.IfExists = 'overwrite'
) -> FilePath:
    """
    Write the PSF of a MUSE cube (from its header) as a table of the
    options fwhm and beta of a Moffat PSF against wavelength
    (see gbkfit.prep.muse_psf_table).

    Parameters
    ----------
    file : str
        The file.
    output_dir, if_exists : str, optional
        The folder of the files written, and what to do if it exists:
        'fail', 'overwrite' or 'unique'.

    Returns
    -------
    FilePath
        The file written.
    """
    # MUSE writes its PSF in the primary header of its cubes, of no
    # array: a header of keywords, not that of data
    table = prep.muse_psf_table(fits.getheader(file, 0))
    output_dir = _output_dir(output_dir, if_exists)
    filename = _write_table(table, output_dir, 'psf')
    _log.info(
        f"the PSF is in {filename}; use it as psf: {{type: moffat, "
        f"fwhm: {{file: {filename}, points: wavelength, column: fwhm}}, "
        f"beta: {{file: {filename}, points: wavelength, column: beta}}}}")
    return filename


def prep_lsf_muse(
        output_dir: str = '.',
        if_exists: gbkfit.outputs.IfExists = 'overwrite'
) -> FilePath:
    """
    Write the LSF of MUSE as a table of its FWHM against wavelength
    (see gbkfit.prep.muse_lsf_table).

    Parameters
    ----------
    output_dir, if_exists : str, optional
        The folder of the files written, and what to do if it exists:
        'fail', 'overwrite' or 'unique'.

    Returns
    -------
    FilePath
        The file written.
    """
    output_dir = _output_dir(output_dir, if_exists)
    filename = _write_table(prep.muse_lsf_table(), output_dir, 'lsf')
    _log.info(
        f"the LSF is in {filename}; use it as lsf: {{type: gauss, "
        f"fwhm: {{file: {filename}, points: wavelength, column: fwhm}}}}")
    return filename


def prep_lsf_resolving_power(
        file: DataFile,
        points: str,
        column: str,
        points_unit: str | None = None,
        format: str | None = None,
        output_dir: str = '.',
        if_exists: gbkfit.outputs.IfExists = 'overwrite'
) -> FilePath:
    """
    Write the LSF of an instrument of the resolving powers of a table
    file (e.g. of its curve of R against wavelength, as of JWST
    NIRSpec), a Gaussian, as a table of its FWHM against the points
    (see gbkfit.prep.resolving_power_lsf_table).

    The points are those of a column of wavelengths, frequencies or
    velocities; their unit is that of the column, or points_unit if it
    has none (e.g. of a CSV file).

    Parameters
    ----------
    file : str
        The file.
    points, column : str
        The columns of the points and of the resolving powers.
    points_unit : str, optional
        The unit of the points, if their column has none.
    format : str, optional
        The format of the table file, if not of its extension.
    output_dir, if_exists : str, optional
        The folder of the files written, and what to do if it exists:
        'fail', 'overwrite' or 'unique'.

    Returns
    -------
    FilePath
        The file written.
    """
    table = read_table(file, format)
    point_values = read_column(table, points, points_unit)
    if point_values.unit == astropy.units.dimensionless_unscaled:
        raise InputError(
            f"the column of the points, {points!r}, has no unit; give it",
            ['points_unit'])
    power = read_column(table, column, None)
    if power.unit != astropy.units.dimensionless_unscaled:
        raise InputError(
            f"the column of the resolving powers, {column!r}, has a unit "
            f"({gbkfit.units.format_unit(power.unit)}): a resolving power "
            f"is a number")
    output_dir = _output_dir(output_dir, if_exists)
    filename = _write_table(prep.resolving_power_lsf_table(
        point_values, power.value, points), output_dir, 'lsf')
    _log.info(
        f"the LSF is in {filename}; use it as lsf: {{type: gauss, fwhm: "
        f"{{file: {filename}, points: {points}, column: fwhm}}}}")
    return filename


def prep_lsf_kmos3d(
        file: str,
        output_dir: str = '.',
        if_exists: gbkfit.outputs.IfExists = 'overwrite'
) -> FilePath:
    """
    Write the LSF of a cube of KMOS3D (from the resolving power of its
    primary header) as a table of its FWHM against wavelength
    (see gbkfit.prep.kmos3d_lsf_table).

    Parameters
    ----------
    file : str
        The file.
    output_dir, if_exists : str, optional
        The folder of the files written, and what to do if it exists:
        'fail', 'overwrite' or 'unique'.

    Returns
    -------
    FilePath
        The file written.
    """
    # KMOS3D writes its resolving power in the primary header, of no
    # array, and its cube of the flux in the HDU after it
    table = prep.kmos3d_lsf_table(
        fits.getheader(file, 0), read_header((file, 1)))
    output_dir = _output_dir(output_dir, if_exists)
    filename = _write_table(table, output_dir, 'lsf')
    _log.info(
        f"the LSF is in {filename}; use it as lsf: {{type: gauss, fwhm: "
        f"{{file: {filename}, points: wavelength, column: fwhm}}}}")
    return filename


def prep_psf_kmos3d(
        file: str,
        output_dir: str = '.',
        if_exists: gbkfit.outputs.IfExists = 'overwrite'
) -> FilePath:
    """
    Write the PSF of a cube of KMOS3D, the Moffat fitted to the image of
    its PSF (see gbkfit.prep.kmos3d_psf), as the configuration of the
    PSF (prep_psf.yaml, e.g. a piece of the PSFs of a project).

    Parameters
    ----------
    file : str
        The file.
    output_dir, if_exists : str, optional
        The folder of the files written, and what to do if it exists:
        'fail', 'overwrite' or 'unique'.

    Returns
    -------
    FilePath
        The file written.
    """
    # KMOS3D writes the image of the PSF in an HDU of its own, named
    # for the object, e.g. 'U3_10584 PSF'
    with fits.open(file) as hdus:
        headers = [x.header for x in hdus if x.name.endswith(' PSF')]
    if not headers:
        raise InputError(
            f"{file}: there is no image of the PSF (an HDU whose name ends "
            f"in ' PSF')")
    psf = psf_parser.dump(prep.kmos3d_psf(headers[0]))
    output_dir = _output_dir(output_dir, if_exists)
    filename = os.path.join(output_dir, 'prep_psf.yaml')
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(config_text(psf))
    options = ', '.join(f'{key}: {value:.6g}' if isinstance(value, float)
                        else f'{key}: {value}' for key, value in psf.items())
    _log.info(f"the PSF is in {filename}; use it as psf: {{{options}}}")
    return filename


def prep_psf_casa_beams(
        file: str,
        output_dir: str = '.',
        if_exists: gbkfit.outputs.IfExists = 'overwrite'
) -> FilePath:
    """
    Write the beams of the channels of a cube of CASA as a table of the
    options of a Gaussian beam PSF (see casa_beam_table).

    Parameters
    ----------
    file : str
        The file.
    output_dir, if_exists : str, optional
        The folder of the files written, and what to do if it exists:
        'fail', 'overwrite' or 'unique'.

    Returns
    -------
    FilePath
        The file written.
    """
    table = casa_beam_table(file)
    output_dir = _output_dir(output_dir, if_exists)
    filename = _write_table(table, output_dir, 'psf')
    # The first column of the table is that of the points
    points = table.colnames[0]
    _log.info(
        f"the beams are in {filename}; use them as psf: {{type: gauss, "
        f"bmaj: {{file: {filename}, points: {points}, column: bmaj}}, ...}} "
        f"(and bmin and bpa)")
    return filename


class _Provenance:
    """
    The provenance of the files that a call of a task of prep of data
    writes: its options as a configuration gives them, the HISTORY of
    the files (its task and its options given, with no time, so that
    the files of one preparation done again are the same), and the
    record of the files once written (see Preparation).
    """

    def __init__(self, task: Callable, arguments: Mapping[str, Any]):
        types = option_types(task)
        self._task = task.__name__
        self._options = {
            key: _in_config(value, types[key])
            for key, value in arguments.items() if key not in _WHERE}
        self.history = [f"GBKFIT {__version__}: {self._task}", *(
            f"{key}: {json.dumps(value, default=str)}"
            for key, value in self._options.items() if value is not None)]

    def header(self, header: fits.Header | None = None) -> fits.Header:
        """Return a header (a copy; a new one) with the HISTORY."""
        header = fits.Header() if header is None else header.copy()
        for line in self.history:
            header.add_history(line)
        return header

    def recorded(self, files: PreparedFiles) -> PreparedFiles:
        """
        Record the files written (see write_preparation); return them.
        """
        created = datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec='seconds')
        preparation = Preparation(
            self._task, self._options, files, created, __version__)
        write_preparation(preparation.with_paths(os.path.abspath))
        return files


def _in_config(value: Any, type_: Any) -> Any:
    """
    Return the value of an option of a task as a configuration gives it:
    its files of data as filenames or {file, hdu} (see dump_data_file),
    of the option alone or in a list.
    """
    if value is None:
        return None
    for member in union_members(type_):
        if config_form(member) == 'data_file':
            return dump_data_file(value)
        if typing.get_origin(member) in (list, collections.abc.Sequence) \
                and isinstance(value, list | tuple):
            (item,) = typing.get_args(member)
            return [_in_config(x, item) for x in value]
    return value


def _read_arrays(
        file_d: DataFile,
        file_e: DataFile | None,
        file_m: DataFile | None,
        *,
        error_kind: ErrorKind,
        mask_kind: MaskKind,
        unit: str | None,
        spectral: Mapping[str, Any] | None = None,
        file_f: DataFile | None = None
) -> FitsArrays:
    """
    Read the files of a task (see FitsArrays.read), their spectral axis
    as the option spectral of the task says, with the errors of reading
    them (and those of a group of them) at the options of the task that
    fix them (see _TASK_OPTIONS).

    Raises
    ------
    ConfigError
        If spectral has an option that is not one of SpectralReading.
    """
    reading = SpectralReading()
    if spectral is not None:
        with config_path('spectral'):
            reading = SpectralReading(**parse_options(
                spectral, optional=_SPECTRAL_OPTIONS))
    try:
        return FitsArrays.read(
            file_d, file_e, file_m, spectral=reading, error_kind=error_kind,
            mask_kind=mask_kind, unit=unit, footprint=file_f)
    except Exception as e:
        for error in (
                e.exceptions if isinstance(e, ExceptionGroup) else [e]):
            path = tuple(getattr(error, 'config_path', ()))
            if path in _TASK_OPTIONS:
                error.config_path = [_TASK_OPTIONS[path]]
        raise


def _output_dir(output_dir: str, if_exists: gbkfit.outputs.IfExists) -> str:
    """
    Create the output directory, and return its absolute path
    (see gbkfit.outputs.make_directory).
    """
    output_dir = gbkfit.outputs.make_directory(output_dir, if_exists)
    _log.info(f"output will be stored under directory: {output_dir}")
    return output_dir


def _output(output_dir: str, file: DataFile, role: str = '') -> str:
    """
    Return the name of a prepared file of an input file (with its HDU,
    or the path of its array in an ASDF file, if given):
    prep_<name>.fits, or prep_<name>_<role>.fits for a role.
    """
    filename, key = (file, None) if isinstance(file, str) else file
    name = os.path.splitext(os.path.basename(filename))[0]
    if key is not None:
        name += '_' + str(key).replace('/', '_')
    if role:
        name += f'_{role}'
    return os.path.join(output_dir, f'prep_{name}.fits')


def _output_files(
        output_dir: str,
        file_d: DataFile,
        file_e: DataFile | None,
        file_m: DataFile | None,
        made_error: bool = False,
        file_f: DataFile | None = None
) -> dict[str, str]:
    """
    Return the prepared files of data (see _output) of the inputs given
    of the data, errors, mask and footprint, by their options; of the
    errors also if the preparation made them (made_error: estimated
    from the noise of the data, or the noise it adds to them).
    """
    files = dict(file_d=_output(output_dir, file_d))
    if file_e is not None or made_error:
        files['file_e'] = _output(output_dir, file_d, 'error')
    if file_m is not None:
        files['file_m'] = _output(output_dir, file_d, 'mask')
    if file_f is not None:
        files['file_f'] = _output(output_dir, file_d, 'footprint')
    return files


def _roi_slices(
        roi: _Range | None, naxes: int, option: str
) -> tuple[slice, ...]:
    """
    Return the slices of a region of interest (an option: from and to,
    in pixels, of each of a number of axes), or of the whole axes if
    none.

    Raises
    ------
    ConfigError
        If it has not a pair of increasing pixels for each axis.
    """
    if roi is None:
        return (slice(None),) * naxes
    pairs = [roi[i:i + 2] for i in range(0, len(roi), 2)]
    if len(roi) != 2 * naxes or any(a >= b for a, b in pairs):
        raise ConfigError(
            f"must be {2 * naxes} pixel indices: from and to (from < to) "
            f"of each axis; it is {list(roi)}", [option])
    return tuple(slice(a, b) for a, b in pairs)


def _check_distinct(outputs: Sequence[str]) -> None:
    """Raise ConfigError if two inputs have one prepared file."""
    seen = set()
    for output in outputs:
        if output in seen:
            raise ConfigError(
                f"two inputs would be prepared into {output}: inputs of one "
                f"name (e.g. in two directories) must be renamed")
        seen.add(output)


def _clip(
        arrays: FitsArrays,
        clip_min: float | None,
        clip_max: float | None,
        sclip_sigma: float | None,
        sclip_iters: int | None,
        ccl_lcount: int | None,
        ccl_pcount: int | None,
        ccl_lratio: float | None
) -> FitsArrays:
    """
    Return the arrays without the values out of a range, those sigma
    clipping rejects (among the others), and those out of the largest
    connected regions (see gbkfit.prep).
    """
    arrays = arrays.masked(prep.range_mask(arrays.data, clip_min, clip_max))
    if sclip_sigma is not None:
        arrays = arrays.masked(prep.sigma_clip_mask(
            arrays.data, arrays.mask, sclip_sigma, sclip_iters))
    if ccl_lcount is not None or ccl_pcount is not None or ccl_lratio:
        arrays = arrays.masked(prep.largest_regions_mask(
            arrays.mask, ccl_lcount, ccl_pcount, ccl_lratio))
    return arrays


def _errors_once(
        file_e: DataFile | None, noise_error: bool, add_noise: float | None
) -> None:
    """
    Raise ConfigError unless the errors of data come from one place at
    most: a file of errors, the noise of the data (noise_error), or the
    noise added to them (add_noise, which must be above 0).
    """
    given = [
        name for name, on in (
            ('a file of the errors', file_e is not None),
            ('the noise of the data (noise_error)', noise_error),
            ('the noise added (add_noise)', add_noise is not None)) if on]
    if len(given) > 1:
        raise ConfigError(
            f"the errors come from one of a file of the errors, the noise of "
            f"the data and the noise added; given: {', '.join(given)}")
    if add_noise is not None and not add_noise > 0:
        raise ConfigError(
            f"the noise added must have a dispersion above 0; it is "
            f"{add_noise}")


def _with_noise(
        arrays: FitsArrays, rms: float, seed: int | None
) -> FitsArrays:
    """
    Return arrays with Gaussian noise of a dispersion added to their
    valid values (e.g. those of a simulation without noise), and that
    dispersion as their errors; the noise of a seed is the same from run
    to run. The noise is independent from value to value.
    """
    noise = np.random.default_rng(seed).normal(0.0, rms, arrays.data.shape)
    data = arrays.data + noise
    return dataclasses.replace(
        arrays, data=data, error=np.where(np.isfinite(data), rms, np.nan))


def _write(
        arrays: FitsArrays,
        minify: bool,
        nanpad: int | None,
        files: Mapping[str, str],
        dtype: npt.DTypeLike,
        history: Sequence[str]
) -> None:
    """
    Crop the arrays to their valid pixels (minify), pad them (nanpad),
    and write them in the prepared files of the data, errors, mask and
    footprint, by their options (see _output_files), with the HISTORY
    of their preparation (see _Provenance).
    """
    if minify:
        arrays = arrays.crop(_minify_box(arrays.mask))
    if nanpad:
        arrays = arrays.padded(nanpad)
    arrays.write(
        files['file_d'], files.get('file_e'), files.get('file_m'),
        files.get('file_f'), dtype=dtype, history=history)


def _minify_box(mask: np.ndarray) -> tuple[slice, ...]:
    """
    Return the ranges of pixels that hold the valid pixels of a mask, to
    crop arrays to (minify; see gbkfit.prep.bounding_box).
    """
    if not mask.any():
        raise ValueError(
            "no valid pixels are left to crop the data to; relax the "
            "clipping, or do not minify")
    return prep.bounding_box(mask)


def _read_bins(
        file: DataFile, plane: int | None, data: FitsArrays
) -> tuple[fits.Header, np.ndarray, int]:
    """
    Return the header of a map of bins (of a plane of a file of them, if
    given), read on the pixels of the sky of data as their errors and
    mask are (see FitsArrays.read_sky_map), the bin of each pixel
    numbered from 0 (-1 for none; see gbkfit.prep.bin_index), and the
    number of bins.
    """
    bins, header = data.read_sky_map(file, plane)
    try:
        index, nbins = prep.bin_index(bins)
    except ValueError as e:
        raise InputError(f"{split_data_file(file)[0]}: {e}") from e
    return header, index, nbins


def _write_bins(
        header: fits.Header,
        index: np.ndarray,
        filename: str,
        output_dir: str,
        history: Sequence[str]
) -> str:
    """
    Write the bins numbered from 0 (prep_<bins>.fits), with the HISTORY
    of their preparation (see _Provenance); return its path.
    """
    output = _output(output_dir, filename)
    FitsArrays(index, None, np.ones(index.shape), header).write(
        output, dtype=np.int32, history=history)
    return output


def _write_table(
        table: astropy.table.QTable, output_dir: str, name: str
) -> str:
    """Write a table (ECSV) as prep_<name>.ecsv; return its path."""
    filename = os.path.join(output_dir, f'prep_{name}.ecsv')
    table.write(filename, overwrite=True)
    return filename
