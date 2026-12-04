"""
The dataset of interferometric visibilities, and where they are
measured (see UVCoverage); of files of their arrays, or of measurement
sets (read by gbkfit.io.read_measurement_set).
"""

import functools
import numbers
import os.path
from collections.abc import Callable, Mapping, Sequence
from typing import Annotated, Any, Literal

import astropy.units
import numpy as np
import numpy.typing as npt
import scipy.spatial
from annotated_types import Ge

import gbkfit.units
from gbkfit.config import FilePath, Serializable, Unit, check_options
from gbkfit.grid import RestValue, make_rest
from gbkfit.io import MSErrorSource, open_measurement_set
from .base import Dataset
from .data import Data


__all__ = [
    'DatasetVisibilities',
    'UVCoverage'
]


# The rest frames of frequencies whose channels hold the velocities of a
# galaxy; topocentric ones move with the Earth (by up to 30 km/s in a
# year, and 0.5 km/s in a day)
_FRAMES = ('lsrk', 'barycentric')


class UVCoverage(Serializable):
    """
    Where interferometric visibilities are measured: the baselines of
    their rows, the frequencies of their channels, their phase centre,
    and the rest frequency of their line.

    Configurations give its file (see from_file).

    Parameters
    ----------
    uvw : numpy.ndarray
        The baselines b = (u, v, w) of the rows, in m, in the frame of
        the phase centre p (u to the east, v to the north, w to it), of
        shape (nrows, 3): of the visibilities V(b) = sum of the flux at
        each direction s times exp(-2 pi i b . (s - p)) (b in
        wavelengths); those of a measurement set are -UVW
        (see DatasetVisibilities.from_ms).
    frequencies : Sequence of float
        The frequencies of the channels (Hz): at least two, uniform, in
        the rest frame given (not supported yet: the one channel of
        continuum visibilities).
    phase_centre : Sequence of float
        The RA and Dec of the phase centre (degrees).
    frame : str
        The rest frame of the frequencies: 'lsrk' or 'barycentric' (for
        topocentric ones, regrid them, e.g. by CASA mstransform with
        outframe='LSRK'; not supported yet: topocentric frequencies with
        the Doppler shift of the time of each row).
    rest : str or Quantity
        The rest frequency of the line, of the radio velocities of the
        channels (see make_rest; e.g. '1420.405752 MHz').

    Raises
    ------
    ValueError
        If the baselines are not finite, of shape (nrows, 3), the
        frequencies are not at least two, positive and uniform, the
        phase centre is not an RA and a Dec, the frame is not one of
        those, or the rest is not a frequency.
    """

    # The names of its arrays in files (see arrays)
    _ARRAYS = ('uvw', 'frequencies', 'phase_centre', 'frame', 'rest')

    config_titles = dict(file='File')

    config_constructors = ('from_file',)

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray]) -> UVCoverage:
        """
        Make the coverage of its arrays (see arrays; e.g. those of a
        file of visibilities).

        Parameters
        ----------
        arrays : Mapping
            The arrays, by name.

        Returns
        -------
        UVCoverage
            The coverage.

        Raises
        ------
        ValueError
            If an array is missing, or they are invalid (see the class).
        """
        missing = set(cls._ARRAYS) - set(arrays)
        if missing:
            raise ValueError(
                f"the coverage of visibilities needs the arrays "
                f"{sorted(missing)}")
        return cls(
            arrays['uvw'], arrays['frequencies'], arrays['phase_centre'],
            str(arrays['frame']), float(arrays['rest']) * astropy.units.Hz)

    @classmethod
    def from_file(cls, file: FilePath) -> UVCoverage:
        """
        Read the coverage from a numpy file (npz) of its arrays
        (see arrays; e.g. a file of visibilities,
        see DatasetVisibilities.from_file, or one of write).

        Parameters
        ----------
        file : str
            The filename.

        Returns
        -------
        UVCoverage
            The coverage.

        Raises
        ------
        ValueError
            If an array is missing, or they are invalid (see the class).
        """
        check_options(UVCoverage.from_file, locals())
        with np.load(file) as arrays:
            return cls.from_arrays(dict(arrays))

    def write(self, filename: str, overwrite: bool = False) -> None:
        """
        Write its arrays to a numpy file (npz; see from_file).

        Parameters
        ----------
        filename : str
            The filename.
        overwrite : bool, optional
            Whether to overwrite an existing file.

        Raises
        ------
        FileExistsError
            If the file exists and overwrite is false.
        """
        _savez(filename, self.arrays(), overwrite)

    def dump(
            self, prefix: str = '', dump_path: bool = True,
            overwrite: bool = False
    ) -> dict[str, Any]:
        filename = f'{prefix}coverage.npz'
        self.write(filename, overwrite)
        return dict(file=filename if dump_path else os.path.basename(filename))

    def __init__(
            self,
            uvw: npt.ArrayLike,
            frequencies: Sequence[float],
            phase_centre: Annotated[Sequence[float], Unit('deg')],
            frame: Literal[_FRAMES],
            rest: RestValue
    ):
        check_options(UVCoverage.__init__, locals())
        uvw = np.array(uvw, float)
        frequencies = np.array(frequencies, float)
        if uvw.ndim != 2 or uvw.shape[1] != 3 or not np.isfinite(uvw).all():
            raise ValueError(
                f"the baselines must be finite, one (u, v, w) for each row; "
                f"their shape is {uvw.shape}")
        # TODO: continuum visibilities, of one channel (an observation
        # of their images, without a spectral axis)
        steps = np.diff(frequencies)
        if frequencies.ndim != 1 or frequencies.size < 2 \
                or not np.all(frequencies > 0) or steps[0] == 0 \
                or not np.allclose(steps, steps[0], rtol=1e-6, atol=0):
            raise ValueError(
                "the frequencies must be at least two, positive and uniform "
                "(e.g. regridded by CASA mstransform)")
        if np.shape(phase_centre) != (2,):
            raise ValueError(
                f"the phase centre must be an RA and a Dec; it is "
                f"{phase_centre}")
        rest = make_rest(rest)
        if rest is None or rest.unit != astropy.units.Hz:
            raise ValueError(
                f"the rest of visibilities must be a frequency; it is {rest}")
        self._uvw = uvw
        self._frequencies = frequencies
        self._phase_centre = tuple(float(x) for x in phase_centre)
        self._frame = frame
        self._rest = rest

    def __eq__(self, other: object) -> bool:
        return isinstance(other, UVCoverage) and all(
            np.array_equal(a, b) for a, b in zip(
                self.arrays().values(), other.arrays().values(),
                strict=True))

    def arrays(self) -> dict[str, np.ndarray]:
        """
        Return its arrays, by name: uvw, frequencies, phase_centre,
        frame and rest (Hz).
        """
        return dict(
            uvw=self._uvw, frequencies=self._frequencies,
            phase_centre=np.array(self._phase_centre),
            frame=np.array(self._frame),
            rest=np.array(self._rest.to_value(astropy.units.Hz)))

    def nrows(self) -> int:
        """Return the number of rows."""
        return len(self._uvw)

    def nchannels(self) -> int:
        """Return the number of channels."""
        return len(self._frequencies)

    def uvw(self) -> np.ndarray:
        """Return the baselines of the rows (m), of shape (nrows, 3)."""
        return self._uvw

    def frequencies(self) -> np.ndarray:
        """Return the frequencies of the channels (Hz)."""
        return self._frequencies

    def phase_centre(self) -> tuple[float, float]:
        """Return the RA and Dec of the phase centre (degrees)."""
        return self._phase_centre

    def frame(self) -> str:
        """Return the rest frame of the frequencies."""
        return self._frame

    def rest(self) -> astropy.units.Quantity:
        """Return the rest frequency of the line (Hz)."""
        return self._rest


class DatasetVisibilities(Dataset):
    """
    Interferometric visibilities of Stokes I: their real and imaginary
    parts, and where they are measured. The parts are the items re and
    im, of shape (nchannels, nrows), with the error of each part, and
    where they are measured is their coverage (see UVCoverage).

    Its configuration is a file of the arrays of the dataset (option
    file; see from_file and dump), or a measurement set and the options
    of from_ms (option ms).

    Parameters
    ----------
    re, im : Data
        The real and imaginary parts, of shape (nchannels, nrows), with
        the error of each part (e.g. 1 / sqrt(weight) of a measurement
        set).
    coverage : UVCoverage
        Where they are measured.

    Raises
    ------
    ValueError
        If the items have no errors, or are not of the channels and rows
        of the coverage.
    """

    ndim = 2

    config_titles = dict(
        ms='Measurement set',
        field='Field',
        spw='Spectral window',
        column='Column',
        rest='Rest frequency')

    config_constructors = ('from_file', 'from_ms')

    @staticmethod
    def type() -> str:
        return 'visibilities'

    @staticmethod
    def type_title() -> str:
        return 'Visibilities (interferometer)'

    @classmethod
    def from_file(cls, file: FilePath) -> DatasetVisibilities:
        """
        Read the dataset from a numpy file (npz) of its arrays: data,
        the complex visibilities (nchannels, nrows); error, the error of
        each of their parts (nchannels, nrows); optionally mask (0 for
        the visibilities left out) and unit (e.g. 'Jy'); and those of
        its coverage (see UVCoverage.arrays). The imaginary parts may
        have errors and a mask of their own (error_im and mask_im; e.g.
        errors estimated from the scatter of each part, see from_ms),
        and then error and mask are those of the real parts.

        Parameters
        ----------
        file : str
            The filename.

        Returns
        -------
        DatasetVisibilities
            The dataset.

        Raises
        ------
        ValueError
            If an array is missing (see the class).
        """
        check_options(DatasetVisibilities.from_file, locals())
        # The arrays of the coverage now, the visibilities when first
        # used: an npz file reads each array apart
        with np.load(file) as arrays:
            names = set(arrays.files)
            missing = {'data', 'error'} - names
            if missing:
                raise ValueError(
                    f"the file of visibilities {file} has no arrays "
                    f"{sorted(missing)}")
            unit = str(arrays['unit']) if 'unit' in names else None
            coverage = UVCoverage.from_arrays({
                key: arrays[key] for key in UVCoverage._ARRAYS
                if key in names})

        def read() -> dict[str, tuple]:
            with np.load(file) as arrays:
                data, error = arrays['data'], arrays['error']
                mask = arrays['mask'] if 'mask' in names else None
                return dict(
                    re=(data.real, mask, error),
                    im=(data.imag,
                        arrays['mask_im'] if 'mask_im' in names else mask,
                        arrays['error_im'] if 'error_im' in names
                        else error))
        return cls(*_parts(read, coverage, unit), coverage)

    @classmethod
    def from_ms(
            cls,
            ms: FilePath,
            field: Annotated[int, Ge(0)] | str | None = None,
            spw: Annotated[int, Ge(0)] = 0,
            column: str = 'DATA',
            rest: str | astropy.units.Quantity | None = None,
            error: MSErrorSource = 'weights'
    ) -> DatasetVisibilities:
        """
        Read the dataset from a measurement set (python-casacore;
        see gbkfit.io.read_measurement_set): the cross-correlations of a
        field in a spectral window, as Stokes I: its own visibilities,
        or the mean of those of the parallel hands (RR and LL, or XX and
        YY), left out where either is flagged. The errors of each part
        are 1 / sqrt(weight), of WEIGHT_SPECTRUM if given, else of
        WEIGHT, or estimated from the data (see error). The visibilities
        of a measurement set are sums of exp(+2 pi i UVW . (s - p)), so
        their baselines b (see UVCoverage) are -UVW (checked against
        those that CASA predicts; see tests/data/visibilities).

        Not supported yet: several fields or spectral windows in one
        dataset (one dataset each).

        Parameters
        ----------
        ms : str
            The path of the measurement set.
        field : int or str, optional
            The field, by its index or name; may be left out if there is
            one.
        spw : int, optional
            The spectral window; by default the first.
        column : str, optional
            The column of the visibilities (e.g. 'CORRECTED_DATA').
        rest : str or Quantity, optional
            The rest frequency (see UVCoverage); by default, that of the
            source of the field (REST_FREQUENCY of the table SOURCE).
        error : str, optional
            The errors: 'weights' (by default), those of the weights of
            the set; or 'scatter', estimated from the visibilities
            themselves (for weights of the wrong scale, or that differ
            from baseline to baseline): those of a baseline at three
            consecutive times (in one scan: at most 1.5 integrations
            apart) see nearly the same sky, so V(t - 1) - 2 V(t) + V(t +
            1) is noise of 6 times the variance, without the part of the
            sky that changes linearly in time. The error of each part,
            of each baseline, is the robust dispersion (1.4826 times the
            median absolute deviation) of these over all its times and
            channels, over sqrt(6); that of baselines with fewer than 5
            is missing. The sky must change little in three integrations
            (e.g. the phase of a source 25 arcsec from the phase centre
            turns by up to 0.25 rad in 6 s at 1 km and 230 GHz: 6% of
            its flux remains in each second difference, 25% in a first
            one).

        Returns
        -------
        DatasetVisibilities
            The dataset, in Jy.

        Raises
        ------
        ValueError
            If the field, the spectral window or the column are not in
            the measurement set, it has neither Stokes I nor a pair of
            parallel hands, its frequencies are not in a rest frame of
            UVCoverage, or it has no rest frequency (see UVCoverage).
        ModuleNotFoundError
            If python-casacore is not installed.
        """
        check_options(DatasetVisibilities.from_ms, locals())
        # TODO: topocentric frequencies, with the Doppler shift of the
        # time of each row (for now, regridded to LSRK by CASA
        # mstransform)
        opened = open_measurement_set(
            ms, field=field, spw=spw, column=column, rest=rest, error=error,
            frames=_FRAMES)
        coverage = UVCoverage(
            opened.uvw, opened.frequencies, opened.phase_centre,
            opened.frame, opened.rest)

        def read() -> dict[str, tuple]:
            visibilities = opened.read()
            return dict(
                re=(visibilities.data.real, visibilities.mask,
                    visibilities.error_re),
                im=(visibilities.data.imag, visibilities.mask,
                    visibilities.error_im))
        return cls(*_parts(read, coverage, 'Jy'), coverage)

    def dump(
            self, prefix: str = '', dump_path: bool = True,
            overwrite: bool = False
    ) -> dict[str, Any]:
        filename = f'{prefix}visibilities.npz'
        re, im = self['re'], self['im']
        # Each part set apart: re + 1j im is NaN in both where either
        # is
        data = re.data().astype(complex)
        data.imag = im.data()
        arrays = dict(
            data=data, error=re.error(), mask=re.mask(),
            **self._coverage.arrays())
        # Those of the imaginary parts, if they are not those of the
        # real ones; see from_file
        if not np.array_equal(im.error(), re.error(), equal_nan=True):
            arrays['error_im'] = im.error()
        if not np.array_equal(im.mask(), re.mask()):
            arrays['mask_im'] = im.mask()
        if re.unit() is not None:
            arrays['unit'] = gbkfit.units.format_unit(re.unit())
        _savez(filename, arrays, overwrite)
        return dict(
            type=self.type(),
            file=filename if dump_path else os.path.basename(filename))

    def __init__(self, re: Data, im: Data, coverage: UVCoverage):
        check_options(DatasetVisibilities.__init__, locals())
        super().__init__(dict(re=re, im=im))
        if not (re.has_error() and im.has_error()):
            raise ValueError(
                "visibilities need the errors of their parts (e.g. 1 / "
                "sqrt(weight) of a measurement set)")
        shape = (coverage.nchannels(), coverage.nrows())
        if re.shape() != shape:
            raise ValueError(
                f"the visibilities must be of the {shape[0]} channels and the "
                f"{shape[1]} rows of their coverage; their shape is "
                f"{re.shape()}")
        self._coverage = coverage

    def coverage(self) -> UVCoverage:
        """Return where the visibilities are measured."""
        return self._coverage

    def check_blocks(self, size: Sequence[float]) -> None:
        """
        Raise ValueError unless the size is of blocks of visibilities:
        the side of square cells of the uv plane (m, as the baselines;
        see resample_blocks).
        """
        _uv_cell(size)

    def resample_blocks(
            self,
            residuals: Mapping[str, np.ndarray],
            size: Sequence[float],
            rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        """
        Return residuals of its visibilities redrawn in cells of the uv
        plane (see Dataset.resample_blocks): squares of the side of the
        size (m, as the baselines), of the rows whose baselines (u, v)
        fall in them. Each cell takes the residuals of a cell drawn at
        random from those with rows that have residuals in every channel
        and both parts; each of its rows, those of the row of that cell
        nearest its own place in its cell, in every channel and both
        parts (so that their correlations, e.g. of Hanning smoothing,
        remain). The thermal noise of visibilities is independent, which
        the covariance takes; cells of about the scale over which the
        misfit of the model correlates in the uv plane (the inverse of
        its angular size, in wavelengths: e.g. 0.7 km for 1 arcmin at
        21 cm) keep that too.
        """
        cell = _uv_cell(size)
        u, v = self._coverage.uvw()[:, 0], self._coverage.uvw()[:, 1]
        valid = np.logical_and.reduce(
            [np.isfinite(r).all(axis=0) for r in residuals.values()])
        if not valid.any():
            raise ValueError(
                "no row of the visibilities has residuals in every channel")
        corner = np.floor(np.column_stack([u, v]) / cell)
        place = np.column_stack([u, v]) - corner * cell
        _, cell_of_row = np.unique(corner, axis=0, return_inverse=True)
        cell_of_row = cell_of_row.ravel()
        donors = np.unique(cell_of_row[valid])
        drawn = donors[rng.integers(len(donors), size=cell_of_row.max() + 1)]
        # The nearest row of the drawn cell: the cells are apart in a
        # third coordinate by more than the size of a cell, so that the
        # nearest row of the place of a row in a cell is that of that
        # cell
        apart = 4 * cell
        tree = scipy.spatial.cKDTree(np.column_stack(
            [place[valid], cell_of_row[valid] * apart]))
        _, nearest = tree.query(
            np.column_stack([place, drawn[cell_of_row] * apart]))
        source = np.flatnonzero(valid)[nearest]
        return {
            key: np.where(np.isfinite(r), r[:, source], np.nan)
            for key, r in residuals.items()}

    # Visibilities do not screen their outliers
    # (see Dataset.screen_outliers), on purpose: those of visibilities
    # are interference, which varies with time and frequency on each
    # baseline, and these rows have no time. CASA's flagdata flags it
    # per baseline (e.g. its modes rflag and tfcrop), and from_ms reads
    # those flags; a screening in cells of the uv plane would be cruder,
    # and duplicate it.


def _uv_cell(size: Sequence[float]) -> float:
    """
    Return the side of the cells of the uv plane (m) of the size of the
    blocks of visibilities (see DatasetVisibilities.resample_blocks).
    Raise ValueError unless it is one positive number.
    """
    size = tuple(size)
    if len(size) != 1 or not (
            isinstance(size[0], numbers.Real)
            and not isinstance(size[0], bool) and size[0] > 0):
        raise ValueError(
            f"the size of the blocks of visibilities is the side of the "
            f"cells of the uv plane (m), one positive number; it is "
            f"{list(size)}")
    return float(size[0])


def _savez(
        filename: str, arrays: Mapping[str, np.ndarray], overwrite: bool
) -> None:
    """
    Write arrays to a numpy file (npz), unless it exists (but
    overwrite).
    """
    if os.path.exists(filename) and not overwrite:
        raise FileExistsError(f"{filename} exists")
    with open(filename, 'wb') as file:
        np.savez(file, **arrays)


class _Parts:
    """
    Reads the arrays of the two parts of visibilities once, for the data
    items of both (see _parts): read() returns those of each, by part.
    """

    def __init__(self, read: Callable[[], dict[str, tuple]]):
        self._read = read
        self._parts: dict[str, tuple] | None = None

    def part(self, name: str) -> tuple:
        """
        Return the arrays of a part ('re' or 'im'), read now if not yet.
        """
        if self._parts is None:
            self._parts = self._read()
        return self._parts[name]


def _parts(
        read: Callable[[], dict[str, tuple]],
        coverage: UVCoverage,
        unit: str | None
) -> tuple[Data, Data]:
    """
    Return the data items of the real and imaginary parts of
    visibilities of a coverage, in a unit, whose arrays read() returns,
    as they are first used (see Data.deferred and _Parts).
    """
    parts = _Parts(read)
    shape = (coverage.nchannels(), coverage.nrows())
    return tuple(
        Data.deferred(
            functools.partial(parts.part, name), shape, True, unit)
        for name in ('re', 'im'))
