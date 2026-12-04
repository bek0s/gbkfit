"""
Measurement sets of CASA: the interferometric visibilities of a field in
a spectral window, as Stokes I, with their errors and where they are
measured (see read_measurement_set). They are read by python-casacore,
which is optional: it is imported only when a measurement set is read.
"""

import dataclasses
import os.path
from collections.abc import Sequence
from typing import Annotated, Any, Literal, TypeAlias

import astropy.units
import numpy as np

from gbkfit.config import Choices, InputError
from gbkfit.grid import RestFrame
from gbkfit.utils.numutils import MAD_TO_STD


__all__ = [
    'MSErrorSource',
    'MSVisibilities',
    'OpenedMeasurementSet',
    'open_measurement_set',
    'read_measurement_set'
]


# Where the errors of the visibilities of a measurement set come from
# (see read_measurement_set)
MSErrorSource: TypeAlias = Annotated[
    Literal['weights', 'scatter'],
    Choices(weights='From the weights', scatter='From the scatter')]

# The rest frames of measurement sets (see RestFrame), by their codes
# (MEAS_FREQ_REF), and the name CASA gives each (e.g. to mstransform)
_MS_FRAMES = {
    0: RestFrame.SOURCE,
    1: RestFrame.LSRK,
    2: RestFrame.LSRD,
    3: RestFrame.BARYCENTRIC,
    4: RestFrame.GEOCENTRIC,
    5: RestFrame.TOPOCENTRIC,
    6: RestFrame.GALACTOCENTRIC,
    7: RestFrame.LOCAL_GROUP,
    8: RestFrame.CMB_DIPOLE}
_CASA_NAMES = {
    RestFrame.SOURCE: 'REST',
    RestFrame.LSRK: 'LSRK',
    RestFrame.LSRD: 'LSRD',
    RestFrame.BARYCENTRIC: 'BARY',
    RestFrame.GEOCENTRIC: 'GEO',
    RestFrame.TOPOCENTRIC: 'TOPO',
    RestFrame.GALACTOCENTRIC: 'GALACTO',
    RestFrame.LOCAL_GROUP: 'LGROUP',
    RestFrame.CMB_DIPOLE: 'CMB'}

# The codes of the Stokes I and of the pairs of parallel hands
# (I = (a + b) / 2) of the measurement sets (CORR_TYPE)
_MS_STOKES_I = 1
_MS_PARALLEL_HANDS = ((5, 8), (9, 12))


@dataclasses.dataclass(frozen=True)
class MSVisibilities:
    """
    The visibilities of a field of a measurement set in a spectral
    window, as Stokes I, and where they are measured
    (see read_measurement_set).

    Attributes
    ----------
    data : np.ndarray
        The complex visibilities (Jy), of shape (nchannels, nrows).
    mask : np.ndarray
        True where they are valid (flagged in none of the products of
        which they are made), of their shape.
    error_re, error_im : np.ndarray
        The errors of their real and imaginary parts, of their shape
        (inf where the weight is 0; NaN where they cannot be estimated
        from the scatter).
    uvw : np.ndarray
        The baselines b of the rows (m), of shape (nrows, 3): -UVW
        (see read_measurement_set).
    frequencies : np.ndarray
        The frequencies of the channels (Hz).
    phase_centre : np.ndarray
        The RA and Dec of the phase centre of the field (degrees).
    frame : RestFrame or None
        The rest frame of the frequencies; None if the set gives a code
        of none.
    rest : str or Quantity
        The rest frequency of the line: that given, or that of the
        source of the field (see read_measurement_set).
    """
    data: np.ndarray
    mask: np.ndarray
    error_re: np.ndarray
    error_im: np.ndarray
    uvw: np.ndarray
    frequencies: np.ndarray
    phase_centre: np.ndarray
    frame: RestFrame | None
    rest: str | astropy.units.Quantity


@dataclasses.dataclass(frozen=True)
class OpenedMeasurementSet:
    """
    A field of a measurement set in a spectral window, opened
    (see open_measurement_set): where its visibilities are measured,
    read from its subtables and the baselines of its rows, and how they
    are read after (see read), without them.

    Attributes
    ----------
    uvw, frequencies, phase_centre, frame, rest
        As those of MSVisibilities.
    """
    uvw: np.ndarray
    frequencies: np.ndarray
    phase_centre: np.ndarray
    frame: RestFrame | None
    rest: str | astropy.units.Quantity
    # The set, the query of its rows, the column of the visibilities,
    # the products of a row whose mean is Stokes I (see _stokes_i) and
    # the source of the errors
    ms: str = dataclasses.field(repr=False)
    query: str = dataclasses.field(repr=False)
    column: str = dataclasses.field(repr=False)
    stokes_i: tuple[int, ...] = dataclasses.field(repr=False)
    error: MSErrorSource = dataclasses.field(repr=False)

    def read(self) -> MSVisibilities:
        """
        Read the visibilities (see read_measurement_set).

        Raises
        ------
        ValueError
            If the set no longer has the rows it was opened with.
        """
        tables = _casacore_tables()
        with tables.table(self.ms, ack=False) as main:
            rows = main.query(self.query)
            if rows.nrows() != len(self.uvw):
                raise InputError(
                    f"{self.ms}: the measurement set changed after it was "
                    f"opened; load it again")
            visibilities = rows.getcol(self.column)
            flags = (
                rows.getcol('FLAG') | rows.getcol('FLAG_ROW')[:, None, None])
            spectrum = (
                'WEIGHT_SPECTRUM' in rows.colnames()
                and rows.iscelldefined('WEIGHT_SPECTRUM', 0))
            weights = (
                rows.getcol('WEIGHT_SPECTRUM') if spectrum
                else rows.getcol('WEIGHT')[:, None, :])
            baselines = rows.getcol('ANTENNA1'), rows.getcol('ANTENNA2')
            times = rows.getcol('TIME'), rows.getcol('INTERVAL')
            rows.close()
        stokes, sigma, mask = _ms_stokes_i(
            visibilities, flags, weights, self.stokes_i)
        sigma_re = sigma_im = sigma
        if self.error == 'scatter':
            sigma_re, sigma_im = _scatter_errors(
                np.where(mask, stokes, np.nan), *baselines, *times)
        # Read by row, as the set stores them; returned by channel, of
        # shape (nchannels, nrows), as gbkfit holds visibilities
        return MSVisibilities(
            stokes.T, mask.T, sigma_re.T, sigma_im.T, self.uvw,
            self.frequencies, self.phase_centre, self.frame, self.rest)


def read_measurement_set(
        ms: str,
        *,
        field: int | str | None = None,
        spw: int = 0,
        column: str = 'DATA',
        rest: str | astropy.units.Quantity | None = None,
        error: MSErrorSource = 'weights',
        frames: Sequence[str] | None = None
) -> MSVisibilities:
    """
    Read the cross-correlations of a field of a measurement set in a
    spectral window (python-casacore), as Stokes I: its own
    visibilities, or the mean of those of the parallel hands (RR and LL,
    or XX and YY), left out where either is flagged. The visibilities of
    a measurement set are sums of exp(+2 pi i UVW . (s - p)), so their
    baselines b are -UVW (checked against those that CASA predicts;
    see tests/data/visibilities).

    Not supported yet: several fields or spectral windows at once.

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
        The rest frequency of the line; by default, that of the source
        of the field (REST_FREQUENCY of the table SOURCE).
    error : MSErrorSource, optional
        The errors of each part: 'weights' (by default),
        1 / sqrt(weight), of WEIGHT_SPECTRUM if given, else of WEIGHT;
        or 'scatter', estimated from the visibilities themselves
        (see _scatter_errors).
    frames : Sequence of str, optional
        The rest frames of the frequencies that are accepted (values of
        RestFrame), if not any (checked before the visibilities are
        read).

    Returns
    -------
    MSVisibilities
        The visibilities.

    Raises
    ------
    ValueError
        If the field, the spectral window or the column are not in the
        measurement set, it has neither Stokes I nor a pair of parallel
        hands, its frequencies are not in one of the frames, or it has
        no rest frequency and none is given.
    ModuleNotFoundError
        If python-casacore is not installed.
    """
    return open_measurement_set(
        ms, field=field, spw=spw, column=column, rest=rest, error=error,
        frames=frames).read()


def open_measurement_set(
        ms: str,
        *,
        field: int | str | None = None,
        spw: int = 0,
        column: str = 'DATA',
        rest: str | astropy.units.Quantity | None = None,
        error: MSErrorSource = 'weights',
        frames: Sequence[str] | None = None
) -> OpenedMeasurementSet:
    """
    Open a field of a measurement set in a spectral window, as
    read_measurement_set reads it (the same options): where its
    visibilities are measured (its subtables and the baselines of its
    rows), and every check of them, without reading the visibilities,
    which are read after (see OpenedMeasurementSet.read).

    Parameters
    ----------
    ms, field, spw, column, rest, error, frames
        See read_measurement_set.

    Returns
    -------
    OpenedMeasurementSet
        The field, opened.

    Raises
    ------
    ValueError, ModuleNotFoundError
        As read_measurement_set.
    """
    tables = _casacore_tables()

    # TODO: several fields or spectral windows at once (for now, one
    # read of each)
    def subtable(name: str) -> Any:
        return tables.table(os.path.join(ms, name), ack=False)
    with subtable('FIELD') as fields:
        names = list(fields.getcol('NAME'))
        index = _ms_field(ms, field, names)
        phase_centre = np.degrees(fields.getcol('PHASE_DIR')[index, 0])
        source = fields.getcol('SOURCE_ID')[index]
    with subtable('SPECTRAL_WINDOW') as windows:
        if not 0 <= spw < windows.nrows():
            raise InputError(
                f"{ms}: {windows.nrows()} spectral windows; spw {spw} is "
                f"not one", ['spw'])
        frequencies = windows.getcell('CHAN_FREQ', spw)
        code = int(windows.getcell('MEAS_FREQ_REF', spw))
        frame = _MS_FRAMES.get(code)
    if frames is not None and frame not in frames:
        found = f"one of code {code}" if frame is None else frame
        raise InputError(
            f"{ms}: the frequencies must be in the rest frame "
            f"{' or '.join(frames)}; they are in {found} (regrid them, "
            f"e.g. by CASA mstransform with "
            f"outframe='{_CASA_NAMES[frames[0]]}')")
    with subtable('DATA_DESCRIPTION') as descriptions:
        spws = list(descriptions.getcol('SPECTRAL_WINDOW_ID'))
        if spw not in spws:
            raise InputError(
                f"{ms}: spectral window {spw} has no data (no row of the "
                f"table DATA_DESCRIPTION)", ['spw'])
        description = spws.index(spw)
        polarization = descriptions.getcell('POLARIZATION_ID', description)
    with subtable('POLARIZATION') as polarizations:
        stokes_i = _stokes_i(ms, polarizations.getcell(
            'CORR_TYPE', polarization))
    if rest is None:
        rest = _ms_rest(ms, subtable, source)
    query = (
        f'FIELD_ID == {index} && DATA_DESC_ID == {description} '
        f'&& ANTENNA1 != ANTENNA2')
    with tables.table(ms, ack=False) as main:
        if column not in main.colnames():
            raise InputError(f"{ms}: no column {column}", ['column'])
        rows = main.query(query)
        uvw = -rows.getcol('UVW')
        rows.close()
    return OpenedMeasurementSet(
        uvw, frequencies, phase_centre, frame, rest, ms, query, column,
        stokes_i, error)


def _casacore_tables() -> Any:
    """
    Return the tables of python-casacore, or raise ModuleNotFoundError.
    """
    try:
        from casacore import tables
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "reading measurement sets needs python-casacore: pip "
            "install 'gbkfit[casacore]'") from e
    return tables


def _ms_field(ms: str, field: int | str | None, names: list[str]) -> int:
    """Return the index of a field of a measurement set of the names."""
    if field is None:
        if len(names) != 1:
            raise InputError(f"{ms}: fields {names}; give one", ['field'])
        return 0
    if isinstance(field, str):
        if field not in names:
            raise InputError(
                f"{ms}: fields {names}, not {field!r}", ['field'])
        return names.index(field)
    if not 0 <= field < len(names):
        raise InputError(
            f"{ms}: {len(names)} fields; field {field} is not one",
            ['field'])
    return field


def _ms_rest(
        ms: str, subtable: Any, source: int
) -> astropy.units.Quantity:
    """
    Return the rest frequency of a source of a measurement set (the
    first of the table SOURCE, if it has one).
    """
    error = InputError(
        f"{ms}: no rest frequency for the field; give it", ['rest'])
    try:
        with subtable('SOURCE') as sources:
            rows = [i for i, x in enumerate(sources.getcol('SOURCE_ID'))
                    if x == source]
            if (not rows or 'REST_FREQUENCY' not in sources.colnames()
                    or not sources.iscelldefined('REST_FREQUENCY', rows[0])):
                raise error
            values = sources.getcell('REST_FREQUENCY', rows[0])
    except RuntimeError as e:
        raise error from e
    if len(values) == 0:
        raise error
    return float(values[0]) * astropy.units.Hz


def _scatter_errors(
        visibilities: np.ndarray,
        antenna1: np.ndarray,
        antenna2: np.ndarray,
        time: np.ndarray,
        interval: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the errors of the real and the imaginary parts of
    visibilities of shape (nrows, nchannels) (NaN where flagged),
    estimated from the second differences of those of each baseline at
    consecutive times.

    Those of a baseline at three consecutive times (in one scan: at most
    1.5 integrations apart) see nearly the same sky, so

        V(t - 1) - 2 V(t) + V(t + 1)

    is noise of 6 times the variance, without the part of the sky that
    changes linearly in time. The error of each part, of each baseline,
    is the robust dispersion (1.4826 times the median absolute
    deviation) of these over all its times and channels, over sqrt(6);
    that of baselines with fewer than 5 is missing (NaN).
    """
    errors = np.full((2,) + visibilities.shape, np.nan)
    baselines = antenna1 * (antenna2.max() + 1) + antenna2
    for baseline in np.unique(baselines):
        rows = np.flatnonzero(baselines == baseline)
        rows = rows[np.argsort(time[rows])]
        # The triples of consecutive times in one scan
        apart = np.diff(time[rows]) <= 1.5 * np.maximum(
            interval[rows[1:]], interval[rows[:-1]])
        middle = np.flatnonzero(apart[:-1] & apart[1:]) + 1
        differences = (
            visibilities[rows[middle - 1]] - 2 * visibilities[rows[middle]]
            + visibilities[rows[middle + 1]])
        for part, values in enumerate((differences.real, differences.imag)):
            values = values[np.isfinite(values)]
            if values.size >= 5:
                deviation = np.median(np.abs(values - np.median(values)))
                errors[part][rows] = MAD_TO_STD * deviation / np.sqrt(6)
    return errors[0], errors[1]


def _ms_stokes_i(
        visibilities: np.ndarray,
        flags: np.ndarray,
        weights: np.ndarray,
        stokes_i: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return the Stokes I of the visibilities of a measurement set, of
    shape (nrows, nchannels, nproducts), its errors (of each part), and
    its mask, of shape (nrows, nchannels): the mean of the products of
    the indices given (see _stokes_i), where none is flagged.
    """
    with np.errstate(divide='ignore'):
        sigmas = np.where(weights > 0, 1 / np.sqrt(weights), np.inf)
    sigmas = np.broadcast_to(sigmas, visibilities.shape)
    n = len(stokes_i)
    stokes = sum(visibilities[..., i] for i in stokes_i) / n
    error = np.sqrt(sum(sigmas[..., i] ** 2 for i in stokes_i)) / n
    flagged = np.any(flags[..., list(stokes_i)], axis=-1)
    return stokes, error, ~flagged


def _stokes_i(ms: str, products: Sequence[int]) -> tuple[int, ...]:
    """
    Return the indices of the products of a row of a measurement set
    (CASA codes) whose mean is Stokes I: that of Stokes I, or those of a
    pair of parallel hands.

    Raises
    ------
    ValueError
        If it has neither.
    """
    products = list(products)
    if _MS_STOKES_I in products:
        return (products.index(_MS_STOKES_I),)
    for a, b in _MS_PARALLEL_HANDS:
        if a in products and b in products:
            return products.index(a), products.index(b)
    raise _products_error(ms, products)


def _products_error(ms: str, products: Sequence[int]) -> ValueError:
    """
    Return the error of the products of a row of a measurement set (CASA
    codes) that have neither Stokes I nor a pair of parallel hands.
    """
    return InputError(
        f"{ms}: neither Stokes I nor a pair of parallel hands; its "
        f"products are {list(products)} (CASA codes)")
