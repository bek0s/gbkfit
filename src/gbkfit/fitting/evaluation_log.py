"""
The logs of a fit, from which a stopped or killed fit resumes: of its
model evaluations (see EvaluationLog), and of the outcomes of its
sub-fits (see SubFitLog); and their readers, for watching a fit as it
runs (e.g. the traces of its parameters): of its evaluations
(see read_evaluations) and of the chain of an MCMC sampler
(see read_chain).
"""

import dataclasses
import hashlib
import json
import logging
import os
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any, BinaryIO, TextIO

import numpy as np

from gbkfit.dataset import Dataset
from gbkfit.objective import Merits


__all__ = [
    'Chain',
    'EvaluationLog',
    'Evaluations',
    'SubFitLog',
    'fingerprint',
    'read_chain',
    'read_evaluations'
]


_log = logging.getLogger(__name__)

# The first line of the files of a log (of the version of their format)
_MAGIC = b'GBKFIT EVALUATIONS 2\n'

# The format of a log of sub-fits, in its first line
_SUBFITS_FORMAT = 'GBKFIT SUBFITS 2'

# The most by which the chi-square of a best fit changes when the fit is
# run again (e.g. on other threads): a tenth of the change that is one
# standard deviation of a parameter
_CHI2_TOLERANCE = 0.1

# The numbers of each evaluation
_NNUMBERS = len(Merits._fields)

# The least time between two flushes of the files (s)
_FLUSH_INTERVAL = 1.0


class EvaluationLog:
    """
    A file of the model evaluations of a fit, written as it runs: the
    free values of each point the fitter asks about, with its numbers
    (see Merits). A fit that resumes from it (see resume) runs again
    with the same configuration, data and seed, so that its fitter asks
    for the same points: they are answered from the log while they match
    it exactly, then evaluated (and logged). The log keeps the
    fingerprint of the data (see fingerprint): a fit of other data
    (e.g. their files changed since) cannot resume from it. The result
    is that of the fit had it not stopped; the replay costs only the
    fitter's own work.

    The fit problem logs the evaluations of every fitter. Those of least
    squares, which ask for residuals, are logged without them (too many
    to log), so that they cannot be replayed: a least-squares fit that
    resumes starts again, and writes the log anew (fit from its best
    point instead, e.g. best.yaml of the fit task).

    Beside it, '<name>-chain<ext>' holds the steps of the chain of an
    MCMC sampler (see record_chain), written as it runs; a resumed fit
    writes it again as its replay runs the chain again.
    '<name>-subfits.jsonl' holds the outcomes of the sub-fits of a
    fitter (see subfits; e.g. the starts of multistart), which a resumed
    fit takes as they are.

    The files: a first line naming the format, a line of JSON (the names
    of the free elements and the fingerprint of the data; of a chain,
    also its walkers), then rows of float64. A row cut short (a fit
    killed while writing it) is ignored.

    Parameters
    ----------
    filename : str
        The file, written anew.
    """

    def __init__(self, filename: str):
        self._filename = filename
        self._chain_filename = '{0}-chain{1}'.format(
            *os.path.splitext(filename))
        self._rows = np.empty((0, 0))
        self._header = 0
        self._next = 0
        self._replaying = False
        self._names: tuple[str, ...] | None = None
        self._data: str | None = None
        self._file: BinaryIO | None = None
        self._chain_file: BinaryIO | None = None
        self._flushed = time.perf_counter()
        self._subfits = SubFitLog(
            '{0}-subfits.jsonl'.format(os.path.splitext(filename)[0]))

    @classmethod
    def resume(cls, filename: str) -> EvaluationLog:
        """
        Return the log of a fit to resume: its evaluations are replayed,
        and the new ones are appended to it.

        Raises
        ------
        ValueError
            If the file is not a log of evaluations (of this version).
        """
        log = cls(filename)
        header, rows, size = _read(filename, chain=False)
        log._names = tuple(header['names'])
        log._data = header.get('data')
        log._rows = rows
        log._header = size
        log._replaying = len(log._rows) > 0
        log._subfits = SubFitLog.resume(log._subfits.filename())
        return log

    def filename(self) -> str:
        """Return the file of the log."""
        return self._filename

    def nreplayed(self) -> int:
        """
        Return the number of evaluations answered from the log so far.
        """
        return self._next

    def subfits(self) -> SubFitLog:
        """Return the log of the outcomes of the sub-fits of the fit."""
        return self._subfits

    def begin(self, names: Sequence[str], data: str | None = None) -> None:
        """
        Open the files for a fit of the free elements of the given names
        (see FitProblem), of the data of the given fingerprint
        (see fingerprint), if known.

        Raises
        ------
        ValueError
            If the log of a fit to resume has other free elements, or
            other data.
        """
        names = tuple(names)
        if self._names is not None and self._names != names:
            raise ValueError(
                f"{self._filename}: the log is of a fit of other free "
                f"elements: {list(self._names)}, not {list(names)}")
        if None not in (self._data, data) and self._data != data:
            raise ValueError(
                f"{self._filename}: the log is of a fit of other data (their "
                f"files changed since?): fit them anew")
        self._names = names
        self._data = data
        if self._replaying:
            self._file = open(self._filename, 'r+b')
        else:
            self._file = open(self._filename, 'wb')
            self._file.write(_MAGIC)
            self._file.write(
                json.dumps(dict(names=names, data=data)).encode() + b'\n')
            self._file.flush()
            self._header = self._file.tell()
        self._chain_file = None

    def replay(self, x: np.ndarray) -> Merits | None:
        """
        Return the numbers of the next evaluation of the log, if it is
        at the given free values; else None, and the replay ends (the
        rest of the log is dropped).
        """
        if not self._replaying:
            return None
        if self._next < len(self._rows):
            row = self._rows[self._next]
            if np.array_equal(row[:-_NNUMBERS], x):
                self._next += 1
                return Merits(*row[-_NNUMBERS:].tolist())
            _log.warning(
                "%s: the fit asked for another point than the log at "
                "evaluation %d (of %d logged): it goes on from there without "
                "the log", self._filename, self._next + 1, len(self._rows))
        else:
            _log.info(
                "%s: %d evaluations replayed; the fit goes on",
                self._filename, self._next)
        self._end_replay()
        return None

    def append(self, x: np.ndarray, merits: Merits) -> None:
        """
        Log an evaluation. In the log of a fit that resumes, it ends the
        replay if it lasts (the rest of the log is dropped): that of a
        fit that does not replay it (least squares) is written anew.
        """
        assert self._file is not None
        if self._replaying:
            self._end_replay()
        self._file.write(np.concatenate(
            [np.asarray(x, dtype=np.float64), merits]).tobytes())
        self._flush_now_and_then()

    def record_chain(
            self,
            positions: np.ndarray,
            log_probs: np.ndarray
    ) -> None:
        """
        Write a step of the chain of an MCMC sampler: the position of
        each walker (one per row) and its log-probability.
        """
        positions = np.asarray(positions, dtype=np.float64)
        if self._chain_file is None:
            self._chain_file = open(self._chain_filename, 'wb')
            self._chain_file.write(_MAGIC)
            self._chain_file.write(json.dumps(dict(
                names=self._names, nwalkers=len(positions))).encode() + b'\n')
            self._chain_file.flush()
        self._chain_file.write(np.column_stack(
            [positions, np.asarray(log_probs, dtype=np.float64)]).tobytes())
        self._flush_now_and_then()

    def close(self) -> None:
        """Flush and close the files."""
        for file in (self._file, self._chain_file):
            if file is not None:
                file.close()
        self._file = self._chain_file = None
        self._subfits.close()

    def _end_replay(self) -> None:
        """Drop the rest of the log, and append to it from here."""
        assert self._file is not None
        self._replaying = False
        self._file.seek(self._header + self._next * self._rows.shape[1] * 8)
        self._file.truncate()

    def _flush_now_and_then(self) -> None:
        """Flush the files if the last flush is old enough."""
        now = time.perf_counter()
        if now - self._flushed >= _FLUSH_INTERVAL:
            for file in (self._file, self._chain_file):
                if file is not None:
                    file.flush()
            self._flushed = now


@dataclasses.dataclass(frozen=True)
class Evaluations:
    """
    The model evaluations of a fit, from its log (see read_evaluations).

    Attributes
    ----------
    names : tuple of str
        The names of the free elements.
    values : np.ndarray
        The free values of each evaluation (evaluations, free elements).
    chi2, log_likelihood, aicp : np.ndarray
        The numbers of each evaluation (see Merits).
    """
    names: tuple[str, ...]
    values: np.ndarray
    chi2: np.ndarray
    log_likelihood: np.ndarray
    aicp: np.ndarray


@dataclasses.dataclass(frozen=True)
class Chain:
    """
    The chain of an MCMC sampler of a fit, from its log
    (see read_chain).

    Attributes
    ----------
    names : tuple of str
        The names of the free elements.
    positions : np.ndarray
        The position of each walker at each step (steps, walkers, free
        elements).
    log_probs : np.ndarray
        Their log-probabilities (steps, walkers).
    """
    names: tuple[str, ...]
    positions: np.ndarray
    log_probs: np.ndarray


def read_evaluations(filename: str, start: int = 0) -> Evaluations:
    """
    Read the model evaluations of a fit from its log
    (see EvaluationLog), also while the fit writes it: those from the
    given one on, written whole.

    Parameters
    ----------
    filename : str
        The file of the log (e.g. logs/evaluations.bin of the fit task).
    start : int, optional
        The index of the first evaluation to read (e.g. the number read
        so far, to read only the new ones).

    Returns
    -------
    Evaluations
        The evaluations (none if the log has no more).

    Raises
    ------
    ValueError
        If the file is not a log of evaluations (of this version), or
        start is negative.
    """
    header, rows, _ = _read(filename, chain=False, start=start)
    nfree = len(header['names'])
    return Evaluations(
        names=tuple(header['names']), values=rows[:, :nfree],
        chi2=rows[:, nfree], log_likelihood=rows[:, nfree + 1],
        aicp=rows[:, nfree + 2])


def read_chain(filename: str, start: int = 0) -> Chain:
    """
    Read the chain of an MCMC sampler of a fit from its log
    (see EvaluationLog.record_chain), also while the fit writes it: its
    steps from the given one on, written whole.

    Parameters
    ----------
    filename : str
        The file of the log (e.g. logs/evaluations-chain.bin of the fit
        task).
    start : int, optional
        The index of the first step to read (e.g. the number read so
        far, to read only the new ones).

    Returns
    -------
    Chain
        The steps (none if the log has no more).

    Raises
    ------
    ValueError
        If the file is not a log of a chain (of this version), or start
        is negative.
    """
    header, rows, _ = _read(filename, chain=True, start=start)
    nfree = len(header['names'])
    steps = rows.reshape(len(rows), header['nwalkers'], nfree + 1)
    return Chain(
        names=tuple(header['names']), positions=steps[..., :nfree],
        log_probs=steps[..., nfree])


def fingerprint(datasets: Sequence[Dataset]) -> str:
    """
    Return the fingerprint of the data of a fit (see EvaluationLog): of
    the arrays of each data item of each dataset (values, mask, errors
    and the footprint of the dataset on them).

    Parameters
    ----------
    datasets : Sequence of Dataset
        The datasets of the fit.

    Returns
    -------
    str
        The fingerprint (a SHA-256 digest, in hexadecimal).
    """
    digest = hashlib.sha256()
    for dataset in datasets:
        for key in sorted(dataset):
            item = dataset[key]
            digest.update(key.encode())
            for array in (item.data(), item.mask(), item.error(),
                          dataset.footprint_of(key)):
                if array is not None:
                    digest.update(f'{array.dtype}{array.shape}'.encode())
                    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


class SubFitLog:
    """
    A file of the outcomes of the sub-fits of a fit (e.g. the refits of
    a bootstrap, or the starts of multistart), each written as its
    sub-fit finishes: a fit that resumes from it takes them as they are,
    and runs only the others. The log keeps what the sub-fits are made
    of (see begin): a fit whose sub-fits are made of anything else
    cannot resume from it. Writes can come from several threads.

    The file: a line of JSON, of the format and what the sub-fits are
    made of, then one per outcome, {index, outcome}. A line cut short (a
    fit killed while writing it) is ignored.

    Parameters
    ----------
    filename : str
        The file, written anew (on the first outcome; see resume).
    """

    def __init__(self, filename: str):
        self._filename = filename
        self._outcomes: dict[int, dict[str, Any]] = {}
        self._header: dict[str, Any] | None = None
        self._file: TextIO | None = None
        self._lock = threading.Lock()
        # Whether the file is that of a log it resumes, appended to
        self._resumed = False

    @classmethod
    def resume(cls, filename: str) -> SubFitLog:
        """
        Return the log of a fit to resume: its outcomes (none if the
        file does not exist or is empty, e.g. of a fit killed before its
        first outcome), to which the new ones are appended.

        Raises
        ------
        ValueError
            If the file is not a log of sub-fits (of this version).
        """
        log = cls(filename)
        if os.path.exists(filename) and os.path.getsize(filename) > 0:
            log._header, log._outcomes = _read_subfits(filename)
            log._resumed = True
        return log

    def filename(self) -> str:
        """Return the file of the log."""
        return self._filename

    def begin(
            self,
            options: Mapping[str, Any],
            chi2: float | None = None
    ) -> None:
        """
        Give what the sub-fits are made of, before the first outcome.

        Parameters
        ----------
        options : Mapping
            What the outcome of each sub-fit depends on, by name (JSON
            values): not their number, as a fit can resume with more.
        chi2 : float, optional
            The chi-square of the best fit they start from, if any. That
            of a log to resume can differ by a tenth, as a fit that runs
            again ends within its round-off.

        Raises
        ------
        ValueError
            If those of the log of a fit to resume are made of anything
            else.
        """
        # As the file gives them back (e.g. tuples as lists)
        header = json.loads(json.dumps(dict(
            format=_SUBFITS_FORMAT, options=options, chi2=chi2)))
        if self._header is None:
            self._header = header
            return
        ours, logged = header['options'], self._header['options']
        changed = [
            name for name in {**ours, **logged}
            if ours.get(name) != logged.get(name)]
        if not _same_chi2(header['chi2'], self._header['chi2']):
            changed.append('best fit')
        if changed:
            raise ValueError(
                f"{self._filename}: the log is of another "
                f"{', '.join(changed)}: delete it to start anew")

    def outcomes(self) -> dict[int, dict[str, Any]]:
        """Return the outcomes, by the index of their sub-fit."""
        return dict(self._outcomes)

    def append(self, index: int, outcome: Mapping[str, Any]) -> None:
        """
        Write the outcome of a sub-fit (a dictionary of JSON values),
        once the log has begun.
        """
        with self._lock:
            if self._file is None:
                self._file = self._open()
            self._outcomes[index] = dict(outcome)
            self._write(index, outcome)
            self._file.flush()

    def close(self) -> None:
        """Close the file."""
        with self._lock:
            if self._file is not None:
                self._file.close()
            self._file = None

    def _open(self) -> TextIO:
        """
        Open the file: that of the log it resumes, to append to (after
        a line cut short, on a line of its own; its outcomes are never
        rewritten, which a fit killed meanwhile would lose), or anew.
        """
        if not self._resumed:
            assert self._header is not None
            file = open(self._filename, 'w', encoding='utf-8')
            file.write(json.dumps(self._header) + '\n')
            return file
        with open(self._filename, 'rb') as file:
            file.seek(-1, os.SEEK_END)
            ends_line = file.read(1) == b'\n'
        file = open(self._filename, 'a', encoding='utf-8')
        if not ends_line:
            file.write('\n')
        return file

    def _write(self, index: int, outcome: Mapping[str, Any]) -> None:
        """Write a line of an outcome."""
        assert self._file is not None
        self._file.write(json.dumps(dict(index=index, outcome=outcome)) + '\n')


def _read(
        filename: str,
        chain: bool,
        start: int = 0
) -> tuple[dict[str, Any], np.ndarray, int]:
    """
    Return the header of a log of evaluations, or of a chain (its line
    of JSON), its records from the given one on, written whole (one per
    row: of an evaluation, its free values and numbers; of a step of a
    chain, the free values and log-probability of each walker), and the
    size of its header (bytes).
    """
    if start < 0:
        raise ValueError(f"start must not be negative; it is {start}")
    kind = 'a chain' if chain else 'evaluations'
    with open(filename, 'rb') as file:
        if file.readline() != _MAGIC:
            raise ValueError(
                f"{filename} is not a log of {kind} of this version of "
                f"GBKFIT")
        header = json.loads(file.readline())
        if ('nwalkers' in header) != chain:
            raise ValueError(f"{filename} is not a log of {kind}")
        size = file.tell()
        nfree = len(header['names'])
        width = (
            header['nwalkers'] * (nfree + 1) if chain else nfree + _NNUMBERS)
        offset = size + start * width * 8
        count = (
            max(0, os.fstat(file.fileno()).st_size - offset)
            // (width * 8) * width)
        file.seek(offset)
        values = np.fromfile(file, dtype=np.float64, count=count)
    return header, values.reshape(-1, width), size


def _same_chi2(first: float | None, second: float | None) -> bool:
    """
    Check whether two chi-squares are of one best fit (None: there is
    none).
    """
    if first is None or second is None:
        return first is second
    return abs(first - second) <= _CHI2_TOLERANCE


def _read_subfits(
        filename: str
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """
    Return the first line of a log of sub-fits (see SubFitLog.begin),
    and its outcomes, by index.
    """
    with open(filename, encoding='utf-8') as file:
        lines = file.read().split('\n')
    try:
        header = json.loads(lines[0])
    except json.JSONDecodeError:
        header = {}
    if header.get('format') != _SUBFITS_FORMAT:
        raise ValueError(
            f"{filename} is not a log of sub-fits of this version of GBKFIT")
    outcomes = {}
    for line in lines[1:]:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            # Cut short, or the empty end
            continue
        outcomes[int(record['index'])] = record['outcome']
    return header, outcomes
