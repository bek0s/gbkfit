"""
Workers in the ranks of an MPI job, and the launcher of programs with
them (see main).
"""

import collections
import concurrent.futures
import itertools
import os
import pickle
import runpy
import sys
import threading
import time
import traceback
import typing
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple, Self

from pydantic import PositiveInt
import threadpoolctl

from gbkfit.config import check_options
from gbkfit.control import StopControl
from gbkfit.driver import Driver
from gbkfit.objective import Objective
from ._workers import (
    CopyParts, Drivers, Placement, PolledFlag, Worker, copy_parts,
    dump_placements, objective_on, own_placement, placement_drivers)
from .pool import Workers

if typing.TYPE_CHECKING:
    from mpi4py import MPI


__all__ = [
    'WorkersMPI'
]


# Whether the program runs under the launcher of GBKFIT (see main), and
# the keys of the pools of its workers
_launched = False
_pool_keys = itertools.count()

# The tag of the messages of the first rank to a worker. As a function
# runs on a worker, the first rank sends it stops, and the other pools
# of the program may send it messages of their own (see _serve); the
# replies of each pool have a tag of their own (see _reply_tag)
_TO_WORKER = 1

# The lock of the calls of MPI of the first rank, from several threads,
# and how often a thread of a worker looks for its reply (s)
_lock = threading.Lock()
_REPLY_POLL_INTERVAL = 0.001


class WorkersMPI(Workers):
    """
    Workers in the processes (ranks) of an MPI job, one on each rank but
    the first. The first rank runs the program, started by the launcher
    of GBKFIT (see main), e.g. with 4 workers::

        mpiexec -n 5 python -m gbkfit.parallel script.py [arguments]
        mpiexec -n 5 python -m gbkfit.parallel -m module [arguments]

    The ranks of the workers serve every pool of the program, each with
    its copy of the objective, which goes to it pickled (see Objective).
    Like processes (see WorkersProcesses), they evaluate at the same
    time the parts of the models that run in Python and models on the
    host, and run stoppable functions at once (e.g. sub-fits), on the
    machines of the job. The functions go to them pickled too, by name:
    those of the script itself (its __main__) cannot be found there.

    Parameters
    ----------
    drivers : Sequence of Placement, optional
        The placement of the copy of each worker (one per rank but the
        first); by default, the drivers of the objective.
    threads : int, optional
        The threads of the host of each worker (of the kernels of the
        host driver, and of BLAS); by default, those of its rank.

    Raises
    ------
    ValueError
        If drivers gives no placements.
    """

    requires = {'mpi4py': "pip install 'gbkfit[mpi]'"}

    # Configurations name the drivers of the placements, see Workers
    config_options = {'drivers': Sequence[str | Driver] | None}

    @staticmethod
    def type() -> str:
        return 'mpi'

    @staticmethod
    def type_title() -> str:
        return 'MPI job'

    def __init__(
            self,
            drivers: Sequence[Placement] | None = None,
            threads: PositiveInt | None = None
    ):
        check_options(WorkersMPI.__init__, locals())
        if drivers is not None and not drivers:
            raise ValueError("drivers must give at least one placement")
        self._drivers = None if drivers is None else tuple(drivers)
        self._threads = threads

    def dump(self) -> dict[str, Any]:
        info: dict[str, Any] = {}
        if self._drivers is not None:
            info['drivers'] = dump_placements(self._drivers)
        if self._threads is not None:
            info['threads'] = self._threads
        return info

    def check(self, objective: Objective) -> None:
        # The number of workers is that of the job, known only under its
        # launcher, so that the configuration of a run on a cluster
        # loads anywhere, e.g. to be evaluated on a login node
        for placement in self._drivers or ():
            placement_drivers(objective, placement)

    def placements(self, objective: Objective) -> list[Drivers]:
        nworkers = _job_size() - 1
        if self._drivers is None:
            return [own_placement(objective)] * nworkers
        if len(self._drivers) != nworkers:
            raise ValueError(
                f"drivers must give a placement for each of the {nworkers} "
                f"workers (the ranks of the job but the first); it gives "
                f"{len(self._drivers)}")
        return [placement_drivers(objective, p) for p in self._drivers]

    def launch(
            self,
            objective: Objective,
            placements: Sequence[Drivers]
    ) -> list[Worker]:
        from mpi4py import MPI
        key = next(_pool_keys)
        return [
            _MPIWorker(
                MPI.COMM_WORLD, rank, key, copy_parts(objective), placement,
                self._threads)
            for rank, placement in enumerate(placements, 1)]


class _MPIWorker(Worker):
    """
    A worker on a rank of an MPI job (see WorkersMPI): the first rank
    sends it messages, and a thread of its own waits for its results.
    """

    def __init__(
            self,
            comm: MPI.Intracomm,
            rank: int,
            key: int,
            parts: CopyParts,
            placement: Drivers,
            threads: int | None
    ):
        self._comm = comm
        self._rank = rank
        self._key = key
        self._executor = concurrent.futures.ThreadPoolExecutor(
            1, thread_name_prefix='gbkfit-mpi')
        self._send(_message('start', key, parts, placement, threads))

    def submit[Item, Result](
            self,
            function: Callable[[Objective, Item], Result],
            items: Sequence[Item]
    ) -> concurrent.futures.Future[list[Result]]:
        return self._executor.submit(
            self._call, _message('run', self._key, function, items))

    def submit_controlled[Item, Result](
            self,
            function: Callable[[Objective, Item, StopControl], Result],
            item: Item
    ) -> concurrent.futures.Future[Result]:
        return self._executor.submit(
            self._call, _message('run_controlled', self._key, function, item))

    def interrupt(self) -> None:
        self._send(('stop', self._key))

    def clear(self) -> None:
        # A function on a rank has a flag of its own, see _serve
        pass

    def close(self) -> None:
        self._executor.shutdown()
        self._send(('close', self._key))

    def _send(self, message: tuple) -> None:
        """Send a message to the rank."""
        with _lock:
            self._comm.send(message, dest=self._rank, tag=_TO_WORKER)

    def _call(self, message: tuple) -> Any:
        """
        Send a message of a function to the rank, and return its result
        (or raise its error, whose cause is its traceback on the rank).
        """
        self._send(message)
        while (reply := self._reply()) is None:
            time.sleep(_REPLY_POLL_INTERVAL)
        ok, value = reply
        if not ok:
            raise value.error from _RemoteTraceback(value.text)
        return value

    def _reply(self) -> tuple[bool, Any] | None:
        """
        Return the reply of the rank to the call, if it came: found and
        received in one step (a matched probe), so that no other thread
        takes it.
        """
        with _lock:
            found = self._comm.improbe(
                source=self._rank, tag=_reply_tag(self._key))
            return None if found is None else found.recv()


class _Failure(NamedTuple):
    """
    The error of a call on a rank, or of the copy of its pool, and its
    traceback there, without its frames: those of a copy that failed
    half made would keep its memory.
    """
    error: Exception
    text: str

    @classmethod
    def of(cls, error: Exception) -> Self:
        """Return the failure of an error."""
        text = ''.join(traceback.format_exception(error))
        return cls(error.with_traceback(None), text)


class _RemoteTraceback(Exception):
    """
    The traceback of the error of a call on a rank: the cause of the
    error, as concurrent.futures gives those of worker processes.
    """

    def __str__(self) -> str:
        return f'\n"""\n{self.args[0]}"""'


def main(argv: Sequence[str]) -> None:
    """
    Run a program under MPI with workers of MPI (see WorkersMPI): on the
    first rank, the Python file or the module (-m) of argv, with the
    arguments after it; on the others, the workers.
    """
    from mpi4py import MPI
    global _launched
    _launched = True
    comm = MPI.COMM_WORLD
    if comm.Get_rank() != 0:
        try:
            _serve(comm)
        except BaseException:
            # The first rank would wait for its replies forever: the job
            # ends, as under mpi4py.run
            traceback.print_exc()
            comm.Abort(1)
        return
    # The other ranks exit however the program ends, a wrong command too
    try:
        if not argv or (argv[0] == '-m' and len(argv) < 2):
            raise SystemExit(
                "usage: mpiexec -n N python -m gbkfit.parallel "
                "(file | -m module) [arguments]")
        if argv[0] == '-m':
            sys.argv = list(argv[1:])
            runpy.run_module(argv[1], run_name='__main__', alter_sys=True)
        else:
            # The folder of the file first on the path, as python file
            sys.argv = list(argv)
            sys.path[0] = os.path.dirname(os.path.realpath(argv[0]))
            runpy.run_path(argv[0], run_name='__main__')
    finally:
        for rank in range(1, comm.Get_size()):
            comm.send(('exit',), dest=rank, tag=_TO_WORKER)


def _job_size() -> int:
    """
    Return the number of ranks of the MPI job, or raise RuntimeError
    unless the launcher of GBKFIT started the program, and the job has
    ranks of workers.
    """
    if not _launched:
        raise RuntimeError(
            "workers of MPI need the program to run under the launcher of "
            "GBKFIT: mpiexec -n N python -m gbkfit.parallel <program>")
    from mpi4py import MPI
    size = MPI.COMM_WORLD.Get_size()
    if size < 2:
        raise RuntimeError(
            "the MPI job has no ranks for workers (its first runs the "
            "program): start it with mpiexec -n N, N of at least 2")
    return size


def _message(kind: str, key: int, *payload: Any) -> tuple[str, int, bytes]:
    """
    Return a message of a pool to a rank, with its payload pickled: the
    rank unpickles it as it serves it, so that one it cannot unpickle
    (e.g. a function of the program's __main__) fails the call, not the
    rank.
    """
    return kind, key, pickle.dumps(payload)


def _reply_tag(key: int) -> int:
    """
    Return the tag of the replies to the calls of a pool, so that pools
    used at once from threads of the first rank take their own: one of
    its own among those of the pools alive at once (tags go up to at
    least 32767; MPI Standard 4.1, Sect. 3.2.3).
    """
    return _TO_WORKER + 1 + key % (32767 - _TO_WORKER)


def _serve(comm: MPI.Intracomm) -> None:
    """
    Serve the workers of the pools of the program on a rank of an MPI
    job (see WorkersMPI), until the first rank says to exit.

    Every call gets a reply, so that the first rank never waits for a
    rank that failed: a copy that cannot be made fails the calls of its
    pool with its error.
    """
    copies: dict[int, Objective | _Failure] = {}
    # The messages that came as a function ran (see _stop_sent)
    pending: collections.deque[tuple] = collections.deque()
    while True:
        message = (
            pending.popleft() if pending
            else comm.recv(source=0, tag=_TO_WORKER))
        match message:
            case ('exit',):
                return
            case ('start', key, payload):
                copies[key] = _copy_of(payload)
            case ('close', key):
                if isinstance(copy := copies.pop(key), Objective):
                    copy.close()
            case ('run' | 'run_controlled' as kind, key, payload):
                reply = _run(comm, pending, kind, key, copies[key], payload)
                _reply(comm, key, reply)
            case ('stop', _):
                # Of a function that has ended: dropped
                pass


def _copy_of(payload: bytes) -> Objective | _Failure:
    """
    Return the copy of an objective that a rank makes of the payload of
    the start of its pool, or the failure to make it.
    """
    try:
        parts, placement, threads = pickle.loads(payload)
        copy = objective_on(parts, placement)
    except Exception as e:
        return _Failure.of(e)
    if threads is not None:
        threadpoolctl.threadpool_limits(threads)
    return copy


def _run(
        comm: MPI.Intracomm,
        pending: collections.deque[tuple],
        kind: str,
        key: int,
        copy: Objective | _Failure,
        payload: bytes
) -> tuple[bool, Any]:
    """
    Return the reply of a call of a function on a rank: (True, its
    result), or (False, the failure of the call or of the copy).
    """
    if isinstance(copy, _Failure):
        return False, copy
    try:
        if kind == 'run':
            function, items = pickle.loads(payload)
            return True, [function(copy, item) for item in items]
        function, item = pickle.loads(payload)
        control = StopControl(PolledFlag(
            lambda: _stop_sent(comm, pending, key)))
        return True, function(copy, item, control)
    except Exception as e:
        return False, _Failure.of(e)


def _reply(
        comm: MPI.Intracomm,
        key: int,
        reply: tuple[bool, Any]
) -> None:
    """
    Send the reply of a call of a pool to the first rank: a result or an
    error that cannot be pickled goes as a RuntimeError that says what
    it was.
    """
    tag = _reply_tag(key)
    try:
        comm.send(reply, dest=0, tag=tag)
    except Exception as e:
        ok, value = reply
        what = (
            f"the result of type {type(value).__name__}" if ok
            else f"the error {type(value.error).__name__}: {value.error}")
        error = RuntimeError(f"{what} could not be sent: {e}")
        comm.send((False, _Failure.of(error)), dest=0, tag=tag)


def _stop_sent(
        comm: MPI.Intracomm,
        pending: collections.deque[tuple],
        key: int
) -> bool:
    """
    Return whether the first rank sent a rank a stop of the function of
    a pool that runs there (and take it), as it runs. Stops of other
    pools are of functions that ended, and are dropped; the other
    messages that came (e.g. of another pool) are kept for after it, in
    the order that they were sent (as MPI receives them;
    MPI Standard 4.1, Sect. 3.5).
    """
    while comm.iprobe(source=0, tag=_TO_WORKER):
        message = comm.recv(source=0, tag=_TO_WORKER)
        if message == ('stop', key):
            return True
        if message[0] != 'stop':
            pending.append(message)
    return False
