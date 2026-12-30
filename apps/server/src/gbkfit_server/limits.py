"""The limits of the server (see ServerLimits)."""

import dataclasses


__all__ = [
    'ServerLimits'
]


@dataclasses.dataclass(frozen=True, kw_only=True)
class ServerLimits:
    """
    How much memory the server uses, how long it keeps things, and how
    often it looks for changes.

    Attributes
    ----------
    renders : int
        How many renders run at the same time at most. Each has a
        worker.
    quick_seconds : float
        How long a quick render takes at most. A render that takes
        longer is announced to the clients, and is stopped when its own
        client goes away.
    model_life_seconds : float
        How long a free worker keeps its models, which use memory on the
        GPU.
    cube_bytes : int
        How many bytes the cubes in memory take at most, including what
        was measured of them. The default is enough for the results of
        11 fits with 300 x 300 pixels and 100 channels.
    unused_seconds : float
        How long cubes and workers are kept after they were used last.
    release_every_seconds : float
        How often the server looks for cubes and workers that were not
        used for this time.
    check_seconds : float
        How long one answer can take to check pieces that were not
        checked before. The other pieces are left for the next answer.
    run_read_every_seconds : float
        How often the runs that are running are read.
    run_look_every_seconds : float
        How often the server looks for runs that others have started or
        removed.
    ended_runs : int
        How many of the runs that ended last are sent to a client that
        connects.
    previews : int
        How many previews of preparations a project can have. When a new
        one ends, the oldest ones are removed.
    """
    renders: int = 2
    quick_seconds: float = 1.0
    model_life_seconds: float = 60.0
    cube_bytes: int = 2 ** 31
    unused_seconds: float = 600.0
    release_every_seconds: float = 60.0
    check_seconds: float = 0.5
    run_read_every_seconds: float = 0.5
    run_look_every_seconds: float = 3.0
    ended_runs: int = 8
    previews: int = 3
