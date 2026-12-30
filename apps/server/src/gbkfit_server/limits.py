"""How much the server uses, and how often it looks at what goes on."""

import dataclasses


__all__ = [
    'ServerLimits'
]


@dataclasses.dataclass(frozen=True, kw_only=True)
class ServerLimits:
    """
    How much the server uses, for how long, and how often it looks at
    what it follows.

    Attributes
    ----------
    renders : int
        The most renders at once, each in a worker.
    quick_seconds : float
        The time that a quick render takes at most. One that runs longer
        is told to the clients, and stopped when its own goes away.
    model_life_seconds : float
        The time that a worker of the renders keeps the models that it
        loaded last, with their memory on the GPU, for the next render
        of them.
    cube_bytes : int
        The most bytes of the cubes kept in memory for their views, with
        what is measured of them (e.g. of 300 x 300 pixels and 100
        channels, those of 11 results of fits).
    unused_seconds : float
        The time that what nothing uses is kept: the cubes in memory,
        and the workers of the renders, with what they hold of the GPU.
    release_every_seconds : float
        The time between two looks for it.
    check_seconds : float
        The time that one answer checks the pieces of a project that
        were not checked yet.
    run_read_every_seconds : float
        The time between two reads of the runs that are going.
    run_look_every_seconds : float
        The time between two looks at the projects, for runs that others
        started or removed.
    ended_runs : int
        How many of the runs that ended last a client hears of as it
        connects.
    previews : int
        The most previews of preparations that are kept of a project:
        the older ones are removed as a new one ends.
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
