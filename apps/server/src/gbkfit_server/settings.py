"""How much the server uses (see Limits)."""

import dataclasses


__all__ = [
    'Limits'
]


@dataclasses.dataclass(frozen=True, kw_only=True)
class Limits:
    """
    How much the server uses, and for how long.

    Attributes
    ----------
    renders : int
        The most renders at once, each in a worker.
    quick : float
        The seconds that a quick render takes at most. One that runs
        longer is told to the clients, and stopped when its own goes
        away.
    unused : float
        The seconds that what nothing uses is kept: the cubes in memory,
        and the workers of the renders, with what they hold of the GPU.
    look : float
        The seconds between two looks for it.
    """
    renders: int = 2
    quick: float = 1.0
    unused: float = 600.0
    look: float = 60.0
