"""
What the largest extent of a component (the zmax of a thick disk, the
rmax of a light profile) cuts of its profile.
"""

from collections.abc import Callable

import numpy as np
import scipy.optimize


# The share of a profile beyond an extent above which a warning says
# that the extent cuts it, and how many times the extent is doubled to
# find one that holds it (see enough_extent)
MAX_CUT = 0.01
_DOUBLINGS = 10


def enough_extent(
        share_beyond: Callable[[float], float], extent: float
) -> float | None:
    """
    Return the extent (arcsec, of two digits, rounded up) that would cut
    no more than MAX_CUT of a profile, of the share of the profile
    beyond an extent, and of one that cuts more; None if it is more than
    _DOUBLINGS doublings above it.
    """
    def excess(x: float) -> float:
        return share_beyond(x) - MAX_CUT

    for _ in range(_DOUBLINGS):
        if excess(2 * extent) <= 0:
            enough = scipy.optimize.brentq(excess, extent, 2 * extent)
            digit = 10.0 ** (np.floor(np.log10(enough)) - 1)
            return float(np.ceil(enough / digit) * digit)
        extent *= 2
    return None


def advice(enough: float | None) -> str:
    """
    Return the advice of a warning of an extent that cuts a profile, of
    one that holds it, if known (see enough_extent).
    """
    return 'raise it' if enough is None else f'raise it to {enough:g} arcsec'
