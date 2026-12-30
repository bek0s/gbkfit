"""
The side that a galaxy is seen from (see GalaxyView). The galaxy is seen
as on the sky, or it is turned as a whole to be face-on or edge-on.
"""

from gbkfit.model import Galaxy, Turn
from gbkfit.params import ParamValues
from gbkfit_server.workspace.subjects import GalaxyView


__all__ = [
    'seen_from',
    'turn_for'
]


# The posa and the incl of the reference plane of a galaxy after the
# galaxy is turned (see Galaxy.turn_to). The major axis of an edge-on
# galaxy is along x.
_ORIENTATIONS = {'face-on': (0, 0), 'edge-on': (90, 90)}


def turn_for(
        galaxy: Galaxy, values: ParamValues, view: GalaxyView
) -> Turn | None:
    """
    Return the turn of a galaxy for a view. Return None for the view of
    the sky, or if no component has an orientation.
    """
    if view == 'sky':
        return None
    return galaxy.turn_to(values, *_ORIENTATIONS[view])


def seen_from(
        galaxy: Galaxy, values: ParamValues, view: GalaxyView
) -> Galaxy:
    """
    Return a galaxy as it is seen in a view (see Galaxy.turned), at the
    values of its parameters. The values stay the same.
    """
    turn = turn_for(galaxy, values, view)
    return galaxy if turn is None else galaxy.turned(turn)
