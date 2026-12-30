"""
The side that a galaxy is seen from (see GalaxyView). The galaxy is seen
as on the sky, or it is turned as a whole to be face-on or edge-on.
"""

from typing import Any

import numpy as np
import scipy.ndimage

from gbkfit.model import Galaxy, plane_frame
from gbkfit.params import ParamValues
from gbkfit_server.workspace.subjects import GalaxyView


__all__ = [
    'ORIENTATIONS',
    'oriented_values',
    'turned_cube',
    'view_turn'
]


# The posa and the incl of the reference plane of a galaxy after the
# galaxy is turned (see view_turn). The major axis of an edge-on galaxy
# is along x.
ORIENTATIONS = {'face-on': (0, 0), 'edge-on': (90, 90)}


def oriented_values(
        galaxy: Galaxy, values: dict[str, Any], view: GalaxyView
) -> dict[str, Any]:
    """
    Return the values of the parameters of a galaxy that is turned for a
    view (see view_turn).

    All components that have a posa and an incl are turned together,
    with all their rings. Warps and the angles between components thus
    stay the same. The centres do not change, because the components
    share one centre (see GalaxyStage).
    """
    turn = view_turn(galaxy, values, view)
    if turn is None:
        return values
    values = dict(values)
    for names in dict.fromkeys(_orientations(galaxy)):
        posa, incl = np.broadcast_arrays(*(
            np.asarray(values[name], dtype=float) for name in names))
        turned = _plane_angles(plane_frame(posa, incl) @ turn.T)
        values.update(zip(names, turned, strict=True))
    return values


def _orientations(galaxy: Galaxy) -> list[tuple[str, str]]:
    """
    Return the names of the parameters posa and incl of each component
    of a galaxy that has both, in the order of the components.
    """
    return [
        (frame.posa, frame.incl) for frame in (
            galaxy.component_frame_params(index)
            for index in range(len(galaxy.components())))
        if frame.posa is not None and frame.incl is not None]


def view_turn(
        galaxy: Galaxy, values: ParamValues, view: GalaxyView
) -> np.ndarray | None:
    """
    Return the rotation that turns a galaxy for a view. It is a matrix
    (3 by 3) for x, y and the line of sight. The reference plane of the
    galaxy is face-on or edge-on after the rotation. This plane is the
    first ring of the first component that has an orientation.

    Return None for the view of the sky, or if no component has an
    orientation.
    """
    oriented = _orientations(galaxy)
    if view == 'sky' or not oriented:
        return None
    reference = plane_frame(*(
        np.ravel(np.asarray(values[name], dtype=float))[0]
        for name in oriented[0]))
    # A frame takes a position on the sky to the plane (frame @ sky).
    # The frame of a plane that was turned is thus frame @ turn.T.
    return plane_frame(*ORIENTATIONS[view]).T @ reference


def _plane_angles(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the position angles and the inclinations (degrees) of planes,
    from their frames (see plane_frame).

    The angles come from the normal of a plane. A plane that is face-on
    has no angle from its normal, and gets the position angle of its
    major axis. If a frame is also rotated within its own plane, this
    part of the rotation is lost. This happens to rings outside the
    reference plane.
    """
    normal = frames[..., 2, :]
    incl = np.degrees(np.arccos(np.clip(normal[..., 2], -1.0, 1.0)))
    tilted = np.hypot(normal[..., 0], normal[..., 1]) > 1e-12
    posa = np.degrees(np.where(
        tilted, np.arctan2(normal[..., 1], normal[..., 0]),
        np.arctan2(-frames[..., 0, 0], frames[..., 0, 1])))
    return posa, incl


def turned_cube(
        cube: np.ndarray,
        coords: Any,
        turn: np.ndarray | None,
        centre: np.ndarray
) -> np.ndarray:
    """
    Return a cube that is rotated about a centre, on the same grid. The
    values are interpolated linearly, and are 0 outside the cube.

    Parameters
    ----------
    cube : ndarray
        The values of the voxels (z, y, x).
    coords : Coords
        The coordinates of the grid, with the size of the voxels and the
        reference pixel of each axis.
    turn : ndarray or None
        The rotation (see view_turn). If it is None, the cube itself is
        returned.
    centre : ndarray
        The centre of the rotation (x, y, z), in arcsec.
    """
    if turn is None:
        return cube
    step = np.asarray(coords.step[:3], dtype=float)
    rpix = np.asarray(coords.rpix[:3], dtype=float)
    shape = cube.shape[::-1]
    # The positions of the voxels (x, y, z) relative to the centre
    axes = [(np.arange(n) - rpix[a]) * step[a] - centre[a]
            for a, n in enumerate(shape)]
    x, y, z = np.meshgrid(*axes, indexing='ij')
    turned = np.stack((x, y, z), axis=-1) @ turn
    source = [
        (turned[..., a] + centre[a]) / step[a] + rpix[a] for a in range(3)]
    return scipy.ndimage.map_coordinates(
        cube, [source[2].T, source[1].T, source[0].T], order=1,
        mode='constant', cval=0.0, prefilter=False)
