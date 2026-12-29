"""
How a galaxy is seen (see View): at the orientation of its parameters,
or turned as a whole, face-on or edge-on.
"""

from typing import Any, Literal

import numpy as np
import scipy.ndimage

from gbkfit.model import Galaxy, plane_frame
from gbkfit.params import ParamValues


__all__ = [
    'ORIENTATIONS',
    'View',
    'oriented_values',
    'turned_cube',
    'view_turn'
]


# How a galaxy is seen: at the orientation of its parameters, or turned
# as a whole so that its reference plane is face-on or edge-on (the posa
# and incl of that plane then; the major axis of an edge-on one along x;
# see oriented_values)
View = Literal['sky', 'face-on', 'edge-on']
ORIENTATIONS = {'face-on': (0, 0), 'edge-on': (90, 90)}


def oriented_values(
        galaxy: Galaxy, values: dict[str, Any], view: View
) -> dict[str, Any]:
    """
    Return the values of a galaxy seen in a view: turned as a whole
    (see view_turn), every ring of every component with an orientation
    (a posa and an incl) turned with it, so that warps and the angles
    between components keep. The centres stay: its components share one
    (see GalaxyStage).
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
    Return the names of the posa and the incl of each component of a
    galaxy that has an orientation, in their order.
    """
    return [
        (frame.posa, frame.incl) for frame in (
            galaxy.component_frame_params(index)
            for index in range(len(galaxy.components())))
        if frame.posa is not None and frame.incl is not None]


def view_turn(
        galaxy: Galaxy, values: ParamValues, view: View
) -> np.ndarray | None:
    """
    Return the turn of the sky (a rotation, 3 by 3, of x, y and the line
    of sight) that shows a galaxy in a view, at the values of its
    parameters: that which takes its reference plane (the first ring of
    its first component with an orientation) face-on or edge-on; None in
    the view of the sky, or without an orientation.
    """
    oriented = _orientations(galaxy)
    if view == 'sky' or not oriented:
        return None
    reference = plane_frame(*(
        np.ravel(np.asarray(values[name], dtype=float))[0]
        for name in oriented[0]))
    # Sky to plane: frame @ sky, so the frame of a plane turned is
    # frame @ turn.T
    return plane_frame(*ORIENTATIONS[view]).T @ reference


def _plane_angles(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the position angles and inclinations (degrees) of planes of
    the given turns of the sky (see plane_frame): those of their
    normals, and the position angle of the major axis of a face-on one.
    A rotation that also turns a plane within itself (a ring turned with
    a galaxy, not its reference plane) keeps its plane, not that turn.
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
    Return a cube of the sky (z, y, x, of the coordinates of its grid;
    the model measures each axis from its reference pixel) turned about
    a centre by a turn of the sky (see view_turn), on the same grid:
    each voxel the trilinear interpolation of the cube where the turn
    takes it from; 0 beyond it. The cube itself without a turn.
    """
    if turn is None:
        return cube
    step = np.asarray(coords.step[:3], dtype=float)
    rpix = np.asarray(coords.rpix[:3], dtype=float)
    shape = cube.shape[::-1]
    # The positions of the voxels, x, y and z, from the centre
    axes = [(np.arange(n) - rpix[a]) * step[a] - centre[a]
            for a, n in enumerate(shape)]
    x, y, z = np.meshgrid(*axes, indexing='ij')
    turned = np.stack((x, y, z), axis=-1) @ turn
    source = [
        (turned[..., a] + centre[a]) / step[a] + rpix[a] for a in range(3)]
    return scipy.ndimage.map_coordinates(
        cube, [source[2].T, source[1].T, source[0].T], order=1,
        mode='constant', cval=0.0, prefilter=False)
