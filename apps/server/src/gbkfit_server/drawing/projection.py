"""The projection of cubes along the line of sight."""

from collections.abc import Mapping

import numpy as np


__all__ = [
    'project'
]


def project[K](
        light: np.ndarray, others: Mapping[K, np.ndarray]
) -> tuple[np.ndarray, dict[K, np.ndarray]]:
    """
    Project a cube of light, and other cubes on the same grid.

    Parameters
    ----------
    light : ndarray
        The light of each voxel (z, y, x).
    others : dict of ndarray
        Other quantities of the voxels, e.g. the velocity.

    Returns
    -------
    ndarray
        The map of the light, which is its sum along the line of sight.
    dict of ndarray
        The maps of the other quantities. Each is the mean along the
        line of sight, weighted by the light of the voxels. It is NaN
        where there is no light.
    """
    # One plane at a time. The sums need double precision, and copies of
    # whole cubes would take longer than the evaluation of the galaxy.
    shape = light.shape[1:]
    brightness, weights = np.zeros(shape), np.zeros(shape)
    sums = {key: np.zeros(shape) for key in others}
    for z, plane in enumerate(light):
        weight = np.abs(plane.astype(float))
        brightness += plane
        weights += weight
        for key, total in sums.items():
            total += np.nan_to_num(others[key][z].astype(float)) * weight
    dark = ~(weights > 0)
    return brightness, {
        key: np.where(dark, np.nan, total / np.where(dark, 1, weights))
        for key, total in sums.items()}
