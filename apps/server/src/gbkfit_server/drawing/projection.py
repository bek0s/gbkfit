"""Cubes with depth, projected along the line of sight."""

from collections.abc import Mapping

import numpy as np


__all__ = [
    'project'
]


def project[K](
        light: np.ndarray, others: Mapping[K, np.ndarray]
) -> tuple[np.ndarray, dict[K, np.ndarray]]:
    """
    Return the map of a cube of light (z, y, x), and those of the other
    cubes on its grid (e.g. the velocity), by their keys: the sum of the
    light along the line of sight, and the means of the rest, weighted
    by the light of each voxel; NaN where there is none. A plane at a
    time: copies of whole cubes in double precision, which the sums
    need, take longer than the evaluation of the galaxy.
    """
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
