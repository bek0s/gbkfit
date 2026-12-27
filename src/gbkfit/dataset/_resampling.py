"""
The resampling of the residuals of data on grids (e.g. of pixels, or of
positions along a slit and channels), for bootstraps
(see Dataset.resample_blocks).
"""

from collections.abc import Mapping, Sequence

import numpy as np

from ._grids import axis_sizes


def resample_blocks(
        residuals: Mapping[str, np.ndarray],
        size: Sequence[float],
        axes: Sequence[str],
        rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """
    Return residuals on a grid redrawn in blocks of a size along its
    axes (see axis_sizes and Dataset.resample_blocks).
    """
    shape = next(iter(residuals.values())).shape
    size = axis_sizes(size, axes, 'blocks')
    valid = np.logical_and.reduce(
        [np.isfinite(r) for r in residuals.values()])
    npixels = np.prod(size)
    whole = _window_sums(valid.astype(np.int64), size) == npixels
    origins = np.argwhere(whole)
    if not len(origins):
        raise ValueError(
            f"no block of the size {list(size[::-1])} has residuals in all of "
            f"its pixels; make the blocks smaller")
    blocks, nblocks, positions = _tiles(shape, size)
    drawn = origins[rng.integers(len(origins), size=nblocks)][blocks]
    source = tuple(
        drawn[..., axis] + positions[axis] for axis in range(len(shape)))
    # The mean of the residuals over the blocks that can be drawn
    means = {
        key: _window_sums(np.where(valid, r, 0.0), size)[whole].mean()
        / npixels for key, r in residuals.items()}
    return {
        key: np.where(np.isfinite(r), r[source] - means[key], np.nan)
        for key, r in residuals.items()}


def _tiles(
        shape: tuple[int, ...], size: tuple[int, ...]
) -> tuple[np.ndarray, int, tuple[np.ndarray, ...]]:
    """
    Cut a grid of a shape into blocks of a size (numpy order): return
    the block of each pixel (its index), the number of blocks, and the
    position of each pixel in its block along each axis (as arrays that
    broadcast to the shape).
    """
    pixels = np.ix_(*(np.arange(n) for n in shape))
    counts = [-(-n // b) for n, b in zip(shape, size, strict=True)]
    blocks = np.ravel_multi_index(
        [p // b for p, b in zip(pixels, size, strict=True)], counts)
    positions = tuple(p % b for p, b in zip(pixels, size, strict=True))
    return blocks, int(np.prod(counts)), positions


def _window_sums(x: np.ndarray, size: tuple[int, ...]) -> np.ndarray:
    """
    Return the sums of an array over the blocks of a size (numpy order),
    at each first pixel at which a block fits in it.
    """
    for axis, b in enumerate(size):
        n = x.shape[axis]
        sums = np.cumsum(x, axis=axis)
        sums = np.concatenate(
            [np.zeros_like(sums.take([0], axis)), sums], axis)
        x = (
            sums.take(np.arange(b, n + 1), axis)
            - sums.take(np.arange(n + 1 - b), axis))
    return x
