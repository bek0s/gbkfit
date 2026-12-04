"""
The correlations of the noise of data items on the separations of their
values (see Dataset.noise_correlation and NoiseCorrelation).
"""

import numpy as np

from gbkfit.grid import Grid
from gbkfit.instrument import LSF, VelocityChannel
from .data import Data, NoiseCorrelation


def noise_correlation(
        key: str, item: Data, grid: Grid
) -> NoiseCorrelation | None:
    """
    Return the correlation of the noise of data item key on the pixels
    and the channels of a grid (see Dataset.noise_correlation): the
    shapes of its correlations, out to the largest separations of the
    data, divided by their values at their centres. The item has a
    correlation on the sky only if the grid has pixels of the sky (its
    first two axes), and one along the spectral axis only if the grid
    has one (see Dataset). Raise ValueError if a shape is not largest at
    its centre.
    """
    spatial, spectral = item.spatial_correlation(), item.spectral_correlation()
    if spatial is None and spectral is None:
        return None
    if spatial is not None:
        nx, ny = grid.size[:2]
        spatial = _centred(spatial.asarray(
            grid.coords.step[:2], (2 * nx - 1, 2 * ny - 1),
            rota=grid.coords.rota), key)
    if spectral is not None:
        spectral = _spectral_shape(key, spectral, grid)
    return NoiseCorrelation(spatial, spectral)


def _spectral_shape(key: str, spectral: LSF, grid: Grid) -> np.ndarray:
    """
    Return the shape of the spectral correlation of the noise of data
    item key on the channels of the spectral axis of a grid
    (see noise_correlation).
    """
    # Drawn at the middle channel, of the widths of the light there
    channel = VelocityChannel.middle(grid)
    try:
        shape = spectral.asarray(
            channel.width, channel, 2 * grid.size[grid.spectral_axis] - 1)
    except RuntimeError as e:
        raise RuntimeError(
            f"the spectral correlation of the noise of '{key}' is drawn "
            f"on the channels of the data, as they are: {e}") from None
    return _centred(shape, key)


def _centred(shape: np.ndarray, key: str) -> np.ndarray:
    """
    Return the shape of a correlation of the noise of data item key (of
    odd sizes) divided by its value at its centre, or raise ValueError
    unless that is its largest (the variance of the noise).
    """
    centre = shape[tuple(n // 2 for n in shape.shape)]
    if not centre > 0 or np.any(shape > centre):
        raise ValueError(
            f"the correlation of the noise of '{key}' must be largest at "
            f"its centre (at a separation of 0)")
    return shape / centre
