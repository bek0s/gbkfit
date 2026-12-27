"""
Tests of the resampling of the residuals of data on grids of pixels, for
bootstraps (see Dataset.resample_blocks).
"""

import numpy as np
import pytest

from gbkfit.dataset import (
    Data, DatasetPixelBrightness, DatasetPixelMoments, DatasetPixelSpectra,
    DatasetRegionMoments, DatasetRegionSpectra, DatasetSlitlessSpectra,
    DatasetSlitSpectra, DatasetVisibilities, RegionsBins, UVCoverage)


# A grid of 7 x 5 pixels of 1 arcsec, centred on its middle pixel
SHAPE = (5, 7)
GRID = dict(step=1, rpix=(3, 2))

# Bins of 7 regions
BINS = RegionsBins(np.arange(14).reshape(2, 7) % 7)


def residuals(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    """Residuals of a shape, each different, the first masked (NaN)."""
    r = np.random.default_rng(seed).normal(size=shape)
    r.flat[0] = np.nan
    return r


def sources(drawn: np.ndarray, r: np.ndarray) -> np.ndarray:
    """
    The index (flat) of the residual of r that each of the redrawn ones
    is, less the one mean of them all (-1: it has none).
    """
    finite = np.isfinite(drawn)
    values = drawn[finite]
    for mean in r[np.isfinite(r)] - values[0]:
        distances = np.abs(values[:, None] + mean - r.ravel())
        if np.nanmin(distances, axis=1).max() < 1e-12:
            indices = np.full(drawn.shape, -1)
            indices[finite] = np.nanargmin(distances, axis=1)
            return indices
    raise AssertionError("not the residuals less one mean")


def moments() -> DatasetPixelMoments:
    """Moment maps 0 and 1 of the grid."""
    return DatasetPixelMoments(
        {order: Data(np.ones(SHAPE)) for order in (0, 1)}, **GRID)


def test_blocks_redraw_whole_blocks_of_residuals():
    r = residuals(SHAPE)
    drawn = moments().resample_blocks(
        dict(moment0=r, moment1=10 * r), [2, 3], np.random.default_rng(1))
    # Masked values stay masked; the others take residuals of the data,
    # each block from one block of them, the same in every item, less
    # one mean
    assert np.array_equal(np.isnan(drawn['moment0']), np.isnan(r))
    np.testing.assert_allclose(drawn['moment1'], 10 * drawn['moment0'])
    origins = {}
    for (j, i), source in np.ndenumerate(sources(drawn['moment0'], r)):
        if source >= 0:
            source_j, source_i = np.unravel_index(source, r.shape)
            origin = (source_j - j % 3, source_i - i % 2)
            assert origins.setdefault((j // 3, i // 2), origin) == origin


def test_blocks_are_centred():
    # Residuals all above 0, more so in the middle, where the blocks lie
    # that can be drawn: the mean of many draws is 0, not theirs
    shape = (12, 14)
    dataset = DatasetPixelBrightness(Data(np.ones(shape)))
    r = 1 + np.random.default_rng(0).normal(size=shape)
    r[3:9, 4:10] += 2
    r[[0, -1]] = r[:, [0, -1]] = np.nan
    rng = np.random.default_rng(1)
    drawn = np.array([
        dataset.resample_blocks(dict(brightness=r), [3, 3], rng)['brightness']
        for _ in range(400)])
    assert np.nanmean(r) > 1.5
    assert abs(np.nanmean(drawn)) < 0.03


def test_blocks_refused_without_room():
    r = dict(moment0=residuals(SHAPE), moment1=residuals(SHAPE))
    with pytest.raises(ValueError, match='make the blocks smaller'):
        moments().resample_blocks(r, [8, 2], np.random.default_rng())
    with pytest.raises(ValueError, match='each of x and y'):
        moments().resample_blocks(r, [2, 2, 2], np.random.default_rng())


@pytest.mark.parametrize('dataset, key, size', [
    (DatasetPixelBrightness(Data(np.ones(SHAPE))), 'brightness', [2, 2]),
    (DatasetPixelSpectra(Data(np.ones((6, *SHAPE)))), 'spectra', [2, 2, 3]),
    (DatasetSlitSpectra(Data(np.ones((6, 7)))), 'spectra', [3, 2]),
    (DatasetSlitlessSpectra(Data(np.ones(SHAPE))), 'spectra', [2, 2]),
    (DatasetRegionMoments({0: Data(np.ones(7))}, BINS), 'moment0', [1]),
    (DatasetRegionSpectra(Data(np.ones((6, 7))), BINS), 'spectra', [1, 3]),
])
def test_grids_of_every_kind_redraw_in_blocks(dataset, key, size):
    dataset.check_blocks(size)
    r = residuals(dataset.shape())
    drawn = dataset.resample_blocks(
        {key: r}, size, np.random.default_rng(3))[key]
    assert np.array_equal(np.isnan(drawn), np.isnan(r))
    assert (sources(drawn, r)[np.isfinite(r)] >= 0).all()
    with pytest.raises(ValueError, match='positive integer for each of'):
        dataset.check_blocks(size + [1])


def test_visibilities_redraw_in_cells_of_the_uv_plane():
    # Rows on a lattice of 10 m, in cells of 20 m: each cell takes the
    # rows of one cell, each that at its own place in the cell (but for
    # the place of row 0, which lacks a residual), in every channel and
    # both parts
    u, v = np.meshgrid(np.arange(1, 80, 10.0), np.arange(1, 40, 10.0))
    uvw = np.column_stack([u.ravel(), v.ravel(), np.zeros(u.size)])
    shape = (3, len(uvw))
    item = Data(np.zeros(shape), error=np.ones(shape))
    dataset = DatasetVisibilities(item, item, UVCoverage(
        uvw, 1.42e9 - np.arange(3) * 1e5, (150, -30), 'lsrk',
        '1420.405752 MHz'))
    dataset.check_blocks([20])
    r = residuals(shape)
    drawn = dataset.resample_blocks(
        dict(re=r, im=2 * r), [20], np.random.default_rng(4))
    assert np.array_equal(np.isnan(drawn['re']), np.isnan(r))
    np.testing.assert_allclose(drawn['im'], 2 * drawn['re'])
    cell = np.floor(uvw[:, :2] / 20)
    place = uvw[:, :2] - cell * 20
    # (of the value that lacks one, any)
    channels, rows = np.unravel_index(
        np.maximum(sources(drawn['re'], r), 0), shape)
    cells = {}
    for row in range(shape[1]):
        finite = np.isfinite(r[:, row])
        source, = set(rows[finite, row])
        np.testing.assert_array_equal(
            channels[finite, row], np.flatnonzero(finite))
        assert cells.setdefault(tuple(cell[row]), tuple(cell[source])) \
            == tuple(cell[source])
        if not np.array_equal(place[row], place[0]):
            np.testing.assert_array_equal(place[source], place[row])
    with pytest.raises(ValueError, match='one positive number'):
        dataset.check_blocks([20, 3])
