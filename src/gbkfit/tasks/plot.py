"""
The plot task: figures of a run of a fit (or of the eval task in
objective mode): the data, model and residuals of each data item, and
corner plots of the posterior. It needs the extra plot (matplotlib and
corner).
"""

import io
import itertools
import logging
import os
import re
from collections.abc import Sequence
from typing import Literal, NamedTuple, TypeAlias

import numpy as np
from astropy.stats import gaussian_sigma_to_fwhm
from astropy.table import Table

try:
    import corner
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.patches import Ellipse
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        f"the plot task needs matplotlib and corner (pip install "
        f"'gbkfit[plot]'): {e}") from e

import gbkfit.outputs
from gbkfit.config import ConfigError
from gbkfit.fitting import FitResult, FitSolution, Posterior
from gbkfit.outputs import Product, Run
from . import _runs


__all__ = [
    'plot'
]


_log = logging.getLogger(__name__)

# An ellipse: its width, height and angle (degrees), in pixels
_EllipseShape: TypeAlias = tuple[float, float, float]

# The label of the residuals in the noise of the data (the product
# 'wresidual'; see gbkfit.setup.evaluation_outputs)
_WRESIDUAL_LABEL = '(data - model) / noise'


class _Figure(NamedTuple):
    """
    A figure, as a product of the run of the plot task: its path
    (without the extension), the ids of what it shows, and the products
    of the source run it is made from.
    """
    path: str
    figure: Figure
    ids: dict[str, str]
    sources: list[Product]


class _Samples(NamedTuple):
    """
    Samples of a posterior of a run of a fit: the path and the ids of
    their figure, the samples, their product, the solution they are of,
    and their title.
    """
    path: str
    ids: dict[str, str]
    samples: Posterior
    product: Product
    solution: FitSolution
    title: str


def plot(
        result_dir: str,
        output_dir: str | None,
        if_exists: gbkfit.outputs.IfExists,
        format_: Literal['pdf', 'png'],
        dpi: int,
        only_best: bool,
        posterior_mode: Literal['none', 'corner', 'separate'],
        posterior_params: Sequence[str] | None
) -> None:
    """
    Make the figures of a run of a fit (or of the eval task in objective
    mode), as a run of their own (see gbkfit.outputs; its options are
    the source run, relative to it, and those below), of products of
    kind 'figure', with the ids of what they show and the products they
    are made from as their sources:

    - for each data item of each observation, its data, model and
      residuals (observations/<observation>/fit/<item>; ids observation,
      item and plot 'fit');
    - with a fit result, corner plots of the posterior samples
      (fit/posterior; plot 'posterior'), or of the Laplace samples of
      the solutions (fit/solutions/<k>/laplace; plot 'laplace', solution
      k); one of each pair of elements is in a folder of that path,
      named after the pair (ids x and y).

    Maps are shown as images (with the PSF of the observation, if
    constant, in a corner), cubes as their moment 0 and the
    position-velocity slice through their central row, and values per
    region as lines.

    Parameters
    ----------
    result_dir : str
        The directory of the run.
    output_dir : str, optional
        The directory of the run of the figures (by default, the folder
        plots of the run).
    if_exists : {'fail', 'overwrite', 'unique'}
        What to do if the directory of the figures exists
        (see gbkfit.outputs.create).
    format_ : {'pdf', 'png'}
        The format of the figures.
    dpi : int
        Their resolution.
    only_best : bool
        Whether to plot only the Laplace samples of the best solution
        (when there is no posterior).
    posterior_mode : {'none', 'corner', 'separate'}
        No posterior plots, one corner plot of the elements, or one of
        each pair of them.
    posterior_params : Sequence of str, optional
        The elements of the posterior plots (by default, the free ones).

    Raises
    ------
    ConfigError
        If the directory is not a run (at result_dir), or a posterior
        element is not in the samples (at posterior_params).
    """
    try:
        source = gbkfit.outputs.open(result_dir)
    except ValueError as e:
        raise ConfigError(str(e), ['result_dir']) from e
    if output_dir is None:
        output_dir = os.path.join(source.path, 'plots')
    figures = _fit_figures(source)
    if posterior_mode != 'none':
        figures += _posterior_figures(
            source, only_best, posterior_mode == 'separate',
            posterior_params)
    if not figures:
        _log.warning(f"found nothing to plot in '{source.path}'")
    options = dict(
        source=os.path.relpath(source.path, os.path.abspath(output_dir)),
        format=format_, dpi=dpi, only_best=only_best,
        posterior_mode=posterior_mode,
        posterior_params=None if posterior_params is None
        else list(posterior_params))
    with (gbkfit.outputs.create(
            output_dir, 'plot', if_exists, options) as run,
          _runs.run_log(run)):
        for figure in figures:
            buffer = io.BytesIO()
            figure.figure.savefig(
                buffer, format=format_, dpi=dpi, bbox_inches='tight')
            run.write(
                f'{figure.path}.{format_}', 'figure', buffer.getvalue(),
                sources=[p.path for p in figure.sources], **figure.ids)
    _log.info(f"wrote {len(figures)} figures to '{run.path}'")


def _read(source: Run, product: Product | None) -> np.ndarray | None:
    """
    Return the data of a product (of a FITS file, or the values of the
    table of a profile), or None without a product.
    """
    if product is None:
        return None
    value = source.read(product)
    if isinstance(value, Table):
        return np.asarray(value['value'], dtype=float)
    return np.asarray(value.data, dtype=float)


def _radii(source: Run, product: Product) -> tuple[np.ndarray, str] | None:
    """
    Return the radii of the table of a profile and their label, or None
    for a product that is not one.
    """
    value = source.read(product)
    if not isinstance(value, Table):
        return None
    radius = value['radius']
    unit = f' ({radius.unit})' if radius.unit is not None else ''
    return np.asarray(radius, dtype=float), f'radius{unit}'


def _find(source: Run, kind: str, **ids: str) -> Product | None:
    """Return the product of a kind and ids of a run, if it has one."""
    found = source.products(kind, **ids)
    return found[0] if len(found) == 1 else None


def _fit_figures(source: Run) -> list[_Figure]:
    """
    Return the figures of the data, model and residuals of each item.
    """
    figures = []
    for model in source.products('model'):
        observation, key = model.ids['observation'], model.ids['item']
        ids = dict(observation=observation, item=key)
        if (data := _find(source, 'data', **ids)) is None:
            continue
        error = _find(source, 'error', **ids)
        # In the noise of the data, of which a residual is a deviation
        residual = _find(source, 'wresidual', **ids)
        psf = _find(source, 'extra', observation=observation, name='psf_lo')
        figure = _fit_figure(
            key, _read(source, data), _read(source, error),
            _read(source, model), _read(source, residual),
            _psf_shape(_read(source, psf)), _radii(source, model))
        figures.append(_Figure(
            f'observations/{observation}/fit/{key}', figure,
            ids | dict(plot='fit'),
            [p for p in (data, error, model, residual, psf) if p]))
    return figures


def _psf_shape(image: np.ndarray | None) -> _EllipseShape | None:
    """
    Return the ellipse at half the maximum of a PSF image (from its
    second moments), if it is one image (of a constant PSF).
    """
    if image is None or image.ndim != 2 or not image.sum() > 0:
        return None
    y, x = np.indices(image.shape)
    weights = image / image.sum()
    xc, yc = np.sum(weights * x), np.sum(weights * y)
    dx, dy = x - xc, y - yc
    cov = np.array([
        [np.sum(weights * dx * dx), np.sum(weights * dx * dy)],
        [np.sum(weights * dx * dy), np.sum(weights * dy * dy)]])
    variances, vectors = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
    major, minor = gaussian_sigma_to_fwhm * np.sqrt(
        np.maximum(variances[::-1], 0))
    return major, minor, angle


def _fit_figure(
        key: str,
        data: np.ndarray,
        error: np.ndarray | None,
        model: np.ndarray,
        residual: np.ndarray | None,
        psf: _EllipseShape | None,
        radii: tuple[np.ndarray, str] | None = None
) -> Figure:
    """
    Return the figure of the data, model and residuals of an item (of a
    profile, at the given radii and their label).
    """
    if data.ndim == 1:
        return _profile_figure(key, data, error, model, radii)
    if data.ndim == 3:
        # The moment 0 of the cube, and its position-velocity slice
        # through its central row (velocity along the vertical axis)
        figure = Figure(figsize=(13, 8.5), layout='constrained')
        axes = figure.subplots(2, 3, squeeze=False)
        sums = _moment0(data, model)
        _map_panels(
            figure, axes[0], 'moment 0', sums[0], sums[1],
            sums[0] - sums[1], 'data - model', psf, 'equal')
        row = data.shape[1] // 2
        pv_residual = (data - model if residual is None else residual)
        _map_panels(
            figure, axes[1], f'row {row}', data[:, row, :], model[:, row, :],
            pv_residual[:, row, :],
            'data - model' if residual is None else _WRESIDUAL_LABEL,
            None, 'auto')
        return figure
    figure = Figure(figsize=(13, 4.2), layout='constrained')
    axes = figure.subplots(1, 3, squeeze=False)
    _map_panels(
        figure, axes[0], key, data, model,
        data - model if residual is None else residual,
        'data - model' if residual is None else _WRESIDUAL_LABEL, psf,
        'auto' if 'spectra' in key else 'equal')
    return figure


def _moment0(data: np.ndarray, model: np.ndarray) -> list[np.ndarray]:
    """
    Return the moments 0 of a cube of data and of its model: the sums of
    the channels with data, NaN where a pixel has none (e.g. outside the
    mask of a prepared cube).
    """
    valid = np.isfinite(data)
    empty = ~valid.any(axis=0)
    sums = []
    for cube in (data, model):
        total = np.sum(np.where(valid, cube, 0), axis=0)
        sums.append(np.where(empty, np.nan, total))
    return sums


def _map_panels(
        figure: Figure,
        axes: Sequence[Axes],
        label: str,
        data: np.ndarray,
        model: np.ndarray,
        residual: np.ndarray,
        residual_label: str,
        psf: _EllipseShape | None,
        aspect: Literal['equal', 'auto']
) -> None:
    """Draw the data, model and residual of a map on three axes."""
    finite = data[np.isfinite(data)]
    if not finite.size:
        finite = model[np.isfinite(model)]
    low, high = np.percentile(finite, [1, 99]) if finite.size else (0, 1)
    cmap = 'viridis'
    if label.startswith('moment1'):
        # Velocities about their median, on a diverging map
        median = np.median(finite) if finite.size else 0
        half = max(abs(low - median), abs(high - median))
        low, high, cmap = median - half, median + half, 'RdBu_r'
    finite_residual = np.abs(residual[np.isfinite(residual)])
    limit = (
        np.percentile(finite_residual, 99) if finite_residual.size
        else 1.0)
    limit = limit if limit > 0 else 1.0
    panels = [
        (data, f'{label}: data', cmap, low, high),
        (model, f'{label}: model', cmap, low, high),
        (residual, f'{label}: {residual_label}', 'RdBu_r', -limit, limit)]
    for ax, (values, title, panel_cmap, vmin, vmax) in zip(axes, panels):
        image = ax.imshow(
            values, origin='lower', cmap=panel_cmap, vmin=vmin, vmax=vmax,
            interpolation='nearest', aspect=aspect)
        figure.colorbar(image, ax=ax, shrink=0.85)
        ax.set_title(title)
        ax.set_xlabel('x (pixels)')
        ax.set_ylabel('y (pixels)' if aspect == 'equal' else 'channel')
    if psf is not None:
        width, height, angle = psf
        margin = 0.75 * max(width, height) + 1
        for ax in axes[:2]:
            ax.add_patch(Ellipse(
                (margin, margin), width, height, angle=angle,
                facecolor='0.6', edgecolor='white', alpha=0.85))


def _profile_figure(
        key: str,
        data: np.ndarray,
        error: np.ndarray | None,
        model: np.ndarray,
        radii: tuple[np.ndarray, str] | None = None
) -> Figure:
    """
    Return the figure of the data and model of values per region, or of
    a profile at the given radii and their label.
    """
    figure = Figure(figsize=(8, 6), layout='constrained')
    top, bottom = figure.subplots(
        2, 1, sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
    regions, label = (
        (np.arange(len(data)), 'region') if radii is None else radii)
    top.errorbar(regions, data, yerr=error, fmt='o', label='data')
    top.plot(regions, model, '-', label='model')
    top.set_title(key)
    top.legend()
    bottom.axhline(0, color='0.5', lw=0.8)
    if error is None:
        bottom.plot(regions, data - model, 'o')
        bottom.set_ylabel('data - model')
    else:
        bottom.plot(regions, (data - model) / error, 'o')
        bottom.set_ylabel('(data - model) / error')
    bottom.set_xlabel(label)
    return figure


def _posterior_figures(
        source: Run,
        only_best: bool,
        separate: bool,
        params: Sequence[str] | None
) -> list[_Figure]:
    """
    Return the corner plots of the posterior samples of a run of a fit,
    or (without any) of the Laplace samples of each solution; none
    without a fit result.
    """
    if not (sample_sets := _sample_sets(source, only_best)):
        if params:
            _log.warning(
                f"{source.path} has no samples of a posterior: the "
                f"posterior of {list(params)} is not plotted")
        return []
    result = _find(source, 'fit_result')
    # Of the best solution (the first), if not given
    names = list(params) if params else list(sample_sets[0].solution.free)
    figures = []
    for path, ids, samples, product, solution, title in sample_sets:
        if missing := [n for n in names if n not in samples.names]:
            raise ConfigError(
                f"these elements are not in the samples of {product.path}: "
                f"{missing}; it has {list(samples.names)}",
                ['posterior_params'])
        columns = samples.samples[:, [samples.names.index(n) for n in names]]
        weights = samples.weights
        # Of the elements and the derived values, as the samples have
        values = solution.elements | solution.derived
        truths = [values.get(n) for n in names]
        sources = [result, product]
        if not separate:
            figures.append(_Figure(
                path, _corner(columns, weights, names, truths, title), ids,
                sources))
            continue
        for i, j in itertools.combinations(range(len(names)), 2):
            figures.append(_Figure(
                f'{path}/{_safe(names[i])}_{_safe(names[j])}',
                _corner(
                    columns[:, [i, j]], weights, [names[i], names[j]],
                    [truths[i], truths[j]], title),
                ids | dict(x=names[i], y=names[j]), sources))
    return figures


def _sample_sets(source: Run, only_best: bool) -> list[_Samples]:
    """
    Return the posterior samples of a run of a fit, or (without any) the
    Laplace samples of each solution; none without a fit result.
    """
    if _find(source, 'fit_result') is None:
        return []
    fit = FitResult.read(source)
    if fit.posterior is not None:
        return [_Samples(
            'fit/posterior', dict(plot='posterior'), fit.posterior,
            _find(source, 'posterior'), fit.best(), 'posterior')]
    solutions = fit.solutions[:1] if only_best else fit.solutions
    return [
        _Samples(
            f'fit/solutions/{k}/laplace',
            dict(plot='laplace', solution=str(k)), solution.laplace,
            _find(source, 'laplace', solution=str(k)), solution,
            f'solution {k}: Laplace approximation')
        for k, solution in enumerate(solutions)
        if solution.laplace is not None]


def _corner(
        samples: np.ndarray,
        weights: np.ndarray | None,
        names: list[str],
        truths: list[float | None],
        title: str
) -> Figure:
    """
    Return the corner plot of samples, with the solution marked: of the
    samples that have every element plotted (not NaN, e.g. a row of a
    table that a sample does not use).
    """
    kept = ~np.any(np.isnan(samples), axis=1)
    samples = samples[kept]
    weights = None if weights is None else weights[kept]
    n = len(names)
    figure = Figure(figsize=(2.4 * n + 1, 2.4 * n + 1))
    figure.subplots(n, n)
    corner.corner(
        samples, weights=weights, labels=names, truths=truths, fig=figure,
        quantiles=[0.16, 0.5, 0.84], show_titles=True, title_fmt='.3g')
    figure.suptitle(title)
    return figure


def _safe(name: str) -> str:
    """Return the name of an element in a form fit for filenames."""
    return re.sub(r'[^\w.-]', '_', name)
