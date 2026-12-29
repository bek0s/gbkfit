"""
The curves of the galaxies of fits (see curves): of a setup at the
starts of its parameters, and of a run at its best fit, with their bands
of the samples of its parameters.
"""

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any, ClassVar

import numpy as np
from pydantic import BaseModel, Field

import gbkfit.outputs
import gbkfit.setup
from gbkfit.fitting import weighted_quantiles
from gbkfit.model import Galaxy, GalaxyFunctions
from gbkfit.params import ParamEvaluationError, ParamSpace
from gbkfit_server.errors import Invalid, input_errors
from gbkfit_server.scene.radius import largest_radius

from .context import RenderContext
from .curves import (
    MassScale,
    MassScaleInfo,
    curves_of,
    finite_list,
    mass_scales_of,
)
from .request import file_title
from .setup import current_texts, setup_texts


__all__ = [
    'FitCurves',
    'FitCurvesInfo',
    'RunCurvesRequest',
    'SetupCurvesRequest'
]


# The quantiles of the bands of the curves of a fit (of 1 sigma of a
# Gaussian)
_BAND = (0.1587, 0.8413)

# The products of a fit that have samples of its parameters, the best
# first, and the most of the samples whose masses are evaluated
_SAMPLES = ('bootstrap', 'posterior', 'laplace')
_NMASS = 1000


class FitCurvesInfo(BaseModel):
    """
    The curves of a galaxy of a fit, of a run at its best fit or of a
    setup at its starts (see FitCurves): 'radius' (arcsec) and each
    curve, by name (none where not defined); the 16th and the 84th
    percentiles of each at its radii, of nsamples samples of the
    parameters of the run (none without any); the problems of the curves
    that failed; and the scales of the components of its mass.
    """
    curves: dict[str, list[float | None]]
    low: dict[str, list[float | None]]
    high: dict[str, list[float | None]]
    nsamples: int
    problems: list[str]
    masses: list[MassScaleInfo]


@dataclasses.dataclass
class FitCurves:
    """
    The curves of a galaxy of a fit, of a run at its best fit or of a
    setup at its starts (see curves_of: 'radius', and each of its
    functions of radii at them), with the problems of those that failed;
    and of a run with samples of its parameters (see _SAMPLES), the band
    of each curve (none of 'radius'): at each radius, the 16th and the
    84th percentiles of its values at them (nsamples of them; 0, and no
    bands, without any); and the scales of its mass, with their errors.
    """
    curves: dict[str, list[float | None]]
    low: dict[str, list[float | None]]
    high: dict[str, list[float | None]]
    nsamples: int
    problems: list[str]
    masses: list[MassScale]


class RunCurvesRequest(BaseModel):
    """
    A run whose curves to give (see Renders.run_curves): its folder,
    relative to the workspace, the index of its galaxy whose they are,
    and the most samples of its parameters of their bands.
    """
    run: str
    galaxy: int = Field(0, ge=0)
    samples: int = Field(100, ge=1, le=1000)

    kind: ClassVar[str] = 'run_curves'

    @property
    def title(self) -> str:
        return f"the curves of {self.run.split('/runs/')[-1]}"

    def render(self, context: RenderContext) -> FitCurves:
        """
        Return the curves of the galaxy at the best fit of the run (its
        fit/restart.yaml at its starts, of an older version of the
        format in the current one; see current_texts), and their bands
        of the samples of its parameters, if it has any, evenly spread
        in their weight, with the scales of its mass (see FitCurves).
        """
        record = context.workspace.open_run(self.run)
        with input_errors():
            best = record.products('restart_config')
            if not best:
                raise Invalid(f"the run '{self.run}' has no best fit")
            filename = record.filename(best[0])
            return _fit_curves(
                filename, current_texts(filename), self.galaxy, record,
                self.samples, context.tell)


class SetupCurvesRequest(BaseModel):
    """
    A setup whose curves to give at the starts of its parameters
    (see Renders.setup_curves): as SetupRequest, with the index of its
    galaxy whose they are.
    """
    path: str
    setup: dict[str, Any]
    galaxy: int = Field(0, ge=0)

    kind: ClassVar[str] = 'setup_curves'

    @property
    def title(self) -> str:
        return f"the curves of {file_title(self.path)}"

    def render(self, context: RenderContext) -> FitCurves:
        """
        Return the curves of the galaxy of the setup of the given
        options, as the file of the path (e.g. as it is edited), at the
        starts of its parameters, with the scales of its mass (see
        FitCurves).
        """
        filename = context.workspace.path(self.path)
        with input_errors():
            return _fit_curves(
                filename, setup_texts(filename, self.setup), self.galaxy,
                None, 0, context.tell)


def _fit_curves(
        filename: str,
        texts: Mapping[str, str] | None,
        galaxy: int,
        record: gbkfit.outputs.Run | None,
        samples: int,
        tell: Callable[[str], None]
) -> FitCurves:
    """
    Return the curves of the galaxy of the given index of a setup, of
    its file and the texts of the files that it is of, at the starts of
    its parameters; and of the record of a run, if given, their bands of
    the samples of its parameters, of at most the given number of them,
    and the errors of the scales of its mass.
    """
    tell('setting up')
    description = gbkfit.setup.describe(filename, texts)
    errors = [p for p in description.problems if p.severity == 'error']
    if errors:
        raise Invalid(str(errors[0]))
    group, space = description.group, description.params
    if group is None or space is None:
        raise Invalid("the setup has no galaxies and observations")
    if not 0 <= galaxy < len(group.galaxies()):
        raise Invalid(f"the setup has no galaxy {galaxy}")
    model, mapping = group.galaxies()[galaxy], group.mappings()[galaxy]

    def own(values: Mapping[str, Any]) -> dict[str, Any]:
        # The values of the galaxy, by its own names
        return {o: values[n] for o, n in mapping.items() if n in values}
    radius = largest_radius(model)
    functions = model.plan_functions()
    values = own(space.reference())
    tell('evaluating')
    curves, problems = curves_of(model, values, radius, functions)
    if record is None:
        return FitCurves(
            curves, {}, {}, 0, problems,
            mass_scales_of(model, values, radius, functions))
    kind = _samples_of(record)
    low, high, count = _bands(
        model, space, own, radius, functions,
        None if kind is None else record.read(record.products(kind)[0]),
        samples, [name for name in curves if name != 'radius'])
    return FitCurves(
        curves, low, high, count, problems, _fitted_masses(
            model, space, own, radius, functions, record))


def _samples_of(record: gbkfit.outputs.Run) -> str | None:
    """
    Return the kind of the best samples of its parameters that a run
    has (see _SAMPLES; None if it has none).
    """
    return next((kind for kind in _SAMPLES if record.products(kind)), None)


def _bands(
        galaxy: Galaxy,
        space: ParamSpace,
        own: Callable[[Mapping[str, Any]], dict[str, Any]],
        radius: float,
        functions: GalaxyFunctions,
        table: Any,
        samples: int,
        names: list[str]
) -> tuple[dict[str, list[float | None]], dict[str, list[float | None]],
           int]:
    """
    Return the bands of curves of a galaxy (see FitCurves: by name,
    their 16th and 84th percentiles at each radius, and the number of
    samples) of samples of its parameters (an astropy Table of a column
    for each element, and of the weights of the samples, if any; none:
    no bands), at most the given number, at even steps of the weight of
    those before them (evenly spread, if of equal weights): each the
    values of the free elements of the space, and of its solved ones, at
    a row (those of the galaxy by its own names, see own). A sample that
    the model cannot take (e.g. of a Laplace approximation, past a
    limit) is left out.
    """
    if table is None or not _samples_space(table, space):
        return {}, {}, 0
    count = 0
    stacks: dict[str, list[list[float]]] = {name: [] for name in names}
    for row, ntimes in zip(*_spread_rows(table, samples), strict=True):
        try:
            values = _sampled_values(table, space, row)
        except ParamEvaluationError:
            continue
        sample, _ = curves_of(galaxy, own(values), radius, functions)
        count += 1
        for name in names:
            if name in sample:
                curve = [np.nan if v is None else v for v in sample[name]]
                stacks[name].extend([curve] * ntimes)
    low, high = {}, {}
    for name, stack in stacks.items():
        if stack:
            quantiles = weighted_quantiles(np.asarray(stack), _BAND)
            low[name] = finite_list(quantiles[0])
            high[name] = finite_list(quantiles[1])
    return low, high, count


def _samples_space(table: Any, space: ParamSpace) -> bool:
    """
    Return whether a table has samples of the free elements of a space.
    """
    return len(table) > 0 and all(
        name in table.colnames for name in space.free_elements())


def _spread_rows(table: Any, count: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the rows of at most the given number of the samples of a
    table, at even steps of the weight of those before them (evenly
    spread, if of equal weights), and how many times each is drawn (more
    than once, of much weight).
    """
    weights = (
        np.asarray(table['weight'], float) if 'weight' in table.colnames
        else np.ones(len(table)))
    before = np.cumsum(weights)
    count = min(count, len(table))
    return np.unique(
        np.searchsorted(
            before, (np.arange(count) + 0.5) / count * before[-1]),
        return_counts=True)


def _sampled_values(
        table: Any, space: ParamSpace, row: int) -> Mapping[str, Any]:
    """
    Return the values of the parameters of a space at a sample, a row of
    a table of its free elements, and of its solved ones, if it has
    them.
    """
    solved = [name for name in space.solves() if name in table.colnames]
    return space.evaluate(
        {name: float(table[name][row]) for name in space.free_elements()},
        {name: float(table[name][row]) for name in solved})


def _fitted_masses(
        galaxy: Galaxy,
        space: ParamSpace,
        own: Callable[[Mapping[str, Any]], dict[str, Any]],
        radius: float,
        functions: GalaxyFunctions,
        record: gbkfit.outputs.Run
) -> list[MassScale]:
    """
    Return the scales of the mass of a galaxy of a fit
    (see mass_scales_of), as the page gives its parameters: of a
    bootstrap or of a fit of one solution, those of the best fit, with
    half their 16th to 84th percentiles over its samples (the refits, or
    the Laplace samples) as their errors; of a posterior, its median,
    with these percentiles as its errors; own: the values of the galaxy,
    by its own names, of those of the space.
    """
    scales = mass_scales_of(galaxy, own(space.reference()), radius, functions)
    kind = _samples_of(record)
    if not scales or kind is None:
        return scales
    table = record.read(record.products(kind)[0])
    if not _samples_space(table, space):
        return scales
    drawn: dict[str, list[float]] = {scale.name: [] for scale in scales}
    for row, ntimes in zip(*_spread_rows(table, _NMASS), strict=True):
        try:
            values = own(_sampled_values(table, space, row))
        except ParamEvaluationError:
            continue
        for scale in mass_scales_of(galaxy, values, radius, functions):
            if scale.value is not None:
                drawn[scale.name].extend([scale.value] * ntimes)
    for scale in scales:
        if scale.value is None or not drawn[scale.name]:
            continue
        low, median, high = np.quantile(
            drawn[scale.name], (_BAND[0], 0.5, _BAND[1]))
        # One that no free parameter changes has no errors
        if high - low <= 1e-9 * abs(median):
            continue
        if kind == 'posterior':
            scale.value = float(median)
            scale.below = float(median - low)
            scale.above = float(high - median)
        else:
            scale.below = scale.above = float(high - low) / 2
    return scales
