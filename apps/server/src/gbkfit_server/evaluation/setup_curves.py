"""
The curves of the galaxies of setups (see curves): at the starts of
their parameters, and at the best fit of a run, with their bands of the
samples of its parameters.
"""

import dataclasses
from collections.abc import Iterable, Iterator, Mapping
from functools import partial
from typing import Any, NamedTuple

import numpy as np
from pydantic import Field

import gbkfit.outputs
from gbkfit.fitting import weighted_quantiles
from gbkfit.model import Galaxy, GalaxyFunctions
from gbkfit.params import ParamEvaluationError, ParamSpace
from gbkfit_server.describe.estimates import (
    covariance_error,
    drawn_evenly,
    estimate_of,
)
from gbkfit_server.drawing.curves import (
    Band,
    CurveOf,
    GalaxyCurves,
    MassScale,
    curves_of,
    mass_scales_of,
)
from gbkfit_server.errors import Invalid, input_errors
from gbkfit_server.rendering.context import RenderContext
from gbkfit_server.rendering.task import RenderTask
from gbkfit_server.scene.radius import largest_radius
from gbkfit_server.workspace.drafts import SetupDraft
from gbkfit_server.workspace.names import run_name_of

from .loaded_setup import (
    LoadedSetup,
    SetupParams,
    load_run,
    load_setup,
    run_key,
    setup_key,
)


__all__ = [
    'SetupCurves',
    'SetupCurvesRequest',
    'run_curves_task',
    'setup_curves_task'
]


# The quantiles of the bands of the curves of a fit (of 1 sigma of a
# Gaussian)
_BAND = (0.1587, 0.8413)

# The products of a fit that have samples of its parameters, the best
# first, and the most of the samples whose masses are evaluated
_SAMPLES = ('bootstrap', 'posterior', 'laplace')
_NMASS = 1000


class SetupCurves(GalaxyCurves):
    """
    The curves of a galaxy of a setup, at its starts, or at the best fit
    of a run, with their bands.
    """
    nsamples: int
    """The samples that the bands are of; 0: there are no bands."""


class SetupCurvesRequest(SetupDraft):
    """A setup, and which of its galaxies to draw the curves of."""
    galaxy_index: int = Field(0, ge=0)


def run_curves_task(
        run_id: str, galaxy_index: int, samples: int
) -> RenderTask[SetupCurves]:
    """
    Return the task of drawing the curves of a galaxy of a run at its
    best fit, with their bands of at most so many samples of its
    parameters.
    """
    return RenderTask(
        f"the curves of {run_name_of(run_id)}", partial(
            _draw_run_curves, run_id=run_id, galaxy_index=galaxy_index,
            samples=samples), run_key(run_id))


def setup_curves_task(asked: SetupCurvesRequest) -> RenderTask[SetupCurves]:
    """Return the task of drawing the curves of a galaxy of a setup."""
    return RenderTask(
        f"the curves of {asked.setup}",
        partial(_draw_setup_curves, asked=asked),
        setup_key(asked.project, asked.setup, asked.content))


def _draw_run_curves(
        context: RenderContext, run_id: str, galaxy_index: int, samples: int
) -> SetupCurves:
    """
    Draw the curves of a galaxy of a run (see run_curves_task), with
    their bands and the errors of the scales of the mass, if the run has
    samples of its parameters.

    Raises
    ------
    NotFound
        If there is no such run.
    Invalid
        If it has no best fit yet, or no such galaxy.
    """
    loaded, params = load_run(context, run_id)
    with input_errors():
        fitted = _FittedGalaxy.of(loaded, params, galaxy_index)
        context.tell('evaluating')
        return fitted.curves(
            _Samples.of(context.workspace.open_run(run_id), fitted.space),
            samples)


def _draw_setup_curves(
        context: RenderContext, asked: SetupCurvesRequest) -> SetupCurves:
    """Draw the curves of a galaxy of a setup, at its starts."""
    loaded, params = load_setup(
        context, asked.project, asked.setup, asked.content)
    with input_errors():
        fitted = _FittedGalaxy.of(loaded, params, asked.galaxy_index)
        context.tell('evaluating')
        return fitted.curves(None, 0)


class _FittedGalaxy(NamedTuple):
    """
    A galaxy of a setup, to draw its curves at values of the parameters
    of the setup.

    Attributes
    ----------
    galaxy : Galaxy
        The galaxy.
    names : Mapping of str to str
        The names of its parameters in the setup, by its own.
    space : ParamSpace
        The parameters of the setup.
    radius : float
        The largest radius of the galaxy (arcsec).
    functions : GalaxyFunctions
        Its functions of the radius, planned.
    """
    galaxy: Galaxy
    names: Mapping[str, str]
    space: ParamSpace
    radius: float
    functions: GalaxyFunctions

    @classmethod
    def of(
            cls, loaded: LoadedSetup, params: SetupParams, index: int
    ) -> _FittedGalaxy:
        """
        Return a galaxy of a setup, by its index.

        Raises
        ------
        Invalid
            If there is no such galaxy.
        """
        galaxies = loaded.group.galaxies()
        if index >= len(galaxies):
            raise Invalid(f"the setup has no galaxy {index}")
        galaxy = galaxies[index]
        return cls(
            galaxy, loaded.group.mappings()[index], params.space,
            largest_radius(galaxy), galaxy.plan_functions())

    def curves(self, samples: _Samples | None, count: int) -> SetupCurves:
        """
        Draw its curves at the starts of the parameters, with their
        bands of at most a count of samples, and the scales of its mass,
        with their errors; without samples, with neither.
        """
        start = self._own(self.space.reference())
        drawn = curves_of(self.galaxy, start, self.radius, self.functions)
        bands, nsamples = ({}, 0) if samples is None \
            else self._bands(samples, count, drawn.values)
        scales = self._scales(start)
        return SetupCurves(
            problems=drawn.problems, radii=tuple(drawn.radii.tolist()),
            curves=drawn.curves(bands),
            mass_scales=tuple(
                scales if samples is None
                else self._with_errors(scales, samples)),
            nsamples=nsamples)

    def _own(self, values: Mapping[str, Any]) -> dict[str, Any]:
        """Return the values of the galaxy, by its own names."""
        return {
            own: values[name] for own, name in self.names.items()
            if name in values}

    def _scales(self, values: dict[str, Any]) -> list[MassScale]:
        """Return the scales of its mass at its values."""
        return mass_scales_of(
            self.galaxy, values, self.radius, self.functions)

    def _bands(
            self, samples: _Samples, count: int, curves: Iterable[CurveOf]
    ) -> tuple[dict[CurveOf, Band], int]:
        """
        Return the bands of its curves over at most a count of samples,
        and how many these are.
        """
        stacks: dict[CurveOf, list[np.ndarray]] = {of: [] for of in curves}
        nsamples = 0
        for values, ntimes in samples.spread(self.space, count):
            nsamples += 1
            drawn = curves_of(
                self.galaxy, self._own(values), self.radius, self.functions)
            for of, stack in stacks.items():
                if of in drawn.values:
                    curve = drawn.values[of]
                    stack.extend([
                        np.where(np.isfinite(curve), curve, np.nan)] * ntimes)
        return {
            of: Band(*weighted_quantiles(np.asarray(stack), _BAND))
            for of, stack in stacks.items() if stack}, nsamples

    def _with_errors(
            self, scales: list[MassScale], samples: _Samples
    ) -> list[MassScale]:
        """
        Return the scales of its mass as its parameters are quoted (see
        estimate_of), of their values over the samples.
        """
        drawn: dict[str, list[float]] = {scale.name: [] for scale in scales}
        for values, ntimes in samples.spread(self.space, _NMASS) \
                if scales else ():
            for scale in self._scales(self._own(values)):
                if scale.value is not None:
                    drawn[scale.name].extend([scale.value] * ntimes)
        return [
            scale if scale.value is None or not drawn[scale.name]
            else samples.quoted(scale, drawn[scale.name])
            for scale in scales]


@dataclasses.dataclass(frozen=True)
class _Samples:
    """
    The samples of the parameters of a fit.

    Attributes
    ----------
    kind : str
        The product that they are (see _SAMPLES).
    table : Table
        A column of the values of each free element, and of each solved
        one, and one of the weights of the samples, if they differ.
    counts_beam, is_scaled : bool
        Those of the errors of the covariance of the fit (see FitError).
    """
    kind: str
    table: Any
    counts_beam: bool
    is_scaled: bool

    @classmethod
    def of(
            cls, run: gbkfit.outputs.Run, space: ParamSpace
    ) -> _Samples | None:
        """
        Return the best samples that a run has of the free elements of a
        space; None if it has none.
        """
        kind = next((kind for kind in _SAMPLES if run.products(kind)), None)
        if kind is None:
            return None
        table = run.read(run.products(kind)[0])
        if len(table) == 0 or any(
                name not in table.colnames for name in space.free_elements()):
            return None
        solutions = [
            solution for result in run.products('fit_result')
            for solution in run.read(result)['solutions']]
        covariance = solutions[0].get('covariance') if solutions else None
        return cls(
            kind, table, 'raw_std' in (covariance or {}),
            (covariance or {}).get('scaled', False))

    def spread(
            self, space: ParamSpace, count: int
    ) -> Iterator[tuple[Mapping[str, Any], int]]:
        """
        Yield the values of the parameters at no more than a count of
        the samples, by their weights (see drawn_evenly), and how many
        times each is drawn. A sample that the model cannot take (e.g.
        of a Laplace approximation, past a limit) is left out.
        """
        table = self.table
        rows, ntimes = np.unique(
            drawn_evenly(table, min(count, len(table))), return_counts=True)
        solved = [name for name in space.solves() if name in table.colnames]
        for row, times in zip(rows, ntimes, strict=True):
            try:
                values = space.evaluate(
                    {name: float(table[name][row])
                     for name in space.free_elements()},
                    {name: float(table[name][row]) for name in solved})
            except ParamEvaluationError:
                continue
            yield values, int(times)

    def quoted(self, scale: MassScale, values: list[float]) -> MassScale:
        """
        Return a scale of a mass as it is quoted (see estimate_of), of
        its values at the samples: its spread is half of what is between
        their 16th and 84th percentiles. It has no error if no free
        parameter changes it.
        """
        low, median, high = map(
            float, np.quantile(values, (_BAND[0], 0.5, _BAND[1])))
        if high - low <= 1e-9 * abs(median):
            return scale
        half = (high - low) / 2
        estimate = estimate_of(
            scale.value,
            half if self.kind == 'bootstrap' else None,
            (low, median, high) if self.kind == 'posterior' else None,
            covariance_error(half, None, self.counts_beam, self.is_scaled)
            if self.kind == 'laplace' else None)
        return scale.model_copy(update=dict(
            value=estimate.value, error=estimate.error))
