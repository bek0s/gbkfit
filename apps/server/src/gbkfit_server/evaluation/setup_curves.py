"""
The curves of the galaxies of setups and runs (see drawing.curves). The
curves of a setup are at the starts of its parameters. The curves of a
run are at its best fit, and have bands from the samples of its
parameters.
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


# The quantiles of the bands, which are 1 sigma of a Gaussian
_BAND = (0.1587, 0.8413)

# The products of a run that have samples of its parameters, the best
# first. How many samples are used at most for the errors of the masses.
_SAMPLES = ('bootstrap', 'posterior', 'laplace')
_NMASS = 1000


class SetupCurves(GalaxyCurves):
    """
    The curves of a galaxy of a setup at the starts of the parameters,
    or of a run at its best fit. Only the curves of a run have bands.
    """
    nsamples: int
    """
    The number of samples that the bands were made from. 0 if there are
    no bands.
    """


class SetupCurvesRequest(SetupDraft):
    """A request for the curves of a galaxy of a setup."""
    galaxy_index: int = Field(0, ge=0)


def run_curves_task(
        run_id: str, galaxy_index: int, samples: int
) -> RenderTask[SetupCurves]:
    """
    Return the task that draws the curves of a galaxy of a run at its
    best fit.

    Parameters
    ----------
    run_id : str
        The id of the run.
    galaxy_index : int
        The index of the galaxy in the setup of the run.
    samples : int
        How many samples of the parameters are used at most for the
        bands.
    """
    return RenderTask(
        f"the curves of {run_name_of(run_id)}", partial(
            _draw_run_curves, run_id=run_id, galaxy_index=galaxy_index,
            samples=samples), run_key(run_id))


def setup_curves_task(asked: SetupCurvesRequest) -> RenderTask[SetupCurves]:
    """Return the task that draws the curves of a galaxy of a setup."""
    return RenderTask(
        f"the curves of {asked.setup}",
        partial(_draw_setup_curves, asked=asked),
        setup_key(asked.project, asked.setup, asked.content))


def _draw_run_curves(
        context: RenderContext, run_id: str, galaxy_index: int, samples: int
) -> SetupCurves:
    """
    Draw the curves of a galaxy of a run (see run_curves_task). If the
    run has samples of its parameters, the curves have bands, and the
    mass scales have errors.

    Raises
    ------
    NotFound
        If there is no such run.
    Invalid
        If the run has no best fit, or no such galaxy.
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
    """Draw the curves of a galaxy of a setup, at the starts."""
    loaded, params = load_setup(
        context, asked.project, asked.setup, asked.content)
    with input_errors():
        fitted = _FittedGalaxy.of(loaded, params, asked.galaxy_index)
        context.tell('evaluating')
        return fitted.curves(None, 0)


class _FittedGalaxy(NamedTuple):
    """
    A galaxy of a setup, with all that its curves are drawn from.

    Attributes
    ----------
    galaxy : Galaxy
        The galaxy.
    names : Mapping of str to str
        The names of the parameters of the galaxy in the setup, by their
        names in the galaxy.
    space : ParamSpace
        The parameters of the setup.
    radius : float
        The largest radius of the galaxy (arcsec).
    functions : GalaxyFunctions
        The plan of the functions of radius of the galaxy.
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
        Draw the curves of the galaxy at the starts of the parameters,
        and find its mass scales.

        Parameters
        ----------
        samples : _Samples or None
            The samples for the bands of the curves and for the errors
            of the mass scales. None for curves without bands, and mass
            scales without errors.
        count : int
            How many samples are used at most for the bands.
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
            kpc_per_arcsec=drawn.kpc_per_arcsec, nsamples=nsamples)

    def _own(self, values: Mapping[str, Any]) -> dict[str, Any]:
        """Return the values of the galaxy, by their names in it."""
        return {
            own: values[name] for own, name in self.names.items()
            if name in values}

    def _scales(self, values: dict[str, Any]) -> list[MassScale]:
        """Return the mass scales of the galaxy at its values."""
        return mass_scales_of(
            self.galaxy, values, self.radius, self.functions)

    def _bands(
            self, samples: _Samples, count: int, curves: Iterable[CurveOf]
    ) -> tuple[dict[CurveOf, Band], int]:
        """
        Return the bands of the curves, from at most `count` samples,
        and the number of samples that were used.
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
        Return the mass scales with their errors from the samples. The
        values and errors follow the same rules as those of the
        parameters (see estimate_of).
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
        The product of the run that has the samples (see _SAMPLES).
    table : Table
        The samples. Each free or solved element of the parameters has a
        column. There is a column for the weights, if they differ.
    counts_beam, is_scaled : bool
        How the errors of the covariance of the fit were made (see
        FitError).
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
        Return the best samples of a run. Return None if the run has no
        samples of all free elements of the parameters.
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
        Yield the values of the parameters at samples that are drawn by
        their weights (see drawn_evenly), and how many times each sample
        was drawn. At most `count` samples are drawn. A sample that the
        parameters cannot take is left out, e.g. a sample of a Laplace
        approximation that is beyond a limit.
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
        Return a mass scale with its error (see estimate_of), from its
        values at the samples. The spread is half of the range from the
        16th to the 84th percentile. The scale has no error if no free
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
