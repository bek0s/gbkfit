"""What clients can read of a run, e.g. its recipe, result and log."""

import asyncio
import contextlib
import os
from collections.abc import Generator, Iterable, Mapping
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

import gbkfit.outputs
import gbkfit.project
import gbkfit.setup
from gbkfit.config import config_text
from gbkfit.utils.iterutils import listify
from gbkfit_server.describe.catalogue import library
from gbkfit_server.describe.fitted_parameters import (
    FittedParameter,
    fitted_parameters,
)
from gbkfit_server.errors import (
    InUse,
    Invalid,
    NotFound,
    ServiceError,
    WrongState,
    input_errors,
)
from gbkfit_server.model import Model, Options
from gbkfit_server.workspace.named_files import named_files, rename_file
from gbkfit_server.workspace.names import run_name_of
from gbkfit_server.workspace.pieces import PieceText
from gbkfit_server.workspace.run_folders import best_fit_kind, run_sources
from gbkfit_server.workspace.workspace import Workspace

from .files import recipe_of
from .known import KnownRun, KnownRuns, Launch
from .logs import Log, read_log
from .models import EndedRun, Run, UnreadableRun
from .posteriors import Posterior, read_posterior
from .progress import ProgressHistory, read_history
from .results import (
    FitResult,
    FittedElement,
    fit_result_of,
    fitted_elements,
    read_result,
)


__all__ = [
    'FittedObservation',
    'RanRecipe',
    'RecipeSources',
    'RunDetail',
    'asked_recipe',
    'run_detail',
    'run_log',
    'run_posterior',
    'run_progress',
    'run_recipe'
]


class FittedObservation(Model):
    """An observation of a run."""
    name: str | None
    """
    The name that the setup gives the observation, or else the name of
    the piece; null if there is neither.
    """
    type: str


class RecipeSources(Model):
    """
    The names of the pieces that the galaxies, the lenses and the
    observations of a recipe come from, in the order of the recipe. A
    name is null if the setup has the options itself.
    """
    galaxies: tuple[str | None, ...]
    lenses: tuple[str | None, ...]
    observations: tuple[str | None, ...]


class RunDetail(Model):
    """A run, with its recipe and its result."""
    run: Run
    recipe: Options | None
    """
    The recipe that the run fitted or, if the run waits, is to fit. The
    options of the pieces are in place of their names. null if the run
    failed before it wrote the recipe, or if it cannot be read.
    """
    best_fit_recipe: Options | None
    """
    The recipe with the values of the best fit as start values, ready to
    be saved as a setup of the project. null if there is no best fit.
    """
    sources: RecipeSources
    observations: tuple[FittedObservation, ...]
    elements: tuple[FittedElement, ...]
    """
    The elements that the run fits, for the names in the reports of its
    progress. Empty if the run has a result, whose values have the same
    facts, or if the recipe cannot be set up (e.g. if its data are
    missing).
    """
    result: FitResult | None
    """null if the run has no result, or if it cannot be read."""
    result_problem: str | None
    """
    Why the result cannot be read; null if it can, or if the run has no
    result.
    """
    log_end: str | None
    """
    The last lines that the process of a failed run wrote. null if the
    run did not fail, if it wrote nothing, or if this server did not
    start it.
    """


class RanRecipe(NamedTuple):
    """
    The recipe of a run.

    Attributes
    ----------
    options : dict
        The options, with those of the pieces in place of their names.
    filename : str
        The file of the recipe. Paths in the options are relative to its
        folder.
    sources : Sources or None
        The files of the pieces; None if they are not known.
    """
    options: dict[str, Any]
    filename: str
    sources: gbkfit.project.Sources | None


async def run_detail(
        workspace: Workspace, runs: KnownRuns, run_id: str) -> RunDetail:
    """
    Return a run with its recipe and its result.

    Raises
    ------
    NotFound
        If there is no such run.
    WrongState
        If the run is unreadable (see UnreadableRun).
    """
    async with runs.reading:
        known = await runs.find(run_id)
    if isinstance(known.told, UnreadableRun):
        raise WrongState(known.told.problem)
    return await asyncio.to_thread(
        _read, workspace, known, runs.told(known))


def run_progress(workspace: Workspace, run_id: str) -> ProgressHistory:
    """Return all the reports of the progress of a run."""
    files = _open(workspace, run_id)
    if files is None or not files.products('progress'):
        return ProgressHistory(points=(), best=None)
    with _reading(workspace):
        return read_history(files.filename(files.product('progress')))


def run_log(workspace: Workspace, run_id: str, after: int) -> Log:
    """Return the log of a run after a position (see read_log)."""
    files = _open(workspace, run_id)
    if files is None or not files.products('log'):
        return Log(lines=(), end=after)
    with _reading(workspace):
        return read_log(
            files.filename(files.product('log')), after,
            files.state == 'running')


def run_recipe(
        workspace: Workspace, runs: KnownRuns, run_id: str) -> PieceText:
    """
    Return the text of the recipe that a run fitted or, if the run
    waits, is to fit.
    """
    files = _open(workspace, run_id)
    if files is not None and files.products('config'):
        with _reading(workspace):
            return PieceText(text=Path(files.filename(
                files.product('config'))).read_text(encoding='utf-8'))
    if (launch := runs.launch_of(run_id)) is None:
        raise NotFound(f"{run_name_of(run_id)} has no recipe")
    return PieceText(text=config_text(asked_recipe(launch).options))


def run_posterior(
        workspace: Workspace, run_id: str) -> tuple[Posterior, np.ndarray]:
    """Return the samples of the posterior of a run."""
    files = _open(workspace, run_id)
    if files is not None and files.products('posterior'):
        with _reading(workspace):
            if (result := read_result(files)) is not None:
                return read_posterior(
                    files, tuple(result['solutions'][0]['free']))
    raise NotFound(f"{run_name_of(run_id)} has no posterior")


@contextlib.contextmanager
def _reading(workspace: Workspace) -> Generator[None]:
    """
    Turn the errors of reading the files of a run, in the block, into
    those of the server. A missing file is NotFound, with its path in
    the workspace.
    """
    with input_errors():
        try:
            yield
        except FileNotFoundError as e:
            raise NotFound(
                f"no file '{workspace.relative(e.filename)}'") from e


def _open(workspace: Workspace, run_id: str) -> gbkfit.outputs.Run | None:
    """
    Open a run. Return None if the run has no manifest yet, or failed
    before it wrote one.
    """
    try:
        return workspace.open_run(run_id)
    except InUse:
        return None


def _read(workspace: Workspace, known: KnownRun, run: Run) -> RunDetail:
    """Read the files of a run, which clients know as `run`."""
    files = None if known.files is None else known.files.manifest
    ran = _recipe_of(files, known.launch)
    has_ended = isinstance(run, EndedRun)
    result, problem = None, None
    if files is not None and has_ended:
        try:
            with _reading(workspace):
                result = read_result(files)
        except ServiceError as e:
            problem = str(e)
    params, parameters = _parameters_of(ran)
    has_start = _has_start(ran)
    sources = _sources_of(workspace, known, ran)
    return RunDetail(
        run=run, recipe=None if ran is None else ran.options,
        best_fit_recipe=None if files is None or not has_ended
        else _best_fit_recipe(files, workspace.path(known.place.project)),
        sources=sources, observations=_observations_of(ran, sources),
        elements=() if result is not None
        else fitted_elements(params, parameters, has_start),
        result=None if result is None
        else fit_result_of(result, params, parameters, has_start),
        result_problem=problem,
        log_end=None if known.launch is None or run.state != 'failed'
        else known.launch.log_end)


def _sources_of(
        workspace: Workspace, known: KnownRun, ran: RanRecipe | None
) -> RecipeSources:
    """Return the pieces that a recipe comes from."""
    if ran is None or ran.sources is None:
        return RecipeSources(galaxies=(), lenses=(), observations=())
    project, sources = workspace.open_project(known.place.project), ran.sources
    return RecipeSources(**{
        section: _piece_names(
            project, sources, getattr(sources, section) or ())
        for section in RecipeSources.model_fields})


def _piece_names(
        project: gbkfit.project.Project, sources: gbkfit.project.Sources,
        files: Iterable[str | None]
) -> tuple[str | None, ...]:
    """
    Return the names of the pieces of some files of a project. The name
    is None for the file of the setup itself.
    """
    names = []
    for file in files:
        if file is None or file == sources.file:
            names.append(None)
            continue
        piece = project.piece_ref(os.path.join(project.path, file))
        names.append(Path(file).stem if piece is None else piece.name)
    return tuple(names)


def _recipe_of(
        run: gbkfit.outputs.Run | None, launch: Launch | None
) -> RanRecipe | None:
    """
    Return the recipe of a run: from the files of the run, or else from
    the launch of a new run. Return None if neither can be read.
    """
    if run is not None:
        with contextlib.suppress(Invalid):
            return RanRecipe(
                recipe_of(run), run.filename(run.product('config')),
                run_sources(run))
    if launch is not None and launch.is_active and launch.texts is not None:
        with contextlib.suppress(Invalid):
            return asked_recipe(launch)
    return None


def asked_recipe(launch: Launch) -> RanRecipe:
    """Return the recipe of a new run from its launch."""
    with input_errors():
        read = gbkfit.setup.read_config(
            launch.setup_file, texts=launch.texts)
    return RanRecipe(read.config, launch.setup_file, read.sources)


def _best_fit_recipe(
        run: gbkfit.outputs.Run, project: str) -> Options | None:
    """
    Return the recipe of a run with the values of its best fit as start
    values. If the fit ended without a solution, take the best point
    that it tried. Return None if there is neither.

    The recipe is made to be a setup of the project: files in the
    project have paths relative to the folder of the project, other
    files have absolute paths.
    """
    if (kind := best_fit_kind(run)) is None:
        return None
    try:
        recipe = recipe_of(run, kind)
    except Invalid:
        return None
    del recipe['version']
    # The paths in the file are relative to its option `root`
    folder = os.path.dirname(run.filename(run.product(kind)))
    root = os.path.normpath(os.path.join(folder, recipe.pop('root', '.')))
    if root != project:
        for file in list(named_files(recipe, root)):
            is_in = Path(file.path).is_relative_to(project)
            rename_file(
                recipe, file,
                os.path.relpath(file.path, project) if is_in else file.path)
    return recipe


def _observations_of(
        ran: RanRecipe | None, sources: RecipeSources
) -> tuple[FittedObservation, ...]:
    """Return the observations of a recipe."""
    if ran is None:
        return ()
    observations = listify(ran.options.get('observations'))
    pieces = sources.observations or [None] * len(observations)
    return tuple(
        FittedObservation(name=one.get('name') or piece, type=one['type'])
        for one, piece in zip(observations, pieces, strict=True))


def _has_start(ran: RanRecipe | None) -> bool:
    """
    Return whether the fitter of a recipe starts at the values of the
    parameters. A sampler does not.
    """
    fitter = {} if ran is None else ran.options.get('fitter') or {}
    return not any(
        kind.type == fitter.get('type') and 'posterior' in kind.provides
        for kind in library().fitter_kinds)


def _parameters_of(
        ran: RanRecipe | None
) -> tuple[Mapping[str, Any], dict[str, FittedParameter]]:
    """
    Return the section `params` of a recipe, and what the library says
    of each parameter, by name.
    """
    if ran is None:
        return {}, {}
    return ran.options.get('params') or {}, fitted_parameters(
        ran.filename, ran.options)
