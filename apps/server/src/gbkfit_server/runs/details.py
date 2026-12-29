"""All that there is to see of a run: what its files say of it."""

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
    'Details',
    'FittedObservation',
    'RecipeSources',
    'RunDetail'
]


class FittedObservation(Model):
    """An observation of a run."""
    name: str | None
    """
    That which the setup gives it, else that of its piece; null:
    neither.
    """
    type: str


class RecipeSources(Model):
    """
    The pieces that the items of a recipe were, by name; null: it is
    written in the setup.
    """
    galaxies: tuple[str | None, ...]
    lenses: tuple[str | None, ...]
    observations: tuple[str | None, ...]


class RunDetail(Model):
    """A run, with its recipe and its result."""
    run: Run
    recipe: Options | None
    """
    As it ran or, if it waits, is to run, with its pieces in place;
    null: it failed before it wrote one, or it cannot be read.
    """
    best_fit_recipe: Options | None
    """
    That whose values start at its best fit, as a setup of its project;
    null: it has none.
    """
    sources: RecipeSources
    observations: tuple[FittedObservation, ...]
    elements: tuple[FittedElement, ...]
    """
    What it fits, until it has a result, whose values say it: what the
    values of its progress are of. Empty also of a recipe that cannot be
    set up (e.g. without its data).
    """
    result: FitResult | None
    """null: it has none, or result_problem says why."""
    result_problem: str | None
    """Why its result cannot be read; null: it can, or there is none."""
    log_end: str | None
    """
    The last lines that one which failed wrote, as this server heard
    them; null: none.
    """


class _RanRecipe(NamedTuple):
    """
    The recipe of a run: its options, the file that their paths are
    relative to, and the files of its pieces (None: not known).
    """
    options: dict[str, Any]
    filename: str
    sources: gbkfit.project.Sources | None


class Details:
    """
    What the files of the runs of a workspace say, for whoever looks at
    one.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    runs : KnownRuns
        What is known of the runs.
    """

    def __init__(self, workspace: Workspace, runs: KnownRuns):
        self._workspace = workspace
        self._runs = runs

    async def of(self, run_id: str) -> RunDetail:
        """
        Return all that is known of a run.

        Raises
        ------
        NotFound
            If there is no such run.
        WrongState
            If its folder does not say what it is.
        """
        async with self._runs.reading:
            known = await self._runs.find(run_id)
        if isinstance(known.told, UnreadableRun):
            raise WrongState(known.told.problem)
        return await asyncio.to_thread(
            self._read, known, self._runs.told(known))

    def progress(self, run_id: str) -> ProgressHistory:
        """Return the reports of a run, since it started."""
        files = self._open(run_id)
        if files is None or not files.products('progress'):
            return ProgressHistory(points=(), best=None)
        with self._reading():
            return read_history(files.filename(files.product('progress')))

    def log(self, run_id: str, after: int) -> Log:
        """Return the log of a run (see read_log)."""
        files = self._open(run_id)
        if files is None or not files.products('log'):
            return Log(lines=(), end=after)
        with self._reading():
            return read_log(
                files.filename(files.product('log')), after,
                files.state == 'running')

    def recipe(self, run_id: str) -> PieceText:
        """
        Return the text of the recipe of a run, as it ran or, if it
        waits, is to run.
        """
        files = self._open(run_id)
        if files is not None and files.products('config'):
            with self._reading():
                return PieceText(text=Path(files.filename(
                    files.product('config'))).read_text(encoding='utf-8'))
        launch = self._runs.launch_of(run_id)
        if launch is None:
            raise NotFound(f"{run_name_of(run_id)} has no recipe")
        return PieceText(text=config_text(_recipe_asked(launch).options))

    def posterior(self, run_id: str) -> tuple[Posterior, np.ndarray]:
        """Return the samples of the posterior of a run."""
        files = self._open(run_id)
        if files is not None and files.products('posterior'):
            with self._reading():
                if (result := read_result(files)) is not None:
                    return read_posterior(
                        files, tuple(result['solutions'][0]['free']))
        raise NotFound(f"{run_name_of(run_id)} has no posterior")

    @contextlib.contextmanager
    def _reading(self) -> Generator[None]:
        """
        In the block, read the files of a run: one that is gone is not
        found, by its name in the workspace.
        """
        with input_errors():
            try:
                yield
            except FileNotFoundError as e:
                raise NotFound(
                    f"no file '{self._workspace.relative(e.filename)}'"
                ) from e

    def _open(self, run_id: str) -> gbkfit.outputs.Run | None:
        """
        Open a run; None if it has written nothing yet, or failed before
        it did.
        """
        try:
            return self._workspace.open_run(run_id)
        except InUse:
            return None

    def _read(self, known: KnownRun, run: Run) -> RunDetail:
        """Read a run as it was told."""
        files = None if known.files is None else known.files.manifest
        ran = _recipe_of(files, known.launch)
        has_ended = isinstance(run, EndedRun)
        result, problem = None, None
        if files is not None and has_ended:
            try:
                with self._reading():
                    result = read_result(files)
            except ServiceError as e:
                problem = str(e)
        params, parameters = _parameters_of(ran)
        has_start = _has_start(ran)
        sources = self._sources_of(known, ran)
        return RunDetail(
            run=run, recipe=None if ran is None else ran.options,
            best_fit_recipe=None if files is None or not has_ended
            else _best_fit_recipe(
                files, self._workspace.path(known.place.project)),
            sources=sources, observations=_observations_of(ran, sources),
            elements=() if result is not None
            else fitted_elements(params, parameters, has_start),
            result=None if result is None
            else fit_result_of(result, params, parameters, has_start),
            result_problem=problem,
            log_end=None if known.launch is None or run.state != 'failed'
            else known.launch.log_end)

    def _sources_of(
            self, known: KnownRun, ran: _RanRecipe | None) -> RecipeSources:
        """Return the pieces that a recipe was made of."""
        return RecipeSources(**{
            section: () if ran is None or ran.sources is None
            else self._piece_names(
                known, ran.sources, getattr(ran.sources, section) or ())
            for section in RecipeSources.model_fields})

    def _piece_names(
            self, known: KnownRun, sources: gbkfit.project.Sources,
            files: Iterable[str | None]
    ) -> tuple[str | None, ...]:
        """
        Return the pieces of files of a project, by name; None for the
        file of the setup itself.
        """
        project = self._workspace.open_project(known.place.project)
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
) -> _RanRecipe | None:
    """
    Return the recipe of a run, of its files (None: it has none yet), or
    else as it is started; None if it has none that can be read.
    """
    if run is not None:
        with contextlib.suppress(Invalid):
            return _RanRecipe(
                recipe_of(run), run.filename(run.product('config')),
                run_sources(run))
    if launch is not None and launch.is_active and launch.texts is not None:
        with contextlib.suppress(Invalid):
            return _recipe_asked(launch)
    return None


def _recipe_asked(launch: Launch) -> _RanRecipe:
    """Return the recipe of a new run, as it was asked for."""
    with input_errors():
        read = gbkfit.setup.read_config(
            launch.setup_file, texts=launch.texts)
    return _RanRecipe(read.config, launch.setup_file, read.sources)


def _best_fit_recipe(
        run: gbkfit.outputs.Run, project: str) -> Options | None:
    """
    Return the recipe of a run of a project (its folder) that starts at
    the solution of its fit; of one that ended without it, at the best
    point that it tried. It is as a setup of the project has it: its
    files are named from there, or in full if they are out of it.
    """
    if (kind := best_fit_kind(run)) is None:
        return None
    try:
        recipe = recipe_of(run, kind)
    except Invalid:
        return None
    del recipe['version']
    # Of a file in a run, which says where its files are named from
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
        ran: _RanRecipe | None, sources: RecipeSources
) -> tuple[FittedObservation, ...]:
    """Return the observations of a recipe, of its pieces."""
    if ran is None:
        return ()
    observations = listify(ran.options.get('observations'))
    pieces = sources.observations or [None] * len(observations)
    return tuple(
        FittedObservation(name=one.get('name') or piece, type=one['type'])
        for one, piece in zip(observations, pieces, strict=True))


def _has_start(ran: _RanRecipe | None) -> bool:
    """
    Return whether the fitter of a recipe starts at the values of its
    parameters: a sampler does not.
    """
    fitter = {} if ran is None else ran.options.get('fitter') or {}
    return not any(
        kind.type == fitter.get('type') and 'posterior' in kind.provides
        for kind in library().fitter_kinds)


def _parameters_of(
        ran: _RanRecipe | None
) -> tuple[Mapping[str, Any], dict[str, FittedParameter]]:
    """
    Return the section of parameters of a recipe, and what the library
    says of them.
    """
    if ran is None:
        return {}, {}
    return ran.options.get('params') or {}, fitted_parameters(
        ran.filename, ran.options)
