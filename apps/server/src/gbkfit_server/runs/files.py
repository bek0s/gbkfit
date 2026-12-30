"""
What the files of the run of a fit tell: the manifest, the result and
the recipe (see gbkfit.outputs).
"""

import contextlib
import dataclasses
import functools
import hashlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import ruamel.yaml

import gbkfit.migration
import gbkfit.outputs
import gbkfit.project
from gbkfit_server.describe.catalogue import library
from gbkfit_server.errors import MISTAKES, Invalid, message_of
from gbkfit_server.model import finite
from gbkfit_server.workspace.run_folders import (
    is_paused,
    run_datasets,
    run_sources,
)

from .models import FittedDataset, FitWarning, RunStatistics
from .results import read_result, warnings_of


__all__ = [
    'NEVER_STARTED',
    'EndedFacts',
    'FileState',
    'RunFiles',
    'machine_of',
    'manifest_time',
    'read_files',
    'recipe_of'
]


NEVER_STARTED = "it never started, or failed before it wrote anything"

# The state of a run by its files alone. 'dead' means that the manifest
# says the run is running, but its process is gone
type FileState = Literal[
    'running', 'dead', 'complete', 'failed', 'stopped', 'paused']

# The name of the module before the class of an error, in a traceback
_MODULE = re.compile(r'^(?:\w+\.)+(?=\w+\b)')
_TRACEBACK = 'Traceback (most recent call last):\n'

# How much of the end of a log is searched for a traceback, in bytes
_LOG_END = 1 << 16


@dataclasses.dataclass(frozen=True)
class EndedFacts:
    """What the files of an ended run tell (see EndedRun)."""
    datasets: tuple[FittedDataset, ...]
    fitter: str | None
    statistics: RunStatistics | None
    warnings: tuple[FitWarning, ...]
    has_posterior: bool
    data_revision: str | None
    problem: str | None


@dataclasses.dataclass(frozen=True)
class RunFiles:
    """
    The files of a run as they were read.

    Attributes
    ----------
    written : int
        When the manifest was written, in ns.
    manifest : Run
        The manifest.
    state : FileState
        The state of the run.
    not_resumed : str or None
        Why the run could not be resumed if it were stopped; None if it
        could.
    facts : EndedFacts or None
        What the files of an ended run tell; None if the run is running.
    """
    written: int
    manifest: gbkfit.outputs.Run
    state: FileState
    not_resumed: str | None
    facts: EndedFacts | None

    @property
    def progress_file(self) -> str | None:
        """
        The file of the reports of the progress; None if there is none
        yet.
        """
        for product in self.manifest.products('progress'):
            return self.manifest.filename(product)
        return None


def manifest_time(path: str) -> int | None:
    """
    Return when the manifest of the run in a folder was written, in ns.
    Return None if there is no manifest.
    """
    try:
        return os.stat(
            os.path.join(path, gbkfit.outputs.MANIFEST)).st_mtime_ns
    except OSError:
        return None


def read_files(
        project: gbkfit.project.Project, path: str,
        before: RunFiles | None = None
) -> RunFiles | None:
    """
    Read the files of the run in a folder of a project. If nothing
    changed since they were read before, return what was read then.
    Return None if the run has no manifest.

    Raises
    ------
    ValueError
        If the manifest cannot be read.
    """
    written = manifest_time(path)
    if written is None:
        return None
    if before is not None and before.written == written:
        manifest = before.manifest
        if (state := _state_of(manifest)) == before.state:
            return before
    else:
        manifest = gbkfit.outputs.open(path)
        state = _state_of(manifest)
    try:
        recipe = recipe_of(manifest)
    except Invalid:
        recipe = None
    return RunFiles(
        written, manifest, state, _why_not_resumed(manifest, recipe),
        None if state == 'running'
        else _facts_of(project, manifest, recipe, state))


def recipe_of(
        run: gbkfit.outputs.Run, kind: str = 'config') -> dict[str, Any]:
    """
    Return a configuration that a run wrote, in the current version of
    the format.

    Parameters
    ----------
    run : Run
        The run.
    kind : str, optional
        The kind of the product (see gbkfit.outputs). By default, the
        configuration that the run fitted.

    Raises
    ------
    Invalid
        If the run did not write the configuration, or if it cannot be
        read.
    """
    try:
        with open(run.filename(run.product(kind)), encoding='utf-8') as f:
            config = ruamel.yaml.YAML(typ='safe').load(f)
        gbkfit.migration.migrate(config)
    except (*MISTAKES, LookupError, ruamel.yaml.YAMLError) as e:
        raise Invalid(
            f"the recipe of the run cannot be read: {message_of(e)}") from e
    return config


def _why_not_resumed(
        run: gbkfit.outputs.Run, recipe: Mapping[str, Any] | None
) -> str | None:
    """
    Return why a run could not be resumed if it were stopped; None if it
    could. A run is resumed from the log of its evaluations. The recipe
    is None if it cannot be read.
    """
    if run.state == 'complete':
        return "it is complete"
    if recipe is None or not run.products('evaluations'):
        return "it kept no log of its evaluations to go on from"
    # A bootstrap is resumed from its own log
    if _needs_residuals(recipe.get('fitter')) \
            and not run.products('bootstrap_log'):
        return "its fitter needs residuals, which the log does not have"
    return None


def machine_of(path: str) -> str:
    """Return the name of the machine that does the run of a folder."""
    manifest = Path(path, gbkfit.outputs.MANIFEST).read_text(encoding='utf-8')
    return json.loads(manifest)['process']['machine']


def _state_of(run: gbkfit.outputs.Run) -> FileState:
    """Return the state of a run by its files."""
    if run.status == 'running' and run.state != 'running':
        return 'dead'
    if run.state == 'interrupted':
        return 'paused' if is_paused(run.path) else 'stopped'
    return run.state


@functools.cache
def _fitters_of_residuals() -> frozenset[str]:
    """Return the types of the fitters that need residuals."""
    return frozenset(
        kind.type for kind in library().fitter_kinds
        if 'residuals' in kind.needs)


def _needs_residuals(fitter: Any) -> bool:
    """
    Return whether a fitter needs residuals, or the fitter in its option
    `local` does.
    """
    return isinstance(fitter, dict) and (
        fitter.get('type') in _fitters_of_residuals()
        or _needs_residuals(fitter.get('local')))


def _facts_of(
        project: gbkfit.project.Project, run: gbkfit.outputs.Run,
        recipe: Mapping[str, Any] | None, state: FileState
) -> EndedFacts:
    """Return what the files of an ended run tell."""
    sources = run_sources(run)
    datasets = () if sources is None else tuple(
        FittedDataset(observation_index=index, name=name)
        for index, (source, name) in enumerate(zip(
            sources.datasets or (), run_datasets(project, sources),
            strict=True))
        if source is not None)
    result = None
    with contextlib.suppress(OSError, ValueError):
        result = read_result(run)
    return EndedFacts(
        datasets, None if result is None else result['fitter'].get('type'),
        None if result is None else _statistics_of(result),
        () if result is None else warnings_of(result),
        bool(run.products('posterior')), _data_revision(recipe),
        _last_error(run) if state == 'failed' else None)


def _statistics_of(result: Mapping[str, Any]) -> RunStatistics:
    """Return the statistics of the best solution of a result."""
    best = result['solutions'][0]
    return RunStatistics(
        reduced_chi2=finite(best['reduced_chi2']), bic=finite(best['bic']),
        npoints=best['nresiduals'])


def _data_revision(recipe: Mapping[str, Any] | None) -> str | None:
    """Return the data_revision of a recipe (see EndedRun)."""
    if recipe is None:
        return None
    # One dataset alone is the same as a list with one dataset
    sections = [
        section if isinstance(section, list) else [section]
        for section in (recipe.get('datasets'), recipe.get('likelihoods'))]
    text = json.dumps(sections, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _last_error(run: gbkfit.outputs.Run) -> str | None:
    """
    Return the error that ended a run: the error of the last traceback
    in the log. Return None if the log has no traceback.
    """
    try:
        with open(run.filename(run.product('log')), 'rb') as f:
            f.seek(max(0, os.fstat(f.fileno()).st_size - _LOG_END))
            text = f.read().decode(errors='replace')
    except (OSError, LookupError):
        return None
    _, found, traceback = text.rpartition(_TRACEBACK)
    lines = traceback.splitlines()
    frames = [i for i, line in enumerate(lines) if line.startswith(' ')]
    if not found or not frames:
        return None
    error = [line for line in lines[frames[-1] + 1:] if line.strip()]
    return _MODULE.sub('', ' '.join(error)) or None
