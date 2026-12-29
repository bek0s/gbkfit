"""
What the files of a run of a fit say of it (see gbkfit.outputs): its
manifest, its result and its recipe.
"""

import contextlib
import dataclasses
import functools
import hashlib
import json
import math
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
from gbkfit_server.workspace.run_folders import (
    is_paused,
    run_datasets,
    run_sources,
)

from .models import FittedDataset, FitWarning, RunStatistics


__all__ = [
    'NEVER_STARTED',
    'EndedFacts',
    'FileState',
    'RunFiles',
    'machine_of',
    'manifest_time',
    'read_files',
    'recipe_of',
    'why_not_resumed'
]


NEVER_STARTED = "it never started, or failed before it wrote anything"

# What the files of a run say of its state: 'dead' is one that they say
# is running, whose process is gone
type FileState = Literal[
    'running', 'dead', 'complete', 'failed', 'stopped', 'paused']

# What an error of Python has before its class, in a traceback
_MODULE = re.compile(r'^(?:\w+\.)+(?=\w+\b)')
_TRACEBACK = 'Traceback (most recent call last):\n'

# The end of the log of a run that is read for its last traceback
_LOG_END = 1 << 16


@dataclasses.dataclass(frozen=True)
class EndedFacts:
    """What the files of a run that ended say (see EndedRun)."""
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
    The files of a run as they were read: when its manifest was written
    (ns), what it says, the state it is in, why it cannot go on (None:
    it can), and the facts of one that ended (None: it is running).
    """
    written: int
    manifest: gbkfit.outputs.Run
    state: FileState
    not_resumed: str | None
    facts: EndedFacts | None

    @property
    def progress_file(self) -> str | None:
        """The file of the reports of its progress; None: none yet."""
        for product in self.manifest.products('progress'):
            return self.manifest.filename(product)
        return None


def manifest_time(path: str) -> int | None:
    """
    Return when the manifest of the run in a folder was written (ns);
    None if it has none.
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
    Read the files of the run in a folder of a project, if any changed
    since they were read before; None if it has no manifest.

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
        written, manifest, state, why_not_resumed(manifest, recipe),
        None if state == 'running'
        else _facts_of(project, manifest, recipe, state))


def recipe_of(run: gbkfit.outputs.Run) -> dict[str, Any]:
    """
    Return the configuration of a run as it ran, in the current version
    of the format.

    Raises
    ------
    Invalid
        If the run kept none, or it cannot be read.
    """
    try:
        with open(run.filename(run.product('config')), encoding='utf-8') as f:
            config = ruamel.yaml.YAML(typ='safe').load(f)
        gbkfit.migration.migrate(config)
    except (*MISTAKES, LookupError, ruamel.yaml.YAMLError) as e:
        raise Invalid(
            f"the recipe of the run cannot be read: {message_of(e)}") from e
    return config


def why_not_resumed(
        run: gbkfit.outputs.Run, recipe: Mapping[str, Any] | None
) -> str | None:
    """
    Return why a run of a recipe (None: it cannot be read) could not go
    on from the log of its evaluations if it is stopped; None if it can.
    """
    if run.state == 'complete':
        return "it is complete"
    if recipe is None or not run.products('evaluations'):
        return "it kept no log of its evaluations to go on from"
    # The bootstrap of a fit goes on from its own log
    if _needs_residuals(recipe.get('fitter')) \
            and not run.products('bootstrap_log'):
        return "its fitter needs residuals, which the log does not have"
    return None


def machine_of(path: str) -> str:
    """Return the machine that the run in a folder is running on."""
    manifest = Path(path, gbkfit.outputs.MANIFEST).read_text(encoding='utf-8')
    return json.loads(manifest)['process']['machine']


def _state_of(run: gbkfit.outputs.Run) -> FileState:
    """Return the state that the files of a run say."""
    if run.status == 'running' and run.state != 'running':
        return 'dead'
    if run.state == 'interrupted':
        return 'paused' if is_paused(run.path) else 'stopped'
    return run.state


@functools.cache
def _fitters_of_residuals() -> frozenset[str]:
    """Return the types of the fitters that need the residuals."""
    return frozenset(
        kind.type for kind in library().fitter_kinds
        if 'residuals' in kind.needs)


def _needs_residuals(fitter: Any) -> bool:
    """
    Return whether a fitter of the given options needs the residuals, or
    that which it runs does (its option local).
    """
    return isinstance(fitter, dict) and (
        fitter.get('type') in _fitters_of_residuals()
        or _needs_residuals(fitter.get('local')))


def _facts_of(
        project: gbkfit.project.Project, run: gbkfit.outputs.Run,
        recipe: Mapping[str, Any] | None, state: FileState
) -> EndedFacts:
    """Return the facts of a run that ended, in a state."""
    sources = run_sources(run)
    datasets = () if sources is None else tuple(
        FittedDataset(observation=index, name=name)
        for index, (source, name) in enumerate(zip(
            sources.datasets or (), run_datasets(project, sources),
            strict=True))
        if source is not None)
    result = _result_of(run) or {}
    return EndedFacts(
        datasets, (result.get('fitter') or {}).get('type'),
        _statistics_of(result), _warnings_of(result),
        bool(run.products('posterior')), _data_revision(recipe),
        _last_error(run) if state == 'failed' else None)


def _result_of(run: gbkfit.outputs.Run) -> dict[str, Any] | None:
    """Return the result of a run; None if it has none to be read."""
    with contextlib.suppress(OSError, LookupError, ValueError):
        return json.loads(Path(run.filename(run.product('fit_result')))
                          .read_text(encoding='utf-8'))
    return None


def _statistics_of(result: Mapping[str, Any]) -> RunStatistics | None:
    """Return the statistics of the best solution of a result."""
    if not result.get('solutions'):
        return None
    best = result['solutions'][0]
    return RunStatistics(
        reduced_chi2=_finite(best.get('reduced_chi2')),
        bic=_finite(best.get('bic')), npoints=best['nresiduals'])


def _warnings_of(result: Mapping[str, Any]) -> tuple[FitWarning, ...]:
    """
    Return what is wrong with a result, as the library says it; of one
    of an older version, what it kept of it.
    """
    if 'warnings' in result:
        return tuple(
            FitWarning(
                kind=x['kind'], message=x['message'],
                elements=tuple(x['elements']))
            for x in result['warnings'])
    if not result.get('solutions'):
        return ()
    covariance = result['solutions'][0].get('covariance') or {}
    found = [] if result.get('success') else [FitWarning(
        kind='not_converged', elements=(),
        message=f"it did not converge: {result.get('message')}")]
    for kind, key, message in (
            ('unconstrained', 'unconstrained', "the data do not constrain "),
            ('limits', 'at_bounds', "at a limit: ")):
        if elements := covariance.get(key):
            found.append(FitWarning(
                kind=kind, elements=tuple(elements),
                message=message + ', '.join(elements)))
    return tuple(found)


def _data_revision(recipe: Mapping[str, Any] | None) -> str | None:
    """Return the revision of the data of a recipe (see EndedRun)."""
    if recipe is None:
        return None
    # One piece alone is the same as a list of it
    sections = [
        section if isinstance(section, list) else [section]
        for section in (recipe.get('datasets'), recipe.get('likelihoods'))]
    text = json.dumps(sections, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _last_error(run: gbkfit.outputs.Run) -> str | None:
    """
    Return the error that ended a run: that of the last traceback of its
    log, after its frames; None if it has none.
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


def _finite(value: float | None) -> float | None:
    """Return a number, or None if there is none or it is not finite."""
    return value if value is not None and math.isfinite(value) else None
