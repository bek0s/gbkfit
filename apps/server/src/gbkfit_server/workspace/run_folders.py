"""
The folders of the runs of the setups of a project (runs/<setup>/<n>;
see gbkfit.project.Project.runs): deleted, moved as their setup is
renamed, or marked as paused; and what the runs were made of.
"""

import contextlib
import json
import os
import re
import shutil
from collections.abc import Sequence
from pathlib import Path

import gbkfit.outputs
import gbkfit.project
from gbkfit_server.errors import InUse, Invalid

from .text_files import write_text


__all__ = [
    'best_fit_kind',
    'check_ended',
    'delete_runs',
    'is_paused',
    'move_runs',
    'run_datasets',
    'run_sources',
    'set_paused'
]


# Where the files of a run say which folder it ran in, relative to their
# own: the root of a configuration (YAML), and the project of the
# sources of its setup (JSON)
_ROOT = re.compile(r'^(root: |  "project": ")([^"\n]+)', re.MULTILINE)

# The empty file that marks a run as paused, in its folder: it outlasts
# the server, and goes with the run
_PAUSED = 'paused'


def best_fit_kind(run: gbkfit.outputs.Run) -> str | None:
    """
    Return the kind of the configuration of a run whose values start at
    the solution of its result or, before it has one, at the best point
    that its fitter tried; None if it has neither.
    """
    return next((
        kind for kind in ('restart_config', 'best_config')
        if run.products(kind)), None)


def check_ended(runs: Sequence[gbkfit.project.RunRef]) -> None:
    """
    Check that no run of these is still running.

    Raises
    ------
    InUse
        If one is.
    """
    for run in runs:
        try:
            state = gbkfit.outputs.open(run.path).state
        except ValueError:
            # Without a manifest it is not running, or this server
            # starts it, which knows (see KnownRuns.busy)
            continue
        if state == 'running':
            raise InUse(
                f"the run {run.setup} #{run.number} is still running")


def delete_runs(runs: Sequence[gbkfit.project.RunRef]) -> None:
    """
    Delete the folders of runs, all or none, and those above them left
    empty. Only the folder of a run goes: one with its manifest, or an
    empty one (of a run that failed before it wrote anything).

    Raises
    ------
    InUse
        If one is still running.
    Invalid
        If one is not the folder of a run.
    """
    check_ended(runs)
    for run in runs:
        if os.listdir(run.path):
            try:
                gbkfit.outputs.open(run.path)
            except ValueError as e:
                raise Invalid(
                    f"{run.setup} #{run.number} is not deleted: {e}") from e
    for run in runs:
        shutil.rmtree(run.path)
        _prune(run)


def move_runs(
        project: gbkfit.project.Project,
        runs: Sequence[gbkfit.project.RunRef], setup: str
) -> list[gbkfit.project.RunRef]:
    """
    Move the runs of a setup, which have ended, to those of another
    name, which has none, and return them there: their numbers stay, and
    their files still lead to the folder that they ran in.
    """
    folder = project.runs_path(setup)
    os.makedirs(folder, exist_ok=True)
    moved = []
    for run in runs:
        target = os.path.join(folder, str(run.number))
        os.rename(run.path, target)
        # As far from the project as before, its files hold
        if os.path.relpath(project.path, target) \
                != os.path.relpath(project.path, run.path):
            _lead_back(run.path, target)
        _prune(run)
        moved.append(run._replace(setup=setup, path=target))
    return moved


def is_paused(path: str) -> bool:
    """
    Return whether the run in a folder is marked as paused: it is to go
    on (see set_paused).
    """
    return Path(path, _PAUSED).exists()


def set_paused(path: str, paused: bool) -> None:
    """
    Mark the run in a folder as paused, or no longer (see is_paused).
    """
    mark = Path(path, _PAUSED)
    if paused:
        mark.touch()
    else:
        mark.unlink(missing_ok=True)


def _lead_back(old: str, new: str) -> None:
    """
    Rewrite the relative paths of the files of a run moved from a folder
    to another to where they led from the old one (see _ROOT).
    """
    for path in (*Path(new).rglob('*.yaml'), *Path(new).rglob('setup.json')):
        text = path.read_text(encoding='utf-8')
        if (match := _ROOT.search(text)) is None:
            continue
        root = Path(old, path.relative_to(new)).parent / match[2]
        now = os.path.relpath(os.path.normpath(root), path.parent)
        write_text(path, text[:match.start(2)] + now + text[match.end(2):])


def _prune(run: gbkfit.project.RunRef) -> None:
    """
    Remove the folders above a run gone that it leaves empty.
    """
    with contextlib.suppress(OSError):
        os.removedirs(os.path.dirname(run.path))


def run_sources(run: gbkfit.outputs.Run) -> gbkfit.project.Sources | None:
    """
    Return the sources of the setup of a run (its product 'setup';
    see gbkfit.project.Sources); None if it has none (e.g. a run of a
    configuration outside a project) or they cannot be read.
    """
    try:
        with open(run.filename(run.product('setup')), encoding='utf-8') as f:
            return gbkfit.project.Sources.from_dict(json.load(f))
    except (ValueError, LookupError, OSError):
        return None


def run_datasets(
        project: gbkfit.project.Project, sources: gbkfit.project.Sources
) -> list[str | None]:
    """
    Return the dataset of each observation of the setup of a run, by
    name, of its sources (see run_sources): None for an observation
    without data, or with data in place.
    """
    names = []
    for source in sources.datasets or []:
        piece = None if source is None \
            else project.piece_ref(os.path.join(project.path, source))
        names.append(
            piece.name if piece is not None and piece.folder == 'datasets'
            else None)
    return names
