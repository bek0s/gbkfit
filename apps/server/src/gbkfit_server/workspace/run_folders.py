"""
The folders of the runs of a project, runs/<setup>/<number> (see
gbkfit.project.Project.runs): deleted, moved with their setup, and
marked as paused. The caller makes sure that a run to delete or move is
not going (see gbkfit_server.tasks.jobs).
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
from gbkfit_server.errors import WrongState
from gbkfit_server.files.text import write_text

from .names import run_name


__all__ = [
    'best_fit_kind',
    'delete_runs',
    'is_paused',
    'move_runs',
    'run_datasets',
    'run_sources',
    'set_paused'
]


# Two files of a run contain the path of the project, relative to
# themselves: a configuration (YAML) as its root, and the sources of the
# setup (JSON) as their project
_ROOT = re.compile(r'^(root: |  "project": ")([^"\n]+)', re.MULTILINE)

# This empty file in the folder of a run marks the run as paused. The
# mark survives a restart of the server.
_PAUSED = 'paused'


def best_fit_kind(run: gbkfit.outputs.Run) -> str | None:
    """
    Return the kind of the configuration that starts at the best known
    values of a run. This is the solution of the result, or the best
    point so far while there is no result; None if the run has neither.
    """
    return next((
        kind for kind in ('restart_config', 'best_config')
        if run.products(kind)), None)


def delete_runs(runs: Sequence[gbkfit.project.RunRef]) -> None:
    """
    Delete the folders of runs, and the empty folders above them. If one
    cannot be deleted, none is.

    A folder is deleted only if it has the manifest of a run, or is
    empty. The folder is empty if the run has failed before it wrote
    anything.

    Raises
    ------
    WrongState
        If a folder has files, but no manifest of a run.
    """
    for run in runs:
        if os.listdir(run.path):
            try:
                gbkfit.outputs.open(run.path)
            except ValueError as e:
                raise WrongState(
                    f"{run_name(run.setup, run.number)} is not deleted: {e}"
                ) from e
    for run in runs:
        shutil.rmtree(run.path)
        _prune(run)


def move_runs(
        project: gbkfit.project.Project,
        runs: Sequence[gbkfit.project.RunRef], setup: str
) -> list[gbkfit.project.RunRef]:
    """
    Move the runs of a setup to another name, and return the moved runs.
    The runs must have ended, and the new name must have no runs. The
    numbers of the runs stay, and the paths in their files are still
    correct.
    """
    folder = project.runs_path(setup)
    os.makedirs(folder, exist_ok=True)
    moved = []
    for run in runs:
        target = os.path.join(folder, str(run.number))
        os.rename(run.path, target)
        # At the same depth, the relative paths in the files stay
        # correct
        if os.path.relpath(project.path, target) \
                != os.path.relpath(project.path, run.path):
            _lead_back(run.path, target)
        _prune(run)
        moved.append(run._replace(setup=setup, path=target))
    return moved


def is_paused(path: str) -> bool:
    """
    Return whether the run in a folder is marked as paused, so that it
    is to go on (see set_paused).
    """
    return Path(path, _PAUSED).exists()


def set_paused(path: str, paused: bool) -> None:
    """
    Mark the run in a folder as paused, or remove the mark (see
    is_paused).
    """
    mark = Path(path, _PAUSED)
    if paused:
        mark.touch()
    else:
        mark.unlink(missing_ok=True)


def _lead_back(old: str, new: str) -> None:
    """
    Correct the paths in the files of a run that has moved, so they lead
    to the same project as before (see _ROOT).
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
    Remove the folders above a deleted or moved run if they are empty.
    """
    with contextlib.suppress(OSError):
        os.removedirs(os.path.dirname(run.path))


def run_sources(run: gbkfit.outputs.Run) -> gbkfit.project.Sources | None:
    """
    Return the sources of the setup of a run (see
    gbkfit.project.Sources), from its product 'setup'. Return None if
    they cannot be read, or if there are none, e.g. for a configuration
    outside a project.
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
    Return the name of the dataset for each observation of a run, from
    its sources (see run_sources). The name is None if the observation
    has no data, or if its dataset is not a piece of the project.
    """
    names = []
    for source in sources.datasets or []:
        piece = None if source is None \
            else project.piece_ref(os.path.join(project.path, source))
        names.append(
            piece.name if piece is not None and piece.folder == 'datasets'
            else None)
    return names
