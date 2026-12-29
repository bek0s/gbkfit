"""The evaluation of a subject in a worker (see SubjectRequest)."""

import dataclasses
import os
import time

import gbkfit.outputs
from gbkfit_server.errors import Invalid, input_errors
from gbkfit_server.workspace.file_states import FileStates
from gbkfit_server.workspace.piece_files import piece_file, setup_file
from gbkfit_server.workspace.subjects import (
    GalaxyAlone,
    GalaxyThrough,
    RunModel,
    SetupModel,
    Subject,
)

from .context import RenderContext
from .cube import evaluate_alone
from .evaluated import Evaluated
from .fitted import evaluate_setup
from .request import galaxy_title
from .setup import current_texts, setup_texts
from .through import evaluate_through


__all__ = [
    'SubjectRequest'
]


@dataclasses.dataclass(frozen=True)
class SubjectRequest:
    """
    A subject to evaluate.

    Attributes
    ----------
    subject : Subject
        The subject.
    """
    subject: Subject

    @property
    def title(self) -> str:
        match self.subject:
            case GalaxyAlone(title=title, view=view):
                return f"{galaxy_title(title)}, cube {view}"
            case GalaxyThrough(title=title, observation=observation):
                seen = observation if isinstance(observation, str) \
                    else "an observation"
                return f"{galaxy_title(title)} through {seen}"
            case SetupModel(name=name):
                return f"{name} at its start"
            case RunModel(run=run):
                return f"{run.split('/runs/')[-1]} at its best fit"

    def render(self, context: RenderContext) -> Evaluated:
        """
        Evaluate the subject.

        Raises
        ------
        NotFound
            If what it names does not exist.
        Invalid
            If it cannot be evaluated: what it is of has an error, or a
            run has no best fit yet.
        """
        match self.subject:
            case GalaxyAlone():
                return evaluate_alone(context, self.subject)
            case GalaxyThrough():
                return evaluate_through(context, self.subject)
            case SetupModel():
                return _evaluate_setup(context, self.subject)
            case RunModel():
                return _evaluate_run(context, self.subject)


def _evaluate_setup(context: RenderContext, subject: SetupModel) -> Evaluated:
    """Evaluate a setup, as it is saved or as it is edited."""
    project = context.workspace.open_project(subject.project)
    if subject.content is None:
        filename, texts = setup_file(project, subject.name), None
    else:
        with input_errors():
            filename = str(piece_file(project, 'setups', subject.name))
        texts = setup_texts(filename, subject.content)
    return evaluate_setup(
        context, filename, texts, subject.observation, subject.part)


def _evaluate_run(context: RenderContext, subject: RunModel) -> Evaluated:
    """
    Evaluate a run at the solution of its result, or, before it has one,
    at the best point that its fitter tried.
    """
    since = time.time_ns()
    run = context.workspace.open_run(subject.run)
    best = run.products('restart_config') or run.products('best_config')
    if not best:
        raise Invalid(f"the run '{subject.run}' has no best fit yet")
    filename = run.filename(best[0])
    with input_errors():
        texts = current_texts(filename)
    # Its manifest says when it has a solution
    manifest = os.path.join(run.path, gbkfit.outputs.MANIFEST)
    return evaluate_setup(
        context, filename, texts, subject.observation, subject.part,
        FileStates.of([filename, manifest], since))
