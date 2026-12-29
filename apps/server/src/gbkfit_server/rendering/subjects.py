"""
The evaluation of a subject in a worker: all of it (see SubjectRequest),
or some views of it (see SubjectViewsRequest).
"""

import dataclasses

import numpy as np

from gbkfit_server.errors import input_errors
from gbkfit_server.views.cut import cut, joined
from gbkfit_server.views.requests import AnyView
from gbkfit_server.workspace.subjects import (
    GalaxyAlone,
    GalaxyThrough,
    RunModel,
    SetupModel,
    Subject,
)

from .context import RenderContext
from .cube import evaluate_alone
from .evaluated import EvaluatedCubes, Evaluation
from .fitted import evaluate_setup
from .request import galaxy_title
from .setups import load_run, load_setup, run_key, setup_key
from .through import evaluate_through


__all__ = [
    'SubjectRequest',
    'SubjectViewsRequest'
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

    @property
    def model_key(self) -> str | None:
        match self.subject:
            case SetupModel(project=project, name=name, content=content):
                return setup_key(project, name, content)
            case RunModel(run=run):
                return run_key(run)
            case _:
                return None

    @property
    def cubes_key(self) -> str:
        """What its cubes are of: all of it, but what it is called."""
        return self.subject.model_dump_json(exclude={'title'})

    def render(self, context: RenderContext) -> EvaluatedCubes:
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
                evaluated = evaluate_alone(context, self.subject)
            case GalaxyThrough():
                evaluated = evaluate_through(context, self.subject)
            case SetupModel() | RunModel():
                return self._of_loaded(context, self.subject)
        return EvaluatedCubes(self.cubes_key, evaluated)

    def _of_loaded(
            self, context: RenderContext, subject: SetupModel | RunModel
    ) -> EvaluatedCubes:
        """Evaluate a setup or a run, unless that was done last."""
        loaded, params = load_run(context, subject.run) \
            if isinstance(subject, RunModel) else load_setup(
                context, subject.project, subject.name, subject.content)
        last = loaded.last
        if last is None or last.of != self.cubes_key \
                or not last.files.are_current():
            loaded.last = None
            with input_errors():
                loaded.last = last = EvaluatedCubes(
                    self.cubes_key, evaluate_setup(
                        context, loaded, params, subject.observation,
                        subject.part))
        return last


@dataclasses.dataclass(frozen=True)
class SubjectViewsRequest:
    """
    Views of a subject, to cut where it is evaluated.

    Attributes
    ----------
    of : SubjectRequest
        The subject.
    views : tuple of AnyView
        The views, each masked by the subject itself, if at all.
    """
    of: SubjectRequest
    views: tuple[AnyView, ...]

    @property
    def title(self) -> str:
        return self.of.title

    @property
    def model_key(self) -> str | None:
        return self.of.model_key

    def render(
            self, context: RenderContext
    ) -> tuple[Evaluation, dict[str, np.ndarray]]:
        """
        Evaluate the subject (see SubjectRequest.render), and cut its
        views.
        """
        cubes = self.of.render(context)
        return cubes.with_views(joined(
            cut(cubes, view, prefix=f'{place}/')
            for place, view in enumerate(self.views)))
