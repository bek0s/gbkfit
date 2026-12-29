"""
The evaluation of a subject in a worker: all of it (see SubjectRequest),
or some views of it (see SubjectViewsRequest).
"""

import dataclasses
import json
from collections.abc import Callable

from gbkfit_server.errors import input_errors
from gbkfit_server.views.cut import cut, joined
from gbkfit_server.views.requests import AnyView
from gbkfit_server.workspace.names import run_name_of
from gbkfit_server.workspace.subjects import (
    GalaxyAlone,
    GalaxyThrough,
    RunModel,
    SetupModel,
    Subject,
)

from .alone import alone_key, evaluate_alone, load_alone
from .context import RenderContext
from .evaluated import Evaluated, EvaluatedCubes, EvaluatedViews
from .evaluated_setup import evaluate_setup
from .kept import LoadedModel
from .loaded_setup import load_run, load_setup, run_key, setup_key
from .request import galaxy_title
from .through import evaluate_through, load_through, through_key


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
            case SetupModel(setup=setup):
                return f"{setup} at its start"
            case RunModel(run_id=run_id):
                return f"{run_name_of(run_id)}, at its best fit"

    @property
    def model_key(self) -> str:
        match self.subject:
            case SetupModel(project=project, setup=setup, content=content):
                return setup_key(project, setup, content)
            case RunModel(run_id=run_id):
                return run_key(run_id)
            case GalaxyThrough():
                return through_key(self.subject)
            case GalaxyAlone():
                return alone_key(self.subject)

    @property
    def cubes_key(self) -> str:
        """What its cubes are of: all of it, but what it is called."""
        return self.subject.model_dump_json(exclude={'title'})

    @property
    def name(self) -> str:
        """
        What it is called by the names in it, whatever its options and
        its values are now.
        """
        subject = self.subject.model_dump(
            mode='json', exclude={'title', 'values', 'shift'})
        return json.dumps({
            field: value for field, value in subject.items()
            if not isinstance(value, dict)})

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
            case GalaxyAlone() as subject:
                alone = load_alone(context, subject)
                return self._last_of(alone, lambda: evaluate_alone(
                    context, alone, subject))
            case GalaxyThrough() as subject:
                through = load_through(context, subject)
                return self._last_of(through, lambda: evaluate_through(
                    context, through, subject))
            case SetupModel() as subject:
                setup, params = load_setup(
                    context, subject.project, subject.setup, subject.content)
            case RunModel() as subject:
                setup, params = load_run(context, subject.run_id)
        return self._last_of(setup, lambda: evaluate_setup(
            context, setup, params, subject.observation_index, subject.part))

    def _last_of(
            self, loaded: LoadedModel, evaluate: Callable[[], Evaluated]
    ) -> EvaluatedCubes:
        """
        Return the last evaluation of a loaded model, evaluated now
        unless it is of this subject.
        """
        last = loaded.last
        if last is None or last.of != self.cubes_key \
                or not last.files.are_current():
            # Without the old one: there may be no room for both
            loaded.last = None
            with input_errors():
                loaded.last = last = EvaluatedCubes(
                    self.cubes_key, evaluate())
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
    def model_key(self) -> str:
        return self.of.model_key

    def render(self, context: RenderContext) -> EvaluatedViews:
        """
        Evaluate the subject (see SubjectRequest.render), and cut its
        views.
        """
        cubes = self.of.render(context)
        return cubes.with_views(joined(
            cut(cubes, view, prefix=f'{place}/')
            for place, view in enumerate(self.views)))
