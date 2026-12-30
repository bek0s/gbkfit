"""
The tasks that evaluate a subject in a worker. The result is the whole
evaluation (see evaluation_task), or only some views of it (see
views_task).
"""

import json
from collections.abc import Callable
from functools import partial

from gbkfit_server.errors import input_errors
from gbkfit_server.rendering.context import RenderContext
from gbkfit_server.rendering.task import RenderTask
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
from .evaluated import (
    Evaluated,
    EvaluatedCubes,
    EvaluatedModel,
    EvaluatedViews,
)
from .evaluated_setup import evaluate_setup
from .loaded_setup import load_run, load_setup, run_key, setup_key
from .through import evaluate_through, load_through, through_key


__all__ = [
    'cubes_key',
    'evaluate',
    'evaluation_task',
    'model_name',
    'title_of',
    'views_task'
]


def evaluation_task(subject: Subject) -> RenderTask[EvaluatedCubes]:
    """Return the task that evaluates a subject (see evaluate)."""
    return RenderTask(
        title_of(subject), partial(evaluate, subject=subject),
        _model_key(subject))


def views_task(
        subject: Subject, views: tuple[AnyView, ...]
) -> RenderTask[EvaluatedViews]:
    """
    Return the task that evaluates a subject (see evaluate) and cuts
    views of it in the worker. A view can be masked only by the subject
    itself, because the worker has no other cubes.
    """
    return RenderTask(
        title_of(subject),
        partial(_evaluate_views, subject=subject, views=views),
        _model_key(subject))


def title_of(subject: Subject) -> str:
    """Return the title of a subject, for people."""
    match subject:
        case GalaxyAlone(view=view):
            return f"{subject.full_title}, cube {view}"
        case GalaxyThrough(observation=observation):
            seen = observation if isinstance(observation, str) \
                else "an observation"
            return f"{subject.full_title} through {seen}"
        case SetupModel(setup=setup):
            return f"{setup} at its start"
        case RunModel(run_id=run_id):
            return f"{run_name_of(run_id)}, at its best fit"


def cubes_key(subject: Subject) -> str:
    """
    Return the key of the cubes of a subject, which depends on all of
    the subject except its title.
    """
    return subject.model_dump_json(exclude={'title'})


def model_name(subject: Subject) -> str:
    """
    Return the name of the model of a subject. It depends on the names
    in the subject, but not on options or values, so that it stays the
    same while a model is edited.
    """
    fields = subject.model_dump(
        mode='json', exclude={'title', 'values', 'shift'})
    return json.dumps({
        field: value for field, value in fields.items()
        if not isinstance(value, dict)})


def _model_key(subject: Subject) -> str:
    """Return the key of the model of a subject (see RenderTask)."""
    match subject:
        case SetupModel(project=project, setup=setup, content=content):
            return setup_key(project, setup, content)
        case RunModel(run_id=run_id):
            return run_key(run_id)
        case GalaxyThrough():
            return through_key(subject)
        case GalaxyAlone():
            return alone_key(subject)


def evaluate(context: RenderContext, subject: Subject) -> EvaluatedCubes:
    """
    Evaluate a subject.

    Raises
    ------
    NotFound
        If the subject names something that does not exist.
    Invalid
        If the subject has an error, or is a run without a best fit.
    """
    match subject:
        case GalaxyAlone():
            alone = load_alone(context, subject)
            return _last_of(alone, subject, lambda: evaluate_alone(
                context, alone, subject))
        case GalaxyThrough():
            through = load_through(context, subject)
            return _last_of(through, subject, lambda: evaluate_through(
                context, through, subject))
        case SetupModel():
            setup, params = load_setup(
                context, subject.project, subject.setup, subject.content)
        case RunModel():
            setup, params = load_run(context, subject.run_id)
    return _last_of(setup, subject, lambda: evaluate_setup(
        context, setup, params, subject.observation_index, subject.part))


def _last_of(
        loaded: EvaluatedModel, subject: Subject,
        evaluate_now: Callable[[], Evaluated]
) -> EvaluatedCubes:
    """
    Return the last evaluation of a loaded model. The model is evaluated
    now if that evaluation is of another subject, or if its files have
    changed.
    """
    key, last = cubes_key(subject), loaded.last
    if last is None or last.of != key or not last.files.are_current():
        # The old evaluation is freed first, because there may be no
        # memory for both
        loaded.last = None
        with input_errors():
            loaded.last = last = EvaluatedCubes(key, evaluate_now())
    return last


def _evaluate_views(
        context: RenderContext, subject: Subject, views: tuple[AnyView, ...]
) -> EvaluatedViews:
    """Evaluate a subject, and cut views of it (see views_task)."""
    cubes = evaluate(context, subject)
    return cubes.with_views(joined(
        cut(cubes, view, prefix=f'{place}/')
        for place, view in enumerate(views)))
