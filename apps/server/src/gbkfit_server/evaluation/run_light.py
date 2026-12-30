"""The light of a run at its best fit, evaluated in a worker."""

from functools import partial

from gbkfit_server.errors import input_errors
from gbkfit_server.rendering.context import RenderContext
from gbkfit_server.rendering.task import RenderTask
from gbkfit_server.scene.light import Light, light_of
from gbkfit_server.workspace.names import run_name_of

from .evaluated_setup import check_observation
from .loaded_setup import load_run, run_key


__all__ = [
    'run_light_task'
]


def run_light_task(run_id: str, observation_index: int) -> RenderTask[Light]:
    """
    Return the task that evaluates the light of a run at its best fit,
    as one of its observations sees it.
    """
    return RenderTask(
        f"the light of {run_name_of(run_id)}", partial(
            _evaluate_light, run_id=run_id,
            observation_index=observation_index), run_key(run_id))


def _evaluate_light(
        context: RenderContext, run_id: str, observation_index: int) -> Light:
    """
    Evaluate the light of a run (see run_light_task).

    Raises
    ------
    NotFound
        If there is no such run.
    Invalid
        If the run has no best fit, or no such observation.
    """
    loaded, params = load_run(context, run_id)
    check_observation(loaded.group, observation_index)
    context.tell('evaluating')
    with input_errors():
        evaluation = loaded.evaluate(params.space, context.driver, [])
        return light_of(loaded.plan, observation_index, evaluation.values)
