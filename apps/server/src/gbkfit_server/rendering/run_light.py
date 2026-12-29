"""The light of a run at its best fit, evaluated in a worker."""

import dataclasses

from gbkfit_server.errors import input_errors
from gbkfit_server.scene.light import Light, light_of
from gbkfit_server.workspace.names import run_name_of

from .context import RenderContext
from .evaluated_setup import check_observation
from .loaded_setup import load_run, run_key


__all__ = [
    'RunLightRequest'
]


@dataclasses.dataclass(frozen=True)
class RunLightRequest:
    """
    The light of a run at its best fit, as one of its observations sees
    it.

    Attributes
    ----------
    run_id : str
        The run.
    observation_index : int
        The index of the observation.
    """
    run_id: str
    observation_index: int

    @property
    def title(self) -> str:
        return f"the light of {run_name_of(self.run_id)}"

    @property
    def model_key(self) -> str:
        return run_key(self.run_id)

    def render(self, context: RenderContext) -> Light:
        """
        Return the light.

        Raises
        ------
        NotFound
            If there is no such run.
        Invalid
            If it has no best fit yet, or no such observation.
        """
        loaded, params = load_run(context, self.run_id)
        check_observation(loaded.group, self.observation_index)
        context.tell('evaluating')
        with input_errors():
            evaluation = loaded.evaluate(params.space, context.driver, [])
            return light_of(
                loaded.plan, self.observation_index, evaluation.values)
