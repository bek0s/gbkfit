"""The light of a run at its best fit, evaluated in a worker."""

import dataclasses

from gbkfit_server.errors import input_errors
from gbkfit_server.scene.light import Light, light_of

from .context import RenderContext
from .fitted import evaluated_setup
from .setup import best_fit_file, current_texts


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
    run : str
        The run.
    observation : int
        The index of the observation.
    """
    run: str
    observation: int

    @property
    def title(self) -> str:
        return f"the light of {self.run.split('runs/')[-1]}"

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
        filename = best_fit_file(context.workspace, self.run)
        with input_errors():
            texts = current_texts(filename)
        with evaluated_setup(
                context, filename, texts, self.observation, []) as (
                _, loaded, evaluation):
            return light_of(
                loaded.group_plan(), self.observation, evaluation.values)
