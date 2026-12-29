"""
A setup evaluated as a fit evaluates it (see evaluate_setup): the model
of one of its observations at the starts of its parameters, with the
data, the residuals and the statistics; or a run, at its best fit.
"""

import numpy as np

from gbkfit.observation import ObservationGroup
from gbkfit.outputs import Output
from gbkfit.params import ParamSpace
from gbkfit.setup import SetupEvaluation
from gbkfit_server.errors import Invalid
from gbkfit_server.scene.cube_lines import lines_in_cube
from gbkfit_server.scene.parts import part_model, parts_of
from gbkfit_server.scene.placement import (
    galaxy_values,
    placement_of,
    placing_component,
)
from gbkfit_server.scene.rotation import major_rotation

from .context import RenderContext
from .evaluated import (
    Evaluated,
    EvaluationStatistics,
    ObservationStatistics,
    evaluated_through,
    items_of,
)
from .loaded_setup import LoadedSetup, SetupParams


__all__ = [
    'check_observation',
    'evaluate_setup'
]


def evaluate_setup(
        context: RenderContext, loaded: LoadedSetup, params: SetupParams,
        observation: int, part: str | None
) -> Evaluated:
    """
    Evaluate a setup through one of its observations, at the starts of
    its parameters: its model, and of an observation with data, the
    data, their errors and the residuals.

    Of a part of the model, evaluate its light alone, without data, at
    the same values of the parameters (those solved are solved for the
    whole model).

    Parameters
    ----------
    context : RenderContext
        What it is evaluated with.
    loaded : LoadedSetup
        The setup.
    params : SetupParams
        Its parameters.
    observation : int
        The index of the observation.
    part : str or None
        The name of the part (see scene.parts); None: all of the model.

    Raises
    ------
    Invalid
        If the setup has no such observation or part.
    """
    group = loaded.group
    check_observation(group, observation)
    notes: list[str] = []
    context.tell('evaluating')
    evaluation = loaded.evaluate(params.space, context.driver, notes)
    seen = group.observations()[observation]
    parts = {p.name: p for p in parts_of(group, observation)}
    chosen = statistics = None
    if part is None:
        # Of this evaluation, the last of its objective
        statistics = _statistics(loaded, params.space, evaluation)
        items = loaded.model(observation, evaluation, notes)
    elif part not in parts:
        raise Invalid(f"the observation sees no part '{part}'")
    else:
        chosen = parts[part]
        items = items_of(seen, {
            item: Output(
                item, 'model', seen.output(
                    values.data, seen.model_unit(item)[0]), dict(item=item))
            for item, values in part_model(
                loaded.plan, observation, chosen,
                evaluation.values).items()})
    placement, rotation, lines = None, None, ()
    if galaxies := group.seen_galaxies(observation):
        # At its values as the observation sees them
        index = galaxies[0] if chosen is None else chosen.galaxy
        component = None if chosen is None else chosen.component
        galaxy = group.galaxies()[index]
        values = galaxy_values(
            group, index, group.moved(observation, evaluation.values))
        placement = placement_of(galaxy, values, seen, component)
        if (own := placement.velocity_parameter) is not None:
            placement = placement.model_copy(update=dict(
                velocity_parameter=group.mappings()[index][own]))
        lines = lines_in_cube(seen, galaxy, values)
        if component in (None, placing_component(galaxy)) \
                and not _is_lensed(group, index):
            rotation = major_rotation(galaxy, values, seen)
    return evaluated_through(
        seen, items, params.files, notes, lines=lines, placement=placement,
        rotation=rotation, statistics=statistics, parts=tuple(parts))


def check_observation(group: ObservationGroup, index: int) -> None:
    """
    Check that a setup has an observation of an index.

    Raises
    ------
    Invalid
        If it has none.
    """
    if not 0 <= index < group.nobservations():
        raise Invalid(f"the setup has no observation {index}")


def _is_lensed(group: ObservationGroup, index: int) -> bool:
    """
    Return whether lenses bend the light of the galaxy of an index of a
    group: its major axis is then no line on the sky.
    """
    multiplane = group.multiplane()
    return multiplane is not None and any(
        index in plane.galaxies and multiplane.lensed(p)
        for p, plane in enumerate(multiplane.planes()))


def _statistics(
        loaded: LoadedSetup, space: ParamSpace, evaluation: SetupEvaluation
) -> EvaluationStatistics | None:
    """
    Return the statistics of the last evaluation of a setup, or None if
    no observation has data.
    """
    objective, group = loaded.objective, loaded.group
    if objective is None or evaluation.objective is None:
        return None
    whole = objective.statistics(
        evaluation.objective, len(space.free_elements()))
    each = objective.observation_reduced_chi2()

    def known(value: float | None) -> float | None:
        return None if value is None or not np.isfinite(value) \
            else float(value)

    return EvaluationStatistics(
        reduced_chi2=known(whole.reduced_chi2),
        observations=tuple(
            ObservationStatistics(
                label=group.observation_label(i),
                chi2_per_point=known(each.get(i)))
            for i in range(group.nobservations())))
