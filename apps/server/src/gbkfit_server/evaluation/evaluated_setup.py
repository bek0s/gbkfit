"""
A setup evaluated as a fit evaluates it (see evaluate_setup): the model
of one of its observations at the starts of its parameters, with the
data, the residuals and the statistics; or a run, at its best fit.
"""

from gbkfit.observation import ObservationGroup
from gbkfit.outputs import Output
from gbkfit_server.errors import Invalid
from gbkfit_server.rendering.context import RenderContext
from gbkfit_server.scene.cube_lines import lines_in_cube
from gbkfit_server.scene.parts import part_model, parts_of
from gbkfit_server.scene.placement import (
    galaxy_values,
    placement_of,
    placing_component,
)
from gbkfit_server.scene.rotation import major_rotation

from .evaluated import Evaluated, evaluated_through, items_of, statistics_of
from .loaded_setup import LoadedSetup, SetupParams


__all__ = [
    'check_observation',
    'evaluate_setup'
]


def evaluate_setup(
        context: RenderContext, loaded: LoadedSetup, params: SetupParams,
        observation_index: int, part: str | None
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
    observation_index : int
        The index of the observation.
    part : str or None
        The name of the part (see scene.parts); None: all of the model.

    Raises
    ------
    Invalid
        If the setup has no such observation or part.
    """
    group = loaded.group
    check_observation(group, observation_index)
    notes: list[str] = []
    context.tell('evaluating')
    evaluation = loaded.evaluate(params.space, context.driver, notes)
    seen = group.observations()[observation_index]
    parts = {p.name: p for p in parts_of(group, observation_index)}
    chosen = statistics = None
    if part is None:
        # Of this evaluation, the last of its objective
        if loaded.objective is not None and evaluation.objective is not None:
            statistics = statistics_of(
                group, loaded.objective, evaluation.objective,
                len(params.space.free_elements()))
        items = loaded.model(observation_index, evaluation, notes)
    elif part not in parts:
        raise Invalid(f"the observation sees no part '{part}'")
    else:
        chosen = parts[part]
        items = items_of(seen, {
            item: Output(
                item, 'model', seen.output(
                    values.data, seen.model_unit(item)[0]), dict(item=item))
            for item, values in part_model(
                loaded.plan, observation_index, chosen,
                evaluation.values).items()})
    placement, rotation, lines = None, None, ()
    if galaxies := group.seen_galaxies(observation_index):
        # At its values as the observation sees them
        galaxy_index = galaxies[0] if chosen is None else chosen.galaxy_index
        component_index = None if chosen is None else chosen.component_index
        galaxy = group.galaxies()[galaxy_index]
        values = galaxy_values(
            group, galaxy_index,
            group.moved(observation_index, evaluation.values))
        placement = placement_of(galaxy, values, seen, component_index)
        if (own := placement.velocity_parameter) is not None:
            placement = placement.model_copy(update=dict(
                velocity_parameter=group.mappings()[galaxy_index][own]))
        lines = lines_in_cube(seen, galaxy, values)
        if component_index in (None, placing_component(galaxy)) \
                and not _is_lensed(group, galaxy_index):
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
