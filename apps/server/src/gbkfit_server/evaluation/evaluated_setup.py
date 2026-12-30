"""
The evaluation of a setup or of a run, in the same way as a fit
evaluates it (see evaluate_setup). A setup is evaluated at the starts of
its parameters, and a run at its best fit.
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

from .evaluated import Evaluated, items_of, statistics_of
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
    its parameters. The result has the model and, if the observation has
    data, the data, their errors, the residuals and the statistics.

    If a part is given, the result has only the light of this part,
    without data. The values of the parameters are the same as for the
    whole model. The solved parameters are also solved for the whole
    model.

    Parameters
    ----------
    context : RenderContext
        The context of the render.
    loaded : LoadedSetup
        The setup.
    params : SetupParams
        The parameters of the setup.
    observation_index : int
        The index of the observation.
    part : str or None
        The name of the part (see scene.parts); None for the whole
        model.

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
        # The statistics are those of the last evaluation, which is this
        # one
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
        # The observation can move the galaxy, so that the values are
        # those that the observation sees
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
    return Evaluated.of(
        seen, items, params.files, notes, lines=lines, placement=placement,
        rotation=rotation, statistics=statistics, parts=tuple(parts))


def check_observation(group: ObservationGroup, index: int) -> None:
    """
    Check that a setup has an observation with the given index.

    Raises
    ------
    Invalid
        If there is no such observation.
    """
    if not 0 <= index < group.nobservations():
        raise Invalid(f"the setup has no observation {index}")


def _is_lensed(group: ObservationGroup, index: int) -> bool:
    """
    Return whether lenses bend the light of a galaxy of a group. The
    major axis of such a galaxy is not a straight line on the sky.
    """
    multiplane = group.multiplane()
    return multiplane is not None and any(
        index in plane.galaxies and multiplane.lensed(p)
        for p, plane in enumerate(multiplane.planes()))
