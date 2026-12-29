"""
A setup evaluated as a fit evaluates it (see evaluate_setup): the model
of one of its observations at the starts of its parameters, with the
data, the residuals and the statistics; or a run, at its best fit.
"""

import contextlib
import os
import time
from collections.abc import Generator, Mapping

import numpy as np

import gbkfit.project
import gbkfit.setup
from gbkfit.config import paths_relative_to
from gbkfit.observation import ObservationGroup
from gbkfit.outputs import Output
from gbkfit.params import ParamSpace
from gbkfit_server.errors import Invalid, input_errors, plain_message
from gbkfit_server.scene.cube_lines import lines_in_cube
from gbkfit_server.scene.parts import part_model, parts_of
from gbkfit_server.scene.placement import (
    galaxy_values,
    placement_of,
    placing_component,
)
from gbkfit_server.scene.rotation import major_rotation
from gbkfit_server.workspace.file_states import NO_FILES, FileStates
from gbkfit_server.workspace.named_files import named_files

from .context import RenderContext
from .evaluated import (
    Evaluated,
    EvaluationStatistics,
    ObservationStatistics,
    evaluated_through,
    items_of,
)
from .notes import NotedWarnings


__all__ = [
    'described_setup',
    'evaluate_setup',
    'evaluated_setup'
]


def described_setup(
        filename: str, texts: Mapping[str, str] | None
) -> tuple[gbkfit.setup.Description, ObservationGroup, ParamSpace]:
    """
    Return the description of a setup (see gbkfit.setup.describe) that
    can be evaluated, with its galaxies and observations and its
    parameters.

    Raises
    ------
    Invalid
        If it has an error, the first of which it is.
    """
    description = gbkfit.setup.describe(filename, texts)
    for problem in description.problems:
        if problem.severity == 'error':
            raise Invalid(plain_message(str(problem)))
    if description.group is None or description.params is None:
        raise Invalid("the setup has no galaxies and observations")
    return description, description.group, description.params


@contextlib.contextmanager
def evaluated_setup(
        context: RenderContext, filename: str,
        texts: Mapping[str, str] | None, observation: int, notes: list[str]
) -> Generator[tuple[
        gbkfit.setup.Description, gbkfit.setup.Setup,
        gbkfit.setup.SetupEvaluation]]:
    """
    Lend a setup, with its description and its evaluation at the starts
    of its parameters (see ParamSpace.reference), its solved values
    solved there.

    Parameters
    ----------
    context : RenderContext
        What it is evaluated with.
    filename : str
        Its file.
    texts : Mapping or None
        Texts to read in place of files (see gbkfit.setup.describe).
    observation : int
        The index of the observation that it must have.
    notes : list of str
        Where the warnings of its evaluation go (those of the setup
        itself are its problems, see Setups.describe).

    Raises
    ------
    Invalid
        If the setup has an error, or no such observation.
    """
    context.tell('setting up')
    with input_errors():
        description, group, space = described_setup(filename, texts)
        if not 0 <= observation < group.nobservations():
            raise Invalid(f"the setup has no observation {observation}")
        with NotedWarnings(notes):
            with paths_relative_to(description.root or os.getcwd()):
                loaded = gbkfit.setup.Setup(
                    group, space, description.likelihoods,
                    driver=context.driver)
            with loaded:
                context.tell('evaluating')
                yield description, loaded, \
                    loaded.evaluate(space.free_reference())


def evaluate_setup(
        context: RenderContext, filename: str,
        texts: Mapping[str, str] | None, observation: int,
        part: str | None = None, origin: FileStates = NO_FILES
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
    context, filename, texts, observation :
        See evaluated_setup.
    part : str, optional
        The name of the part (see scene.parts); all of the model by
        default.
    origin : FileStates, optional
        The files that the texts are from; none if they are as they are
        edited.

    Raises
    ------
    Invalid
        If the setup has an error, or no such observation or part.
    """
    since = time.time_ns()
    notes: list[str] = []
    with evaluated_setup(context, filename, texts, observation, notes) as (
            description, loaded, evaluation):
        group = loaded.group()
        seen = group.observations()[observation]
        label = group.observation_label(observation)
        parts = {p.name: p for p in parts_of(group, observation)}
        chosen = statistics = None
        if part is None:
            # Of this evaluation, the last of its objective
            statistics = _statistics(loaded, evaluation)
            outputs = loaded.outputs(evaluation, data=True)
        elif part not in parts:
            raise Invalid(f"the observation sees no part '{part}'")
        else:
            chosen = parts[part]
            outputs = {
                item: Output(
                    item, 'model', seen.output(
                        values.data, seen.model_unit(item)[0]),
                    dict(observation=label, item=item))
                for item, values in part_model(
                    loaded.group_plan(), observation, chosen,
                    evaluation.values).items()}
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
        seen, items_of(seen, outputs, label),
        origin + _files_of(description, filename, texts or {}, since), notes,
        lines=lines, placement=placement, rotation=rotation,
        statistics=statistics, parts=tuple(parts))


def _files_of(
        description: gbkfit.setup.Description, filename: str,
        texts: Mapping[str, str], since: int
) -> FileStates:
    """
    Return the files that a setup was read from after a time: its own
    and those of its pieces, but for those that texts were in place of,
    and those that it names.
    """
    assert description.sources is not None and description.config is not None
    project = gbkfit.project.find(filename)
    folder = os.path.dirname(filename) if project is None else project.path
    read = {
        os.path.join(folder, file) for file in description.sources.files()}
    return FileStates.of([
        *(read - texts.keys()),
        *(named.path for named in named_files(
            description.config, description.root or folder))], since)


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
        setup: gbkfit.setup.Setup, evaluation: gbkfit.setup.SetupEvaluation
) -> EvaluationStatistics | None:
    """
    Return the statistics of the last evaluation of a setup, or None if
    no observation has data.
    """
    objective = setup.objective()
    if objective is None or evaluation.objective is None:
        return None
    group = setup.group()
    whole = objective.statistics(
        evaluation.objective, len(setup.params().free_elements()))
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
