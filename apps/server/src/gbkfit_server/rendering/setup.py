"""
The model of a setup at the starts of its parameters, as a fit evaluates
it: as one of its observations sees it, and the fluxes of its light.
"""

import contextlib
from collections.abc import Generator, Mapping
from typing import Any

import numpy as np
import ruamel.yaml
from pydantic import BaseModel

import gbkfit.migration
import gbkfit.outputs
import gbkfit.setup
from gbkfit.config import FORMAT_VERSION, config_text
from gbkfit.observation import ObservationGroup
from gbkfit_server.errors import Invalid, input_errors
from gbkfit_server.scene.cube_lines import lines_in_cube
from gbkfit_server.scene.fluxes import Fluxes, fluxes
from gbkfit_server.scene.parts import part_model, parts_of
from gbkfit_server.scene.placement import (
    galaxy_values,
    placement_of,
    placing_component,
)
from gbkfit_server.scene.rotation import major_rotation
from gbkfit_server.workspace.run_folders import best_fit_kind
from gbkfit_server.workspace.workspace import Workspace

from .context import RenderContext
from .fitted import evaluated_setup
from .observed import Merits, Observed, collect_observed
from .request import file_title


__all__ = [
    'SetupFluxesRequest',
    'SetupObservedRequest',
    'best_fit_file',
    'current_texts',
    'setup_texts'
]


class _SetupAsked(BaseModel):
    """
    A setup evaluated as a fit evaluates it, at the starts of its
    parameters: that of a file, of the given options in its place (e.g.
    as it is edited); or a run, by its folder, at its best fit.
    """
    path: str
    setup: dict[str, Any] | None = None
    observation: int = 0

    @contextlib.contextmanager
    def evaluated(
            self, context: RenderContext, notes: list[str]
    ) -> Generator[tuple[gbkfit.setup.Setup, gbkfit.setup.SetupEvaluation]]:
        """
        Lend the setup, with its evaluation (see Setup.evaluate) at the
        starts of its parameters (see ParamSpace.reference), its solved
        values solved there (a file of an older version of the format,
        e.g. of an older run, in the current one; see current_texts);
        adding the warnings of its evaluation to the notes (those of the
        setup itself are its problems, see Setups.describe). The fitter
        of the options is left out: the model needs none, and one that
        is wrong (e.g. without the limits it needs) hides nothing.

        Raises
        ------
        Invalid
            If the setup has an error, or no observation of the index;
            or if a run has no best fit yet.
        """
        filename = best_fit_file(context.workspace, self.path) \
            if _is_run(self.path) else context.workspace.path(self.path)
        with input_errors():
            texts = current_texts(filename) if self.setup is None \
                else setup_texts(filename, self.setup)
        with evaluated_setup(
                context, filename, texts, self.observation, notes) as (
                _, loaded, evaluation):
            yield loaded, evaluation


class SetupFluxesRequest(_SetupAsked):
    """
    A setup whose fluxes to give at the starts of its parameters
    (see Renders.setup_fluxes), with the index of its observation that
    sees it.
    """

    @property
    def title(self) -> str:
        return f"the fluxes of {_title_of(self.path)}"

    def render(self, context: RenderContext) -> Fluxes | None:
        """
        Return the fluxes of the light of the model, as the observation
        sees it (see scene.fluxes).
        """
        with self.evaluated(context, []) as (loaded, evaluation):
            return fluxes(
                loaded.group_plan(), self.observation, evaluation.values)


class SetupObservedRequest(_SetupAsked):
    """
    A setup to observe at the starts of its parameters
    (see Renders.setup_observed), with the part of its model whose light
    to see alone, by name (one of those of ObservedInfo; null: all of
    it).
    """
    part: str | None = None

    @property
    def title(self) -> str:
        return _title_of(self.path)

    def render(self, context: RenderContext) -> Observed:
        """
        Return the model on the grid of the observation, and of one with
        data, the data, their errors and the residuals ('residual', and
        over the noise, 'wresidual'); its merits (see Merits); and where
        its first galaxy that the observation sees is for it (see
        Placement), and its rotation along its major axis (see
        Rotation).

        Of a part of the model, by its name (see parts_of), return the
        model of its light alone (see part_model), without data and
        merits, at the same values of the parameters (those solved are
        solved for the whole model); and where the part is, and the
        rotation of its galaxy, unless it is another component of it.
        """
        observation = self.observation
        notes: list[str] = []
        with self.evaluated(context, notes) as (loaded, evaluation):
            group = loaded.group()
            seen = group.observations()[observation]
            label = group.observation_label(observation)
            parts = {p.name: p for p in parts_of(group, observation)}
            if self.part is None:
                chosen = None
                # Of this evaluation, the last of its objective
                merits = _merits(loaded, evaluation)
                outputs = loaded.outputs(evaluation, data=True)
            elif self.part not in parts:
                raise Invalid(f"the observation sees no part {self.part!r}")
            else:
                chosen, merits = parts[self.part], None
                model = part_model(
                    loaded.group_plan(), observation, chosen,
                    evaluation.values)
                outputs = {
                    item: gbkfit.outputs.Output(
                        item, 'model', seen.output(
                            values.data, seen.model_unit(item)[0]),
                        dict(observation=label, item=item))
                    for item, values in model.items()}
        placement, rotation, lines = None, None, ()
        if galaxies := group.seen_galaxies(observation):
            # Its values as the observation sees them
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
        observed = collect_observed(seen, outputs, label, notes, lines)
        observed.placement, observed.rotation = placement, rotation
        observed.merits, observed.parts = merits, list(parts)
        return observed


def _is_run(path: str) -> bool:
    """Return whether a path is of a run, a folder named by a number."""
    return path.rsplit('/', 1)[-1].isdigit()


def _title_of(path: str) -> str:
    """Return what is evaluated of a setup or a run, for people."""
    return f"{path.split('runs/')[-1]} at its best fit" if _is_run(path) \
        else f"{file_title(path)} at its start"


def _is_lensed(group: ObservationGroup, index: int) -> bool:
    """
    Return whether lenses bend the light of the galaxy of an index of a
    group: its major axis is then no line on the sky.
    """
    multiplane = group.multiplane()
    return multiplane is not None and any(
        index in plane.galaxies and multiplane.lensed(p)
        for p, plane in enumerate(multiplane.planes()))


def _merits(
        setup: gbkfit.setup.Setup, evaluation: gbkfit.setup.SetupEvaluation
) -> Merits | None:
    """
    Return the merits of the last evaluation of a setup (see Merits), or
    None if it has no objective (no observation has data).
    """
    objective = setup.objective()
    if objective is None or evaluation.objective is None:
        return None
    group = setup.group()
    statistics = objective.statistics(
        evaluation.objective, len(setup.params().free_elements()))
    each = objective.observation_reduced_chi2()
    return Merits(
        statistics.reduced_chi2,
        [(group.observation_label(i), each.get(i, np.nan))
         for i in range(group.nobservations())])


def best_fit_file(workspace: Workspace, run: str) -> str:
    """
    Return the file of the configuration of a run at its best fit (see
    best_fit_kind).

    Raises
    ------
    NotFound
        If there is no such run.
    Invalid
        If it has no best fit yet.
    """
    record = workspace.open_run(run)
    if (kind := best_fit_kind(record)) is None:
        raise Invalid(f"the run '{run}' has no best fit yet")
    return record.filename(record.product(kind))


def setup_texts(
        filename: str, setup: Mapping[str, Any]
) -> dict[str, str]:
    """
    Return the text of the file of a setup of the given options, without
    its fitter: its model needs none, and one that is wrong (e.g.
    without the limits it needs) hides nothing.
    """
    return {filename: config_text({
        key: options for key, options in setup.items() if key != 'fitter'})}


def current_texts(filename: str) -> dict[str, str] | None:
    """
    Return the text of a configuration file in the current version of
    the format, by its name, if its section version is of an older one
    (e.g. the best fit of an older run: a whole configuration, without
    pieces of its project, as its project is migrated without it;
    see gbkfit.migration); None if it is of the current one, has none
    (e.g. a setup of a project, of the version of its project), or
    cannot be read (its reading then says why).
    """
    try:
        with open(filename, encoding='utf-8') as f:
            config = ruamel.yaml.YAML(typ='safe').load(f)
    except (OSError, ruamel.yaml.YAMLError):
        return None
    if not isinstance(config, dict) \
            or config.get('version') in (None, FORMAT_VERSION):
        return None
    gbkfit.migration.migrate(config)
    # As plain values: the rules may give sequences of their own
    return {filename: config_text(config)}
