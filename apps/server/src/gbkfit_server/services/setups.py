"""
The setups of the projects (the recipes of their fits), as the library
describes them without devices (see gbkfit.setup.describe): their
parameters, each with the file that gives it its properties, and their
problems.
"""

import dataclasses
import os
from collections.abc import Mapping
from typing import Any

import numpy as np
import ruamel.yaml

import gbkfit.migration
import gbkfit.objective
import gbkfit.outputs
import gbkfit.setup
from gbkfit.config import ConfigError, config_text
from gbkfit.fitting.fitparams import FitParamBounded
from gbkfit.fitting.uncertainty import finite_difference_steps
from gbkfit.objective import Likelihoods
from gbkfit.observation import FluxScale, ObservationGroup
from gbkfit.params import (
    ParamEvaluationError,
    ParamSpace,
    SolveGauss,
    solve_parser,
)

from .changes import Change, recipe_changes
from .galaxies import param_info
from .observations import Sampling, channels_of, field_of, nregions_of
from .placement import off_observations
from .workspace import Workspace


__all__ = [
    'DataErrors',
    'SetupDescription',
    'Setups'
]


# The solve that takes a flux scale from the data: the prior that the
# library describes for them (see ObservationSky)
FLUX_SCALE_SOLVE = SolveGauss(mean=1, std=0.5, min=0)


@dataclasses.dataclass
class DataErrors:
    """
    The errors of a data item of an observation, as the fits of a setup
    count them: the name of the item; its unit, if it has one; whether
    it has errors; and whether its values count with a noise of 1 in its
    unit (see Likelihood.unit_noise_items). Not their values: a
    description reads no values of the data (e.g. a cube of hundreds of
    MB, at each edit).
    """
    item: str
    unit: str | None
    given: bool
    unit_noise: bool


@dataclasses.dataclass
class SetupDescription:
    """
    A setup as the library describes it: its parameters (in its names:
    their titles and descriptions for people, sizes, defaults, units,
    valid ranges and periods; the item they are of, by its name in the
    setup, '' for one galaxy without a name; the option of the setup
    that makes them, as a path (e.g. ['galaxies', 0, 'components', 1]
    for a component of its first galaxy, ['lenses', 0] for its first
    lens; [] when it is not known); their properties as its layers merge
    them, if any; the file of the layer that gives them, relative to the
    project, if any: e.g. the params piece of a galaxy, or the setup
    itself; the solve that takes it from the data, as a property has it,
    of a flux scale that its fit can solve; else None; and of a free
    one, what the relative step of its finite differences is a fraction
    of, see _step_scales), in the order of the library; its problems
    (their severities, paths in the setup and messages); and the
    sampling of each of its observations as a fit makes it (the data
    win: e.g. the grid of its data; see Sampling), in their order, if
    the library could make them; why it cannot be fitted, if it cannot
    (see Description.fit_refusal); and the errors of the data of each of
    its observations (see DataErrors), in their order, if the library
    could read them: None for one without data, and for all of a setup
    of mock data, whose fits compare its mock data; and what its layers
    say beside the properties of parameters, as they give it: its
    derived values (their names and expressions), and its priors on
    several parameters (their options).
    """
    parameters: list[dict[str, Any]]
    problems: list[dict[str, Any]]
    observations: list[Sampling] = dataclasses.field(default_factory=list)
    fit_refusal: str | None = None
    errors: list[list[DataErrors] | None] = dataclasses.field(
        default_factory=list)
    derived: dict[str, str] = dataclasses.field(default_factory=dict)
    joint_priors: list[dict[str, Any]] = dataclasses.field(
        default_factory=list)


class Setups:
    """
    The setups of the projects of a workspace.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    """

    def __init__(self, workspace: Workspace):
        self._workspace = workspace

    def describe(
            self, path: str, setup: Mapping[str, Any]
    ) -> SetupDescription:
        """
        Describe a setup of the given options as the file of a path (of
        a project, relative to the workspace; e.g. as it is edited, not
        saved yet): its parameters and its problems, with a warning for
        each galaxy that starts off an observation
        (see off_observations).
        """
        filename = self._workspace.path(path)
        description = gbkfit.setup.describe(
            filename, {filename: config_text(setup)})
        problems = [
            dict(severity=p.severity, path=list(p.path), message=p.message)
            for p in description.problems]
        space, group = description.params, description.group
        if space is not None and group is not None \
                and all(p['severity'] != 'error' for p in problems):
            problems += _off_at_start(group, space)
        pdescs = space.pdescs() if space is not None \
            else group.pdescs() if group is not None else {}
        params = (description.config or {}).get('params')
        properties = params.get('properties', {}) \
            if isinstance(params, Mapping) else {}
        sources = (
            description.sources and description.sources.parameters) or {}
        owners = _owners(group) if group is not None else []
        options = _options(group) if group is not None else {}
        solvable = _solvable_scales(group, description.likelihoods) \
            if group is not None else set()
        scales = {} if space is None else _step_scales(space)
        parameters = []
        for name, desc in pdescs.items():
            # The keys of its properties: its name, or with elements
            keys = [
                key for key in properties
                if key.split('[', 1)[0].strip() == name]
            parameters.append(param_info(
                name, desc, options.get(name, ())) | dict(
                item=_owner(name, owners),
                properties={key: properties[key] for key in keys},
                source=next(
                    (sources[key] for key in keys if key in sources), None),
                solve=solve_parser.dump(FLUX_SCALE_SOLVE)
                if name in solvable else None,
                step_scale=scales.get(name)))
        observations = [] if group is None else [
            Sampling(field_of(o), channels_of(o), nregions=nregions_of(o))
            for o in group.observations()]
        likelihoods = description.likelihoods
        errors = [] if likelihoods is None else _errors(likelihoods)
        return SetupDescription(
            parameters, problems, observations, description.fit_refusal(),
            errors, *_beside_properties(params))

    def changes(
            self,
            path: str,
            since: str,
            texts: Mapping[str, str] | None = None
    ) -> list[Change] | None:
        """
        Return what changed from a recipe (since) to another (path), see
        recipe_changes: each that of a setup (its file as saved, with
        the pieces it names in place; the first, if given, of texts in
        place of the files, e.g. of a job that waits, see Job), or that
        of a run, as it ran (their paths relative to the workspace);
        None if either cannot be read (e.g. the setup has an error, or
        the run kept no configuration).
        """
        try:
            return recipe_changes(
                self._recipe(since, texts), self._recipe(path))
        except (ConfigError, OSError, LookupError, ValueError):
            return None

    def _recipe(
            self, path: str, texts: Mapping[str, str] | None = None
    ) -> dict[str, Any]:
        """
        Return the configuration of a run as it ran, or of a setup, with
        texts in place of files, if given (see changes).
        """
        full = self._workspace.path(path)
        if os.path.isdir(full):
            return self._ran(path)
        return gbkfit.setup.read_config(full, texts=texts).config

    def _ran(self, run: str) -> dict[str, Any]:
        """
        Return the configuration of a run as it ran, in the current
        version of the format.
        """
        kept = gbkfit.outputs.open(self._workspace.path(run))
        with open(kept.filename(kept.product('config')),
                  encoding='utf-8') as f:
            config = ruamel.yaml.YAML(typ='safe').load(f)
        gbkfit.migration.migrate(config)
        return config


def _beside_properties(
        params: Any
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """
    Return the derived values and the joint priors of the parameters of
    a setup, as given (see SetupDescription); none of what is not one, a
    problem of the setup.
    """
    if not isinstance(params, Mapping):
        return {}, []
    derived, priors = params.get('derived'), params.get('priors')
    return (
        {name: str(value['expr'] if isinstance(value, Mapping) else value)
         for name, value in derived.items()
         if not isinstance(value, Mapping) or 'expr' in value}
        if isinstance(derived, Mapping) else {},
        [dict(prior) for prior in priors if isinstance(prior, Mapping)]
        if isinstance(priors, list) else [])


def _off_at_start(
        group: ObservationGroup, space: ParamSpace
) -> list[dict[str, Any]]:
    """
    Return a warning for each galaxy of a setup that starts off an
    observation (see off_observations), at the parameter that takes it
    there; none, if the parameters have no value to start at.
    """
    try:
        values = space.reference()
    except (ValueError, ParamEvaluationError):
        return []
    return [
        dict(severity='warning', path=['params', 'properties', name],
             message=message)
        for name, message in off_observations(group, values)]


def _solvable_scales(
        group: ObservationGroup, likelihoods: Likelihoods | None
) -> set[str]:
    """
    Return the flux scales of the observations of a setup that its fit
    can take from the data, by the names of their parameters
    (see gbkfit.objective.solvable); all of them while it has no data.
    """
    scales = {
        scale[0] for observation in group.observations()
        if (scale := observation.flux_scale()) is not None}
    if likelihoods is None or not likelihoods.compared():
        return scales
    forms = gbkfit.objective.solvable(group, likelihoods)
    return {name for name in scales if isinstance(forms[name], FluxScale)}


def _step_scales(space: ParamSpace) -> dict[str, float]:
    """
    Return what the relative step of the finite differences of least
    squares is a fraction of (the value, or its typical scale if that is
    larger; see finite_difference_steps), of each parameter with free
    elements that have it alike.
    """
    scales: dict[str, set[float]] = {}
    for name, element in space.free_elements().items():
        try:
            param = FitParamBounded.of(element, {})
        except ValueError:
            # (e.g. without a value: its fitter says so)
            continue
        [scale] = finite_difference_steps(
            np.array([param.value()]), np.array([param.scale()]), 1)
        scales.setdefault(name.split('[', 1)[0], set()).add(float(scale))
    return {
        name: next(iter(each)) for name, each in scales.items()
        if len(each) == 1}


def _errors(likelihoods: Likelihoods) -> list[list[DataErrors] | None]:
    """
    Return the errors of the data of each observation of likelihoods,
    in their order (see SetupDescription).
    """
    if likelihoods.mocked():
        return [None] * len(likelihoods.datasets())
    errors = []
    for i, data in enumerate(likelihoods.datasets()):
        if data is None:
            errors.append(None)
            continue
        unit_noise = likelihoods.of(i).unit_noise_items(data)
        errors.append([
            DataErrors(
                key, None if item.unit() is None else str(item.unit()),
                item.has_error(), key in unit_noise)
            for key, item in data.items()])
    return errors


def _owners(group: ObservationGroup) -> list[str]:
    """
    Return the names of the items of a group of a setup (its galaxies,
    lenses and observations), which prefix the names of their
    parameters; longest first.
    """
    names = [
        item.name() for item in (
            *group.galaxies(), *group.lenses(), *group.observations())]
    return sorted(
        {name for name in names if name}, key=len, reverse=True)


def _options(group: ObservationGroup) -> dict[str, list[str | int]]:
    """
    Return the option of a setup that makes each parameter of a group of
    it, by name, as a path in the setup (see SetupDescription): of a
    galaxy or a lens, the option of the galaxy or the lens that makes
    it (see Galaxy.param_owners and Lens.param_owners) under it.
    """
    options: dict[str, list[str | int]] = {}
    for index, (galaxy, mapping) in enumerate(
            zip(group.galaxies(), group.mappings(), strict=True)):
        owners = galaxy.param_owners()
        for own, name in mapping.items():
            options[name] = ['galaxies', index, *owners.get(own, ())]
    for index, (lens, mapping) in enumerate(
            zip(group.lenses(), group.lens_mappings(), strict=True)):
        owners = lens.param_owners()
        for own, name in mapping.items():
            options[name] = ['lenses', index, *owners.get(own, ())]
    return options


def _owner(name: str, owners: list[str]) -> str:
    """
    Return the item of a setup a parameter is of, by its name
    (see _owners): '' for one galaxy without a name.
    """
    return next((owner for owner in owners if name.startswith(f'{owner}_')),
                '')
