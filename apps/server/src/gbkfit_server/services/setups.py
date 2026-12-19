"""
The setups of the projects (the recipes of their fits), as the library
describes them without devices (see gbkfit.setup.describe): their
parameters, each with the file that gives it its properties, and their
problems.
"""

import dataclasses
import json
from collections.abc import Mapping
from typing import Any

import numpy as np
import ruamel.yaml

import gbkfit.migration
import gbkfit.outputs
import gbkfit.setup
from gbkfit.config import ConfigError, config_text
from gbkfit.dataset import Data
from gbkfit.objective import Likelihoods
from gbkfit.observation import ObservationGroup

from .observations import Sampling, channels_of, field_of
from .workspace import Workspace


__all__ = [
    'DataErrors',
    'SetupDescription',
    'Setups'
]


@dataclasses.dataclass
class DataErrors:
    """
    The errors of a data item of an observation, as the fits of a setup
    count them: the name of the item; its unit, if it has one; the
    median of its errors, None without errors; whether they are all
    one value; and whether its values count with a noise of 1 in its
    unit (see Likelihood.unit_noise_items).
    """
    item: str
    unit: str | None
    median: float | None
    uniform: bool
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
    them, if any; and the file of the layer that gives them, relative to
    the project, if any: e.g. the params piece of a galaxy, or the setup
    itself), in the order of the library; its problems (their
    severities, paths in the setup and messages); and the sampling of
    each of its observations as a fit makes it (the data win: e.g. the
    grid of its data; see Sampling), in their order, if the library
    could make them; why it cannot be fitted, if it cannot (see
    Description.fit_refusal); and the errors of the data of each of its
    observations (see DataErrors), in their order, if the library could
    read them: None for one without data, and for all of a setup of
    mock data, whose fits compare its mock data.
    """
    parameters: list[dict[str, Any]]
    problems: list[dict[str, Any]]
    observations: list[Sampling] = dataclasses.field(default_factory=list)
    fit_refusal: str | None = None
    errors: list[list[DataErrors] | None] = dataclasses.field(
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
        saved yet): its parameters and its problems.
        """
        filename = self._workspace.path(path)
        description = gbkfit.setup.describe(
            filename, {filename: config_text(setup)})
        problems = [
            dict(severity=p.severity, path=list(p.path), message=p.message)
            for p in description.problems]
        space, group = description.params, description.group
        pdescs = space.pdescs() if space is not None \
            else group.pdescs() if group is not None else {}
        params = (description.config or {}).get('params')
        properties = params.get('properties', {}) \
            if isinstance(params, Mapping) else {}
        sources = (
            description.sources and description.sources.parameters) or {}
        owners = _owners(group) if group is not None else []
        options = _options(group) if group is not None else {}
        parameters = []
        for name, desc in pdescs.items():
            # The keys of its properties: its name, or with elements
            keys = [
                key for key in properties
                if key.split('[', 1)[0].strip() == name]
            parameters.append(dict(
                name=name, title=desc.title(), desc=desc.desc(),
                size=desc.size(), default=desc.default(),
                unit=None if desc.unit() is None else str(desc.unit()),
                range=str(desc.valid_range()), period=desc.period(),
                item=_owner(name, owners), owner=options.get(name, []),
                properties={key: properties[key] for key in keys},
                source=next(
                    (sources[key] for key in keys if key in sources), None)))
        observations = [] if group is None else [
            Sampling(field_of(o), channels_of(o))
            for o in group.observations()]
        likelihoods = description.likelihoods
        errors = [] if likelihoods is None else _errors(likelihoods)
        return SetupDescription(
            parameters, problems, observations, description.fit_refusal(),
            errors)

    def changed(self, path: str, run: str) -> bool | None:
        """
        Return whether the recipe of a setup (of a path of a project,
        relative to the workspace; its file as saved, with the pieces it
        names in place) differs from that of a run of it (relative to
        the workspace; its configuration as it ran, in the current
        version of the format); None if either cannot be read (e.g. the
        setup has an error, or the run kept no configuration).
        """
        try:
            now = gbkfit.setup.read_config(self._workspace.path(path)).config
            ran_run = gbkfit.outputs.open(self._workspace.path(run))
            config = ran_run.filename(ran_run.product('config'))
            with open(config, encoding='utf-8') as f:
                ran = ruamel.yaml.YAML(typ='safe').load(f)
            gbkfit.migration.migrate(ran)
        except (ConfigError, OSError, LookupError, ValueError):
            return None
        # Its version and root are of its file, not of the recipe
        ran = {k: v for k, v in ran.items() if k not in ('version', 'root')}
        return _plain(ran) != _plain(now)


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
            _data_errors(key, item, key in unit_noise)
            for key, item in data.items()])
    return errors


def _data_errors(key: str, item: Data, unit_noise: bool) -> DataErrors:
    """
    Return the errors of a data item of a name (see DataErrors), of
    those of its values that count (Data makes the others NaN).
    """
    unit = None if item.unit() is None else str(item.unit())
    error = item.error()
    finite = np.empty(0) if error is None else error[np.isfinite(error)]
    if not finite.size:
        return DataErrors(key, unit, None, False, unit_noise)
    return DataErrors(
        key, unit, float(np.median(finite)),
        bool(np.all(finite == finite[0])), unit_noise)


def _plain(config: Any) -> Any:
    """
    Return a configuration as plain JSON values (e.g. the numbers of
    YAML and of JSON alike), for comparing two.
    """
    return json.loads(json.dumps(config, sort_keys=True, default=str))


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
    galaxy, the option of the galaxy that makes it
    (see Galaxy.param_owners) under the galaxy; of a lens, the lens.
    """
    options: dict[str, list[str | int]] = {}
    for index, (galaxy, mapping) in enumerate(
            zip(group.galaxies(), group.mappings())):
        owners = galaxy.param_owners()
        for own, name in mapping.items():
            options[name] = ['galaxies', index, *owners.get(own, ())]
    for index, mapping in enumerate(group.lens_mappings()):
        options.update(dict.fromkeys(mapping.values(), ['lenses', index]))
    return options


def _owner(name: str, owners: list[str]) -> str:
    """
    Return the item of a setup a parameter is of, by its name
    (see _owners): '' for one galaxy without a name.
    """
    return next((owner for owner in owners if name.startswith(f'{owner}_')),
                '')
