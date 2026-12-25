"""
The writing of setups as configurations, which load reads back as the
same setups (see Setup.dump).
"""

import os
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from gbkfit.config import FORMAT_VERSION, config_text, with_files
from gbkfit.cosmology import cosmology_parser
from gbkfit.dataset import Dataset, dataset_parser
from gbkfit.driver import Driver, driver_parser
from gbkfit.fitting import fitter_parser
from gbkfit.lensing import Lens, lens_parser
from gbkfit.model import Galaxy, galaxy_parser
from gbkfit.objective import Likelihood, likelihood_parser
from gbkfit.observation import (
    DepthGroup, GroupPlan, Observation, observation_parser)
from gbkfit.parallel import workers_parser
from gbkfit.params import dump_pdescs

if TYPE_CHECKING:
    from ._setup import Setup


# The change of a path of a dump to one of its configuration
type _Path = Callable[[str], str]


def dump_setup(setup: Setup, filename: str, overwrite: bool) -> None:
    """Write a setup as a configuration file (see Setup.dump)."""
    if not overwrite and os.path.exists(filename):
        raise FileExistsError(f"the file {filename} already exists")
    directory = os.path.dirname(os.path.abspath(filename))
    stem, ending = os.path.splitext(filename)

    def relative(path: str) -> str:
        return os.path.relpath(path, directory)

    # The sections that write no files first: an object without a
    # configuration is an error before any file is written
    names = _driver_names(setup.group_plan())
    galaxies = _dump_galaxies(setup, names, relative)
    comparison = _dump_comparison(setup, relative)
    os.makedirs(directory, exist_ok=True)
    observations = _dump_observations(
        setup, names, f'{stem}_', overwrite, relative)
    # Without its root, the paths of a configuration in the folder of a
    # project would be relative to that folder
    config = (
        dict(version=FORMAT_VERSION, root='.') | _dump_drivers(names)
        | galaxies | observations | comparison)
    text = config_text(config, 'json' if ending == '.json' else 'yaml')
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(text)


def _driver_names(plan: GroupPlan) -> dict[Driver, str | None]:
    """
    Return the drivers of a plan, each with its name in the
    configuration: None if there is only one.
    """
    drivers = dict.fromkeys(
        [*plan.galaxy_drivers(), *plan.observation_drivers()])
    if len(drivers) == 1:
        return drivers
    return {driver: f'driver{i}' for i, driver in enumerate(drivers)}


def _dump_drivers(names: Mapping[Driver, str | None]) -> dict[str, Any]:
    """
    Return the section of the drivers of the given names: 'driver' of
    the only one, or 'drivers'.
    """
    infos = {name: driver_parser.dump(d) for d, name in names.items()}
    return dict(driver=infos[None]) if None in infos else dict(drivers=infos)


def _on_drivers(
        infos: Sequence[dict[str, Any]],
        drivers: Sequence[Driver],
        names: Mapping[Driver, str | None]
) -> list[dict[str, Any]]:
    """
    Return the configurations of galaxies or observations with the names
    of their drivers (their option driver), if the drivers have names.
    """
    return [
        info if names[driver] is None else info | dict(driver=names[driver])
        for info, driver in zip(infos, drivers)]


def _dump_galaxies(
        setup: Setup, names: Mapping[Driver, str | None], relative: _Path
) -> dict[str, Any]:
    """
    Return the sections of the galaxies: themselves, their depth order
    and their cosmology.
    """
    group = setup.group()
    galaxies = with_files(
        galaxy_parser.dump(group.galaxies()), Sequence[Galaxy], relative)
    sections = dict(galaxies=_on_drivers(
        galaxies, setup.group_plan().galaxy_drivers(), names))
    if (order := group.depth_order()) is not None:
        sections['depth_order'] = [
            {item.name: list(item.galaxies)}
            if isinstance(item, DepthGroup) else item for item in order]
    sections['cosmology'] = cosmology_parser.dump(group.cosmology())
    return sections


def _dump_observations(
        setup: Setup,
        names: Mapping[Driver, str | None],
        prefix: str,
        overwrite: bool,
        relative: _Path
) -> dict[str, Any]:
    """
    Return the sections of the observations: the lenses, themselves,
    what they see and their data, writing the files of each, whose names
    start with the prefix and its name.
    """
    group = setup.group()
    sections = {}
    if lenses := group.lenses():
        sections['lenses'] = with_files(
            lens_parser.dump(
                lenses, prefix=[prefix] * len(lenses),
                overwrite=[overwrite] * len(lenses)),
            Sequence[Lens], relative)
    count = group.nobservations()
    files = dict(
        prefix=[f'{prefix}{group.observation_label(i)}_'
                for i in range(count)],
        overwrite=[overwrite] * count)
    observations = with_files(
        observation_parser.dump(group.observations(), **files),
        Sequence[Observation], relative)
    sections['observations'] = _on_drivers(
        observations, setup.group_plan().observation_drivers(), names)
    if any(seen is not None for seen in group.seen()):
        sections['seen'] = list(group.seen())
    datasets = setup.likelihoods().datasets()
    if any(dataset is not None for dataset in datasets):
        sections['datasets'] = with_files(
            dataset_parser.dump(datasets, **files),
            Sequence[Dataset | None], relative)
    return sections


def _dump_comparison(setup: Setup, relative: _Path) -> dict[str, Any]:
    """
    Return the sections of the comparison of the models with the data:
    the likelihoods, the parameters, the fitter, the workers, and the
    options of mock data and of a bootstrap.
    """
    params, likelihoods = setup.params(), setup.likelihoods()
    sections = {}
    if (given := likelihoods.given()) is not None:
        sections['likelihoods'] = with_files(
            {name: likelihood_parser.dump(x) for name, x in given.items()}
            if isinstance(given, Mapping) else likelihood_parser.dump(given),
            Likelihood | Mapping[str, Likelihood], relative)
    sections['params'] = params.dump()
    known = setup.group().pdescs() | likelihoods.pdescs()
    if own := {
            name: pdesc for name, pdesc in params.pdescs().items()
            if name not in known}:
        sections['pdescs'] = dump_pdescs(own)
    if setup.fitter() is not None:
        sections['fitter'] = fitter_parser.dump(setup.fitter())
    if setup.workers() is not None:
        sections['workers'] = workers_parser.dump(setup.workers())
    if setup.mock_options() is not None:
        sections['mock'] = setup.mock_options().dump()
    if setup.bootstrap_options() is not None:
        sections['bootstrap'] = setup.bootstrap_options().dump()
    return sections
