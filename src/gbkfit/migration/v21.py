"""
The rules of version 21 of the format (2026-11-24 on), which rewrite
configurations of version 20: the dataset leaves the observation (the
section datasets of a setup gives the data of its observations, one for
each, in their order).
"""

from collections.abc import Mapping, MutableMapping
from typing import Any

from ruamel.yaml.comments import CommentedSeq

from gbkfit.config import plain_values
from .rules import (
    Change, DataOptions, PiecesView, Rule, insert_after, insert_first,
    items)


__all__ = [
    'RULES',
    'DatasetPairing'
]


class DatasetPairing(Rule):
    """
    The data of an observation are not an option of it (2026-11-24): the
    section datasets of a setup, after its section observations, gives
    the dataset of each observation, in their order (a dataset in place,
    the name of a piece of a project, or null for an observation without
    data); a setup whose observations have no data has none. The dataset
    of a profile, which had no type in it, has the type profile.

    In a project, the observation pieces lose their datasets, which move
    into each setup that names them (as the piece was). A piece stands
    alone (it renders, and draws mock data): it takes the options that
    its data gave it, at the end of the migration of the project, when
    the pieces are of the current version (see DataOptions).
    Untyped dataset pieces (of profiles) take the type profile.
    """

    @staticmethod
    def version() -> int:
        return 21

    def rewrite(self, config: MutableMapping[str, Any]) -> list[Change]:
        if isinstance(config, PiecesView):
            return _rewrite_pieces(config)
        return _rewrite_setup(config)


def _rewrite_pieces(view: PiecesView) -> list[Change]:
    """
    Rewrite the pieces of a project (see DatasetPairing), in place, and
    return the changes: untyped dataset pieces take the type profile,
    and the observation pieces lose their datasets, leaving the options
    that their data give them to the end (see DataOptions).
    """
    changes = []
    for path, dataset in items(view, 'datasets'):
        if 'type' not in dataset:
            insert_first(dataset, 'type', 'profile')
            changes.append(Change(
                path + ['type'], "profile (a dataset of a profile)"))
    names = view.names.get('observations', [])
    for path, observation in items(view, 'observations'):
        dataset = observation.pop('dataset', None)
        if dataset is None:
            continue
        shown = repr(dataset) if isinstance(dataset, str) else "in place"
        changes.append(Change(path + ['dataset'], (
            f"removed (was {shown}): -> the section datasets of the setups "
            f"that name the piece")))
        # Of the pieces; not of the copies of observations of setups,
        # whose changes are not kept
        if path[1] < len(names):
            view.deferred.append(DataOptions(
                names[path[1]], _typed(observation, dataset), 21))
    return changes


def _typed(observation: Mapping[str, Any], dataset: Any) -> Any:
    """
    Return the dataset of an observation: the name of a dataset piece,
    or a copy of one in place, of the type profile if it has none and
    the observation is a profile (as the section datasets of a setup
    has it).
    """
    if isinstance(dataset, str):
        return dataset
    dataset = plain_values(dataset)
    if _type_of(observation) == 'profile':
        dataset.setdefault('type', 'profile')
    return dataset


def _rewrite_setup(config: MutableMapping[str, Any]) -> list[Change]:
    """
    Rewrite a setup, or a configuration file (see DatasetPairing), in
    place, and return the changes.
    """
    value = config.get('observations')
    observations = value if isinstance(value, list) \
        else [] if value is None else [value]
    datasets = []
    for observation in observations:
        # Of an observation in place, or a piece as the setup sees it;
        # the pieces the rules do not see are not known
        dataset = observation.pop('dataset', None) \
            if isinstance(observation, MutableMapping) else None
        if _type_of(observation) == 'profile' \
                and isinstance(dataset, MutableMapping) \
                and 'type' not in dataset:
            # That of a profile, whose observation gave its type
            insert_first(dataset, 'type', 'profile')
        datasets.append(dataset)
    if all(dataset is None for dataset in datasets):
        return []
    # Names of pieces on one line, datasets in place one under another
    section = CommentedSeq(datasets)
    if all(not isinstance(dataset, Mapping) for dataset in datasets):
        section.fa.set_flow_style()
    insert_after(config, 'observations', 'datasets', section)
    return [Change(['datasets'], (
        "the datasets of the observations, in their order, from them"))]


def _type_of(observation: Any) -> Any:
    """Return the type of an observation, if it is a dictionary."""
    return observation.get('type') \
        if isinstance(observation, Mapping) else None


RULES: tuple[Rule, ...] = (
    DatasetPairing(),
)
