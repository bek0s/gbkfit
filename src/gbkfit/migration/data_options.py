"""
The options that observation pieces take of their data, given at the end
of the migration of a project (see DataOptions): read by the code of
today, on the pieces of the current version of the format. Of the
migration, only this module and core use that code; the rules of the
versions do not (an import contract keeps them off it), since it reads
only the format of today.
"""

import copy
import logging
from collections.abc import Mapping, MutableMapping
from typing import Any

from ruamel.yaml.comments import CommentedSeq

import gbkfit.project
import gbkfit.units
from gbkfit.config import ConfigError, paths_relative_to
from gbkfit.dataset import Dataset, dataset_parser
from gbkfit.observation import observation_parser
from .rules import Change, flow, insert_after


__all__ = [
    'give_data_options'
]


_log = logging.getLogger(__name__)

# The errors of data and observations that cannot be loaded (e.g. files
# that are missing), which leave an observation piece as it is
_LOAD_ERRORS = (ConfigError, OSError, ValueError, TypeError, KeyError)


def give_data_options(
        project: gbkfit.project.Project,
        name: str,
        piece: MutableMapping[str, Any],
        dataset: str | Mapping[str, Any]
) -> list[Change]:
    """
    Give an observation piece of a project of the current version the
    options that its data give it (see Observation.data_options, and the
    unit of its light), but those it gives itself (and of an option of
    options, e.g. its spectral axis, those of its own), in place, and
    return the changes. Its data are read (their headers) as the library
    reads them. Data that cannot be read leave it as it is, with a
    warning and a change to make by hand, as does a piece that does not
    stand alone with them (e.g. regions in a file, which are not
    copied).

    Parameters
    ----------
    project : Project
        The project, of the current version.
    name : str
        The name of the observation piece.
    piece : MutableMapping
        The piece, as read (with the comments of YAML).
    dataset : str or Mapping
        Its dataset, of the current version: the name of a dataset
        piece, or one in place.

    Returns
    -------
    list of Change
        The changes, with their paths in the piece; one at no path, to
        make by hand, if it is left as it is.
    """
    file = project.piece_file('observations', name)
    try:
        with paths_relative_to(project.path):
            resolved = gbkfit.project.resolve(
                dict(observations=[name], datasets=[dataset]), file,
                project).config
            observation = resolved['observations'][0]
            data = dataset_parser.load(resolved['datasets'][0])
            options = _options_of_data(observation, data)
    except _LOAD_ERRORS as e:
        return _by_hand(name, f"its data do not give them: {e}")
    copied = _with_options(piece, options)
    unit = copied.pop('unit', None)
    # With the unit of its data, if it stands alone with it: one per
    # beam needs a PSF
    for candidate in ([copied | dict(unit=unit)] if unit else []) + [copied]:
        try:
            with paths_relative_to(project.path):
                observation_parser.load(observation | candidate)
        except _LOAD_ERRORS as e:
            error = e
            continue
        break
    else:
        return _by_hand(name, (
            f"it does not stand alone with the options of its data: "
            f"{error}"))
    changes = []
    position = 'name' if 'name' in piece else 'type'
    for key, value in candidate.items():
        if key in piece and piece[key] == value:
            continue
        changes.append(Change([key], "from its data"))
        if key in piece:
            piece[key] = value
        else:
            insert_after(piece, position, key, _inline(value))
            position = key
    return changes


def _options_of_data(
        observation: Mapping[str, Any], data: Dataset
) -> dict[str, Any]:
    """
    Return the options that data give an observation, with the pieces it
    names in place (see Observation.data_options, and the unit of the
    light of its data, if they have one), as a configuration: those of
    the data alone, not those in files.

    Raises
    ------
    ConfigError, ValueError, TypeError
        If the observation cannot be loaded with its data.
    """
    kind = observation_parser.registered_class(observation.get('type'))
    options = kind.data_options(data)
    paired = observation_parser.load(observation, dataset=data)
    light = paired.light_items()
    unit = None if not light else paired.model_unit(light[0])[0]
    if unit is not None:
        options['unit'] = gbkfit.units.format_unit(unit)
    return options


def _with_options(
        piece: Mapping[str, Any], options: Mapping[str, Any]
) -> dict[str, Any]:
    """
    Return the options that an observation piece takes of its data:
    those it does not give itself, and of those that are options of
    options (e.g. a spectral axis), the whole of those it gives, with
    the options of the data that it does not give.
    """
    copied = {}
    for key, value in options.items():
        own = piece.get(key)
        if own is None:
            copied[key] = value
        elif isinstance(own, Mapping) and isinstance(value, Mapping) \
                and set(value) - set(own):
            merged = copy.deepcopy(own)
            for sub, item in value.items():
                merged.setdefault(sub, item)
            copied[key] = merged
    return copied


def _inline(value: Any) -> Any:
    """
    Return an option of plain values in the flow style of YAML
    (e.g. size: [48, 48]).
    """
    if isinstance(value, Mapping):
        return flow({key: _inline(item) for key, item in value.items()})
    if isinstance(value, list):
        result = CommentedSeq(_inline(item) for item in value)
        result.fa.set_flow_style()
        return result
    return value


def _by_hand(name: str, why: str) -> list[Change]:
    """
    Warn that an observation piece (of a name) does not take the options
    of its data, and return the change to make by hand.
    """
    message = (
        f"by hand: give the piece the options its data gave it (e.g. its "
        f"grid), which it needs alone; {why}")
    _log.warning("observation piece %r: %s", name, message)
    return [Change([], message)]
