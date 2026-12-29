"""The descriptions of setups, and the texts that they are read from."""

from collections.abc import Mapping
from typing import Any

import ruamel.yaml

import gbkfit.migration
import gbkfit.setup
from gbkfit.config import FORMAT_VERSION, config_text
from gbkfit.observation import ObservationGroup
from gbkfit.params import ParamSpace
from gbkfit_server.errors import Invalid, plain_message


__all__ = [
    'current_texts',
    'described_setup',
    'setup_texts'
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
