"""
The files of setups and of runs at their best fit, and the texts that
they are evaluated from.
"""

from collections.abc import Mapping
from typing import Any

import ruamel.yaml

import gbkfit.migration
from gbkfit.config import FORMAT_VERSION, config_text
from gbkfit_server.errors import Invalid
from gbkfit_server.workspace.run_folders import best_fit_kind
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'best_fit_file',
    'current_texts',
    'setup_texts'
]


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
