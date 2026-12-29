"""
What the options of the pieces of a project name, as the library reads
it: their datasets, and the lines of the setups that name them.
"""

import os
from collections.abc import Mapping
from typing import Any

import gbkfit.model
import gbkfit.project
from gbkfit.config import ConfigError, paths_relative_to
from gbkfit.dataset import Dataset, dataset_parser
from gbkfit_server.errors import input_errors


__all__ = [
    'load_dataset',
    'setup_lines'
]


def load_dataset(
        project: gbkfit.project.Project, dataset: str | Mapping[str, Any]
) -> Dataset:
    """
    Return a dataset of a project: a piece of it by name, or the options
    of one (its files relative to the project).

    Raises
    ------
    Invalid
        If the dataset cannot be read.
    """
    with input_errors():
        resolved = gbkfit.project.resolve(
            dict(datasets=[dataset]),
            os.path.join(project.path, 'observe.yaml'), project)
        with paths_relative_to(project.path):
            return dataset_parser.load(resolved.config['datasets'][0])


def setup_lines(project: gbkfit.project.Project) -> gbkfit.model.LineCatalogue:
    """
    Return the lines and bands that the setups of a project declare
    (their sections 'lines' and 'bands'), which its pieces may name.
    A setup that cannot be read, or whose lines are not valid, adds
    none (its own checks say why); a name declared twice is that of
    the first setup.
    """
    lines, bands = {}, {}
    for name in project.names('setups'):
        try:
            setup = project.piece('setups', name)
            declared = setup.get('lines') or {}, setup.get('bands') or {}
            gbkfit.model.LineCatalogue(*declared)
        except (ConfigError, ValueError, TypeError, AttributeError):
            continue
        lines = declared[0] | lines
        bands = declared[1] | bands
    return gbkfit.model.LineCatalogue(lines, bands)
