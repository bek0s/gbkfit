"""
What the library says of a lens: its parameters, by the names of the
lens, and its problems.
"""

import gbkfit.setup
from gbkfit_server.model import Problems
from gbkfit_server.workspace.drafts import Draft
from gbkfit_server.workspace.named_pieces import draft_options
from gbkfit_server.workspace.workspace import Workspace

from .owners import lens_parameter_keys
from .parameters import Parameter, parameter_of
from .problems import problem_of


__all__ = [
    'LensDescription',
    'describe_lens'
]


class LensDescription(Problems):
    """What the library says of a lens."""
    parameters: tuple[Parameter, ...]
    """In the order of the library; none, if it has an error."""


def describe_lens(workspace: Workspace, draft: Draft) -> LensDescription:
    """
    Describe a lens. Its problems are none of the values of its
    parameters, which are not given.
    """
    _, options = draft_options(workspace, draft, 'lenses')
    description = gbkfit.setup.describe_lens(options)
    problems = tuple(map(problem_of, description.problems))
    lens = description.lens
    if lens is None:
        return LensDescription(problems=problems, parameters=())
    keys, owners = lens_parameter_keys(lens), lens.param_owners()
    return LensDescription(problems=problems, parameters=tuple(
        parameter_of(name, keys[name], description, owners[name])
        for name, description in lens.pdescs().items()))
