"""
What the library says of a lens: its parameters, by the names of the
lens, and its problems.
"""

import gbkfit.setup
from gbkfit_server.model import Problems
from gbkfit_server.workspace.drafts import Draft
from gbkfit_server.workspace.named_pieces import draft_options
from gbkfit_server.workspace.workspace import Workspace

from .parameters import Parameter, parameter_of
from .problems import problem_of


__all__ = [
    'LensDescription',
    'LensParameter',
    'describe_lens'
]


class LensParameter(Parameter):
    """A parameter of a lens; its owner is its piece."""
    key: str
    """Its name in its piece (e.g. theta_e of main_theta_e)."""


class LensDescription(Problems):
    """What the library says of a lens."""
    parameters: tuple[LensParameter, ...]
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
    owners = lens.param_owners()
    keys = {
        name: key for names in lens.mappings()
        for key, name in names.items()}
    return LensDescription(problems=problems, parameters=tuple(
        LensParameter(
            **dict(parameter_of(name, description, owners[name])),
            key=keys[name])
        for name, description in lens.pdescs().items()))
