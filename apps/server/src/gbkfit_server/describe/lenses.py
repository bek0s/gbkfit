"""The descriptions of lenses: their parameters and their problems."""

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
    """The parameters and the problems of a lens."""
    parameters: tuple[Parameter, ...]
    """In the order of the library; empty if the lens has an error."""


def describe_lens(workspace: Workspace, draft: Draft) -> LensDescription:
    """
    Describe a lens. The values of its parameters are not given, so the
    problems are only those of the options.
    """
    project, options = draft_options(workspace, draft, 'lenses')
    description = gbkfit.setup.describe_lens(options, project.path)
    problems = tuple(map(problem_of, description.problems))
    lens = description.lens
    if lens is None:
        return LensDescription(problems=problems, parameters=())
    keys, owners = lens_parameter_keys(lens), lens.param_owners()
    return LensDescription(problems=problems, parameters=tuple(
        parameter_of(name, keys[name], description, owners[name])
        for name, description in lens.pdescs().items()))
