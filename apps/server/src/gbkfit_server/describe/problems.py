"""
The problems that the library finds in options: those of a noise or a
fitter are all that it says of these.
"""

from collections.abc import Mapping
from typing import Any, Literal

from gbkfit.config import (
    ConfigProblem,
    TypedParser,
    collect_problems,
    paths_relative_to,
    strict_mode,
)
from gbkfit.fitting import fitter_parser
from gbkfit.observation import noise_parser
from gbkfit_server.errors import plain_message
from gbkfit_server.model import OptionPath, Problem, Problems
from gbkfit_server.workspace.drafts import Draft
from gbkfit_server.workspace.named_pieces import draft_options
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'loaded',
    'piece_problems',
    'problem_of'
]


def problem_of(problem: ConfigProblem, inside: OptionPath = ()) -> Problem:
    """
    Return a problem as the API gives it: with its message plain, and
    its path in the piece, not in the setup that it is resolved in,
    where the piece is inside.
    """
    path = tuple(problem.path)
    if path[:len(inside)] == inside:
        path = path[len(inside):]
    return Problem(
        severity=problem.severity, path=path,
        message=plain_message(problem.message))


def piece_problems(
        workspace: Workspace, draft: Draft,
        folder: Literal['noise', 'fitters']
) -> Problems:
    """Return the problems of a noise or a fitter."""
    parser = noise_parser if folder == 'noise' else fitter_parser
    project, options = draft_options(workspace, draft, folder)
    problems, _ = loaded(parser, options, project.path)
    return Problems(problems=problems)


def loaded(
        parser: TypedParser, options: Mapping[str, Any], folder: str
) -> tuple[tuple[Problem, ...], Any]:
    """
    Return the problems of the options of a part (its files relative to
    a folder), and the part that its parser makes of them, None if it
    has an error.
    """
    part = None
    with strict_mode(False), collect_problems() as problems, \
            paths_relative_to(folder):
        part = parser.load(dict(options))
    if any(problem.severity == 'error' for problem in problems):
        part = None
    return tuple(map(problem_of, problems)), part
