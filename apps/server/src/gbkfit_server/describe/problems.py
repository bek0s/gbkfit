"""The problems that the library finds in options."""

from collections.abc import Mapping
from typing import Any

from gbkfit.config import (
    ConfigProblem,
    TypedParser,
    collect_problems,
    paths_relative_to,
    strict_mode,
)
from gbkfit_server.errors import plain_message
from gbkfit_server.model import OptionPath, Problem


__all__ = [
    'loaded',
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
