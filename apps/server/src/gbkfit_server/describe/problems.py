"""The problems that the library finds in options."""

from gbkfit.config import ConfigProblem
from gbkfit_server.errors import plain_message
from gbkfit_server.model import OptionPath, Problem


__all__ = [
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
