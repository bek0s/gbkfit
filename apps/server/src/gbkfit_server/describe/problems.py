"""The problems that the library finds in options."""

from typing import Any, Literal

from pydantic import BaseModel

from gbkfit.config import ConfigProblem


__all__ = [
    'Problem',
    'option_problem'
]


class Problem(BaseModel):
    """
    A problem of the options of a piece (see gbkfit's ConfigProblem): an
    error or a warning, the path of the option that fixes it ([] if
    none) and its message.
    """
    severity: Literal['error', 'warning']
    path: list[str | int]
    message: str


def option_problem(problem: ConfigProblem) -> dict[str, Any]:
    """
    Return a problem as the API gives it, at the path of its option in
    the observation (not in the setup it is resolved in, see describe).
    """
    path = list(problem.path)
    if path[:2] == ['observations', 0]:
        path = path[2:]
    return dict(severity=problem.severity, path=path, message=problem.message)
