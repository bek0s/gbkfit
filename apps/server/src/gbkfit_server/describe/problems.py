"""The problems that the library finds in options."""

from typing import Any

from gbkfit.config import ConfigProblem


__all__ = [
    'option_problem'
]


def option_problem(problem: ConfigProblem) -> dict[str, Any]:
    """
    Return a problem as the API gives it, at the path of its option in
    the observation (not in the setup it is resolved in, see describe).
    """
    path = list(problem.path)
    if path[:2] == ['observations', 0]:
        path = path[2:]
    return dict(severity=problem.severity, path=path, message=problem.message)
