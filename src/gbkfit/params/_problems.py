"""
The problems of the parameters of a space (see ParamSpace), each at the
part of their configuration that has it.
"""

import collections
from collections.abc import Iterable, Sequence
from typing import NamedTuple

from gbkfit.config import ConfigError, InputError, raise_all


class ParamProblem(NamedTuple):
    """
    A problem of the parameters of a space: the path of the part of
    their configuration that has it (e.g. ('properties', 'v[0]',
    'value'); () if none has it alone), and its message.
    """
    path: tuple[str | int, ...]
    message: str


def raise_problems(
        problems: Iterable[ParamProblem],
        error: type[ConfigError] | type[InputError]
) -> None:
    """
    Raise the problems, if any, as errors of a type, each at its path
    (see raise_all).
    """
    raise_all(
        [error(message, path) for path, message in problems],
        "invalid parameters")


def one_for_each_path(problems: Sequence[ParamProblem]) -> list[ParamProblem]:
    """
    Return the first of the problems of elements at each path (the
    elements of a vector can share theirs), which says how many more
    there are.
    """
    by_path = collections.defaultdict(list)
    for path, message in problems:
        by_path[path].append(message)
    return [
        ParamProblem(
            path, messages[0] if len(messages) == 1
            else f"{messages[0]} (and {len(messages) - 1} more elements)")
        for path, messages in by_path.items()]
