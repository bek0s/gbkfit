"""The tasks of the workers that render, and their results."""

import dataclasses
import hashlib
import json
from collections.abc import Callable
from typing import Any

from .context import RenderContext


__all__ = [
    'CLOSE_MODELS',
    'RenderTask',
    'Rendered',
    'key_of'
]


@dataclasses.dataclass(frozen=True)
class RenderTask[Result]:
    """
    A task for a worker, which renders something.

    Attributes
    ----------
    title : str
        The subject of the render, for people.
    render : Callable
        The function that renders, with a RenderContext as its argument.
        It must be a function of a module, or a functools.partial of
        one, because it is pickled. It raises NotFound if the subject
        does not exist, and Invalid if the subject has an error.
    model_key : str or None
        The key of the model that the task loads (see key_of and
        RenderContext.loaded). The pool prefers a worker that keeps this
        model. None if the task loads no model that is kept.
    """
    title: str
    render: Callable[[RenderContext], Result]
    model_key: str | None = None


# The task that closes the models that a worker keeps. The worker then
# holds no more memory than before its first model.
CLOSE_MODELS = RenderTask("closing the models", RenderContext.close_models)


@dataclasses.dataclass(frozen=True)
class Rendered[Result]:
    """
    The answer of a worker to a task.

    Attributes
    ----------
    result
        The result of the task.
    keeps : tuple of str
        The keys of the models that the worker keeps.
    """
    result: Result
    keeps: tuple[str, ...]


def key_of(kind: str, **what: Any) -> str:
    """
    Return the key of a loaded model.

    Parameters
    ----------
    kind : str
        The kind of the model.
    what
        All that the model depends on except its files, as values of
        JSON.
    """
    return hashlib.blake2b(
        json.dumps([kind, what]).encode(), digest_size=16).hexdigest()
