"""What the workers of the renders are asked for, and answer."""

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
    Something for a worker to render.

    Attributes
    ----------
    title : str
        What it renders, for people.
    render : Callable
        What renders it, in a context: a function of a module, which the
        worker finds by its name, or one with its arguments (see
        functools.partial). It raises NotFound if what it is of does not
        exist, and Invalid if it is a mistake.
    model_key : str or None
        What the model is of that the worker keeps loaded for the next
        renders of it (see key_of and RenderContext.loaded), if any.
    """
    title: str
    render: Callable[[RenderContext], Result]
    model_key: str | None = None


# A worker closes the models that it keeps, and then holds no more
# memory than before the first
CLOSE_MODELS = RenderTask("closing the models", RenderContext.close_models)


@dataclasses.dataclass(frozen=True)
class Rendered[Result]:
    """
    What a worker answers a render with.

    Attributes
    ----------
    result
        The result of the render.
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
        All that it is loaded with, but its files, as values of JSON.
    """
    return hashlib.blake2b(
        json.dumps([kind, what]).encode(), digest_size=16).hexdigest()
