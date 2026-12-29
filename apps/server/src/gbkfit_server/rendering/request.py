"""What can be asked of the workers of the renders."""

import dataclasses
import hashlib
import json
from typing import Any, Protocol, runtime_checkable

from .context import RenderContext


__all__ = [
    'CloseModels',
    'LoadedRenderRequest',
    'RenderRequest',
    'Rendered',
    'file_title',
    'galaxy_title',
    'key_of'
]


class RenderRequest[Result](Protocol):
    """
    Something to render: the body of its route, and what a worker does
    (see render).
    """

    @property
    def title(self) -> str:
        """What it renders, for people."""
        ...

    def render(self, context: RenderContext) -> Result:
        """
        Render it, and return the result.

        Raises
        ------
        NotFound
            If what it names does not exist.
        Invalid
            If it is a mistake.
        """
        ...


@runtime_checkable
class LoadedRenderRequest(Protocol):
    """
    A render of a model that the worker keeps loaded for the next ones
    (see RenderContext.loaded).
    """

    @property
    def model_key(self) -> str | None:
        """
        What the model is of (see key_of); None if this one is not kept.
        """
        ...


@dataclasses.dataclass(frozen=True)
class CloseModels:
    """
    The models that a worker keeps, to be closed: it then holds no more
    memory than before the first.
    """
    title = "closing the models"

    def render(self, context: RenderContext) -> None:
        """Close them."""
        context.close_models()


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


def galaxy_title(label: str | None) -> str:
    """Return the title of a galaxy, of what it is called, if known."""
    return f"galaxy {label}" if label else "a galaxy"


def file_title(path: str) -> str:
    """Return the title of a file of a project: its name."""
    return path.rsplit('/', 1)[-1]
