"""What can be asked of the workers of the renders."""

from typing import ClassVar, Protocol

from .context import RenderContext


__all__ = [
    'RenderRequest',
    'file_title',
    'galaxy_title'
]


class RenderRequest[Result](Protocol):
    """
    Something to render: the body of its route, and what a worker does
    (see render).
    """
    # A word for it, for the pages
    kind: ClassVar[str]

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


def galaxy_title(label: str | None) -> str:
    """Return the title of a galaxy, of what it is called, if known."""
    return f"galaxy {label}" if label else "a galaxy"


def file_title(path: str) -> str:
    """Return the title of a file of a project: its name."""
    return path.rsplit('/', 1)[-1]
