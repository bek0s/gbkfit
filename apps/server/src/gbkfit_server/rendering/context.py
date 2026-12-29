"""
What a render is given (see RenderContext): the workspace, and the
driver that it is on.
"""

import functools
import logging
from collections.abc import Callable, Mapping
from typing import Any

from gbkfit.driver import Driver, DriverCuda, DriverHost
from gbkfit_server.processes.memory import return_memory
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'RenderContext'
]


_log = logging.getLogger(__name__)


class RenderContext:
    """
    What a worker lends to a render, which gives back the memory it used
    as it leaves the block of its context: that of its graphics card
    too. As large as the render, it would be kept for the next, and
    there would be less for fits.

    Parameters
    ----------
    workspace : Workspace
        The workspace of the projects.
    driver : Mapping of str to Any or None
        The configuration of the driver that it is on: the host ({type:
        host}) or a graphics card ({type: cuda, device: 1}); by default,
        the first card, on which renders of thick components, and cubes
        as deep as they are wide, are many times faster. Without the
        card, it is on the host.
    tell : Callable
        What hears the stages that it reaches (e.g. 'evaluating').

    Attributes
    ----------
    workspace : Workspace
    tell : Callable
    """

    def __init__(
            self,
            workspace: Workspace,
            driver: Mapping[str, Any] | None,
            tell: Callable[[str], None]
    ):
        self.workspace = workspace
        self.tell = tell
        config = driver or dict(type='cuda')
        self._card: int | None = \
            config.get('device', 0) if config['type'] == 'cuda' else None
        self._used: Driver | None = None

    def __enter__(self) -> RenderContext:
        return self

    def __exit__(self, *_: object) -> None:
        return_memory(
            self._used.device() if isinstance(self._used, DriverCuda)
            else None)

    @property
    def driver(self) -> Driver:
        """The driver that it is on, made as it is first needed."""
        self._used = _driver(self._card)
        return self._used


@functools.cache
def _driver(card: int | None) -> Driver:
    """
    Return the driver of a graphics card of this machine, as CUDA
    numbers them, once made for this process; of the host for None, or
    if CUDA cannot use the card.
    """
    if card is not None:
        try:
            return DriverCuda(card)
        # No CuPy, no GPU, or no CUDA module
        except Exception as e:  # noqa: BLE001
            _log.info(f"renders on the host: no GPU ({e})")
    return DriverHost()
