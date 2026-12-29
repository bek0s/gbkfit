"""
What the renders share (see RenderContext): the workspace, and the
driver that they are on.
"""

import functools
import logging
from collections.abc import Mapping
from typing import Any

from gbkfit.driver import Driver, DriverCuda, DriverHost
from gbkfit_server.processes.memory import return_memory
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'RenderContext',
    'quiet'
]


_log = logging.getLogger(__name__)


class RenderContext:
    """
    What renders share: the workspace of the projects that they are of,
    and the driver that they are on (see use).

    Parameters
    ----------
    workspace : Workspace
        The workspace.

    Attributes
    ----------
    workspace : Workspace
    """

    def __init__(self, workspace: Workspace):
        self.workspace = workspace
        self._card: int | None = 0
        # The driver of the last render, until its memory is released
        self._used: Driver | None = None

    def use(self, driver: Mapping[str, Any] | None) -> None:
        """
        Render on the driver of a configuration from now on: the host
        ({type: host}) or a graphics card ({type: cuda, device: 1}); by
        default (None), on the first card, on which renders of thick
        components, and cubes as deep as they are wide, are many times
        faster. Without the card, they are on the host.
        """
        driver = driver or dict(type='cuda')
        self._card = \
            driver.get('device', 0) if driver['type'] == 'cuda' else None

    def driver(self) -> Driver:
        """Return the driver of the renders (see use)."""
        self._used = _driver(self._card)
        return self._used

    def release(self) -> None:
        """
        Give back the memory that the last render used, that of its
        graphics card too: as large as the render, it would be kept for
        the next, and there would be less for fits.
        """
        used, self._used = self._used, None
        return_memory(
            used.device() if isinstance(used, DriverCuda) else None)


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


def quiet(stage: str) -> None:
    """Hear the stage of a render, and do nothing with it."""
