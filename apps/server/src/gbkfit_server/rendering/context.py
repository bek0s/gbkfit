"""
The context that a render runs with (see RenderContext): the workspace,
the driver, and the models that the worker keeps.
"""

import functools
import logging
from collections.abc import Callable

from gbkfit.driver import Driver, DriverCuda, DriverHost
from gbkfit_server.model import CardDriver, DeviceDriver
from gbkfit_server.workspace.workspace import Workspace

from .kept import KeptModels, LoadedModel


__all__ = [
    'RenderContext'
]


_log = logging.getLogger(__name__)


class RenderContext:
    """
    The context that a render runs with. At the end of the block of this
    context manager, the memory that the render used is given back to
    the system, except that of the models that are kept (see
    KeptModels). The memory could otherwise be missing for a fit.

    Parameters
    ----------
    workspace : Workspace
        The workspace of the projects.
    driver : ProcessorDriver, CardDriver or None
        The driver of the render. The default is the first graphics
        card, which is many times faster for thick components, and for
        cubes that are as deep as they are wide. If the card cannot be
        used, the render is on the processor.
    tell : Callable
        A function that is called with the name of each stage that the
        render reaches, e.g. 'evaluating'.
    models : KeptModels
        The models that the worker keeps.

    Attributes
    ----------
    workspace : Workspace
        The workspace of the projects.
    tell : Callable
        See Parameters.
    """

    def __init__(
            self,
            workspace: Workspace,
            driver: DeviceDriver | None,
            tell: Callable[[str], None],
            models: KeptModels
    ):
        self.workspace = workspace
        self.tell = tell
        self._models = models
        used = driver or CardDriver(type='cuda', device=0)
        self._card = used.device if isinstance(used, CardDriver) else None
        models.be_on(self._card)
        self._used: Driver | None = None

    def __enter__(self) -> RenderContext:
        return self

    def __exit__(self, *_: object) -> None:
        self._models.trim(
            self._used.device() if isinstance(self._used, DriverCuda)
            else None)

    def loaded[M: LoadedModel](self, key: str, load: Callable[[], M]) -> M:
        """
        Return a loaded model. The worker keeps it for the next renders.

        Parameters
        ----------
        key : str
            The key of the model (see RenderTask).
        load : Callable
            A function that loads the model. It is called only if the
            worker does not have the model.
        """
        def loading() -> M:
            self.tell('setting up')
            return load()
        return self._models.get(key, loading)

    def close_models(self) -> None:
        """Close the models that the worker keeps."""
        self._models.close()

    @property
    def driver(self) -> Driver:
        """The driver of the render."""
        self._used = _driver(self._card)
        return self._used


@functools.cache
def _driver(card: int | None) -> Driver:
    """
    Return the driver of a graphics card, or that of the processor if
    the card cannot be used. Each driver is made once in a process.

    Parameters
    ----------
    card : int or None
        The number of the card, as CUDA counts them; None for the
        processor.
    """
    if card is not None:
        try:
            return DriverCuda(card)
        # E.g. no CuPy, no GPU, or no CUDA module of the library
        except Exception as e:  # noqa: BLE001
            _log.info(f"renders on the host: no GPU ({e})")
    return DriverHost()
