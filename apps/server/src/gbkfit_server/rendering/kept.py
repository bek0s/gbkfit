"""
The models that a worker keeps (see KeptModels). A model that is kept
can be evaluated at other values without loading it again.
"""

import gc
from collections.abc import Callable
from typing import cast

from gbkfit_server.files.states import FileStates
from gbkfit_server.processes.memory import memory_used, return_memory


__all__ = [
    'KeptModels',
    'LoadedModel'
]


class LoadedModel:
    """
    A loaded model. It does not depend on the values of the parameters.

    Attributes
    ----------
    files : FileStates
        The files that the model was loaded from.
    """

    def __init__(self, files: FileStates):
        self.files = files


class KeptModels:
    """
    The models that a worker loaded last. All of them are on one driver.
    A model is loaded again if its files have changed.

    Parameters
    ----------
    most : int, optional
        How many models are kept at most.
    nbytes : int, optional
        How many bytes the process holds for the models at most,
        including the memory that their last evaluation used, and the
        memory on the graphics card. A model that needs more is not
        kept.
    """

    def __init__(self, most: int = 4, nbytes: int = 2 ** 31):
        self._most = most
        self._nbytes = nbytes
        # The models by their keys. The one that was used last is last.
        self._models: dict[str, LoadedModel] = {}
        # The driver that the models were asked for on (see be_on), and
        # the graphics card that a render really used
        self._driver: int | None = None
        self._card: int | None = None
        # How many bytes the process holds without models
        self._empty = memory_used()

    def be_on(self, driver: int | None) -> None:
        """
        Set the driver of the models. If it is another driver than
        before, all models are closed.

        Parameters
        ----------
        driver : int or None
            The number of the graphics card; None for the processor.
        """
        if driver != self._driver:
            self.close()
            self._driver = driver

    @property
    def keys(self) -> tuple[str, ...]:
        """The keys of the models that are kept."""
        return tuple(self._models)

    def get[M: LoadedModel](self, key: str, load: Callable[[], M]) -> M:
        """
        Return the model of a key. It is loaded if it is not kept, or if
        its files have changed.

        Parameters
        ----------
        key : str
            The key of the model (see task.key_of).
        load : Callable
            A function that loads the model.
        """
        model = self._models.pop(key, None)
        if model is None or not model.files.are_current():
            # The old model is freed first, because there may be no
            # memory for both
            model = None
            model = load()
        self._models[key] = model
        return cast(M, model)

    def trim(self, card: int | None) -> None:
        """
        Drop the models that were used longest ago, until the number and
        the memory of the models are within the limits. This is called
        after each render.

        The memory that a render used beside the models is given back
        only if there is too little room, or if no model is left. The
        next render of a kept model would allocate it again.

        Parameters
        ----------
        card : int or None
            The number of the graphics card that the render used; None
            if it used none.
        """
        self._card = self._card if card is None else card
        while len(self._models) > self._most:
            self._drop_oldest()
        if self._models and self._held() > self._nbytes:
            return_memory(self._card)
            while self._models and self._held() > self._nbytes:
                self._drop_oldest()
        if not self._models:
            return_memory(self._card)
            self._empty = memory_used()

    def close(self) -> None:
        """Drop all models, and give back their memory."""
        while self._models:
            self._drop_oldest()

    def _held(self) -> int:
        """Return how many bytes the models take, approximately."""
        return memory_used(self._card) - self._empty

    def _drop_oldest(self) -> None:
        """Drop the model used longest ago, and give back its memory."""
        del self._models[next(iter(self._models))]
        # The parts of a model refer to each other, so that only the
        # garbage collector frees them
        gc.collect()
        return_memory(self._card)
