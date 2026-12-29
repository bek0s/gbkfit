"""
The models that a worker keeps loaded (see KeptModels): whoever asks for
one again, at other values, has it evaluated without loading it.
"""

import gc
from collections.abc import Callable
from typing import cast

from gbkfit_server.processes.memory import memory_used, return_memory
from gbkfit_server.workspace.file_states import FileStates

from .evaluated import EvaluatedCubes


__all__ = [
    'KeptModels',
    'LoadedModel'
]


class LoadedModel:
    """
    What loading a model gives, which outlives the values of its
    parameters.

    Attributes
    ----------
    files : FileStates
        The files that it was loaded from.
    last : EvaluatedCubes or None
        Its last evaluation, if it is kept.
    """

    def __init__(self, files: FileStates):
        self.files = files
        self.last: EvaluatedCubes | None = None


class KeptModels:
    """
    The models that a worker loaded last, all on one driver, as long as
    there is room and their files are as they were.

    Parameters
    ----------
    most : int, optional
        The most models.
    nbytes : int, optional
        The most bytes that the process holds for them, on its graphics
        card and beside it, with what their last evaluation used. A
        model that takes more is not kept.
    """

    def __init__(self, most: int = 4, nbytes: int = 2 ** 31):
        self._most = most
        self._nbytes = nbytes
        # By their keys, the one used last at the end
        self._models: dict[str, LoadedModel] = {}
        # The driver that they are on, as it was asked for, and the
        # graphics card that was used
        self._driver: int | None = None
        self._card: int | None = None
        # What the process holds without any
        self._empty = memory_used()

    def be_on(self, driver: int | None) -> None:
        """
        Keep only models that are on a driver: that of a graphics card,
        by its number, or for None that of the processor.
        """
        if driver != self._driver:
            self.close()
            self._driver = driver

    @property
    def keys(self) -> tuple[str, ...]:
        """The keys of the models kept."""
        return tuple(self._models)

    def get[M: LoadedModel](self, key: str, load: Callable[[], M]) -> M:
        """
        Return the model of a key, loaded unless it is kept.

        Parameters
        ----------
        key : str
            What it is of: all that it was loaded with, but its files.
        load : Callable
            What loads it.
        """
        model = self._models.pop(key, None)
        if model is None or not model.files.are_current():
            # Not beside the old one, for which there may be no room
            model = None
            model = load()
        self._models[key] = model
        return cast(M, model)

    def trim(self, card: int | None) -> None:
        """
        After a render, keep the models last used for which there is
        room. What their evaluations use is given back only without any:
        the next one takes it again.

        Parameters
        ----------
        card : int or None
            The graphics card that the render used, if any.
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
        """Keep none, and give back all the memory that they held."""
        while self._models:
            self._drop_oldest()

    def _held(self) -> int:
        """Return about how many bytes the process holds for them."""
        return memory_used(self._card) - self._empty

    def _drop_oldest(self) -> None:
        """Drop the model used longest ago, with its memory."""
        del self._models[next(iter(self._models))]
        # Its parts name each other
        gc.collect()
        return_memory(self._card)
