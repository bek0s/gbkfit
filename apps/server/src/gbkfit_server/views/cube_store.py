"""The cubes that are kept in memory for later views (see CubeStore)."""

import dataclasses
import time
from collections.abc import Awaitable, Callable

from gbkfit_server.shared_work import Gone, SharedWork

from .cubes import Cubes


__all__ = [
    'CubeStore'
]


# How many Cubes of one model are kept. They differ in the values or the
# options of the model.
_OF_A_MODEL = 4


@dataclasses.dataclass
class _Kept:
    """
    An entry of the store.

    Attributes
    ----------
    cubes : Cubes
        The cubes.
    model_name : str
        The model that the cubes belong to (see CubeStore.get).
    used : float
        The time of the last use, from time.monotonic.
    """
    cubes: Cubes
    model_name: str
    used: float


class CubeStore:
    """
    The cubes that are kept in memory, by their keys. Cubes are made
    again if one of their files has changed.

    The store has a limit for its size. Above the limit, the least
    recently used cubes first lose their measurements, and are then
    dropped. The most recently used cubes always stay, even if they are
    larger than the limit. A model whose values change all the time
    would fill the store, so only the last few cubes of each model are
    kept. Cubes that were not used for a while can be released (see
    release).

    Parameters
    ----------
    nbytes : int
        The limit for the size of all cubes, in bytes.
    """

    def __init__(self, nbytes: int):
        self._nbytes = nbytes
        # The least recently used entry comes first
        self._kept: dict[str, _Kept] = {}
        self._made = SharedWork[Cubes]()

    def has(self, key: str) -> bool:
        """
        Return whether the store has the cubes of a key, and their files
        have not changed.
        """
        kept = self._kept.get(key)
        return kept is not None and kept.cubes.files.are_current()

    async def get(
            self, key: str, make: Callable[[Gone], Awaitable[Cubes]],
            gone: Gone, model_name: str | None = None
    ) -> Cubes:
        """
        Return the cubes of a key, from the store if possible. Otherwise
        the cubes are made, only once for all clients that ask for them
        at the same time.

        Parameters
        ----------
        key : str
            The key of the cubes. It contains everything that the cubes
            depend on, except the content of files.
        make : Callable
            The function that makes the cubes. It gets a function that
            waits until all clients have gone away.
        gone : Gone
            A function that waits until this client goes away.
        model_name : str, optional
            The name of the model. It stays the same while the values or
            the options of the model change. None if the cubes do not
            come from a model.

        Raises
        ------
        Cancelled
            If the client goes away before the cubes are made.
        """
        kept = self._kept.pop(key, None)
        if kept is None or not kept.cubes.files.are_current():
            kept = _Kept(
                await self._made.result(key, make, gone),
                model_name or key, 0)
            # Another client that waited for the same cubes may have
            # added them already
            self._kept.pop(key, None)
        kept.used = time.monotonic()
        self._kept[key] = kept
        self._trim(kept.model_name)
        return kept.cubes

    def release(self, unused: float) -> None:
        """Drop the cubes that were not used for this time (s)."""
        before = time.monotonic() - unused
        self._kept = {
            key: kept for key, kept in self._kept.items()
            if kept.used > before}

    def _trim(self, model_name: str) -> None:
        """
        Drop the least recently used cubes: first those of this model
        beyond _OF_A_MODEL, then those of any model until the rest fits.
        """
        of_model = [
            key for key, kept in self._kept.items()
            if kept.model_name == model_name]
        for key in of_model[:-_OF_A_MODEL]:
            del self._kept[key]
        while sum(
                kept.cubes.nbytes() for kept in self._kept.values()
        ) > self._nbytes:
            oldest = next(iter(self._kept))
            if self._kept[oldest].cubes.forget_measure():
                continue
            if len(self._kept) == 1:
                return
            del self._kept[oldest]
